"""Avalia várias malhas da mesma arcada contra o escaneamento: Chamfer, sobra, falta, IoU e métrica por dente.

Usado no pós-processamento guiado pelas fotografias (Cap. 6): a malha original do TeethDreamer e as condições
(corte, corte + fechamento) estão no mesmo referencial, e o alinhamento da original ao escaneamento vale para todas.
O escaneamento e os rótulos só avaliam; nunca entram no pós-processamento.

Medidas, por malha:
- chamfer_mm: 0,5 * (malha -> coroas + coroas -> malha), sem quadrado; os dois lados também saem separados.
- sobra_mm2: área da malha a mais de --longe-mm de qualquer coroa e do lado oclusal do nível cervical do dente
  mais próximo (percentil 10 da altura da coroa). A base da malha abaixo do nível cervical não conta.
- falta_mm2: área das coroas a mais de --longe-mm da malha (dente ausente ou cortado demais).
- iou_2pct, iou_1pct: IoU dos voxels ocupados (2% e 1% da diagonal das coroas), 300 mil pontos por lado.
- v3: métrica por dente (avaliacao.por_dente).

Uso: python -m avaliacao.condicoes SAIDA UID ORIGINAL.ply ESCANEAMENTO.obj ROTULOS.json "rotulo=malha.ply" ...
  ROTULOS.json tem {"labels": [...]}, um rótulo FDI por vértice do escaneamento (0 = gengiva).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from avaliacao import por_dente as PD


def descricao(caminho: Path) -> Dict:
    """Caminho, tamanho e sha256 de um arquivo (proveniência)."""
    caminho = caminho.resolve(strict=True)
    h = hashlib.sha256()
    with caminho.open("rb") as f:
        for bloco in iter(lambda: f.read(1024 * 1024), b""):
            h.update(bloco)
    return {"caminho": str(caminho), "bytes": caminho.stat().st_size, "sha256": h.hexdigest()}


def finitos(x):
    """Troca nan/inf por None e tipos do numpy por tipos do Python, para gravar JSON estrito."""
    if isinstance(x, dict):
        return {str(k): finitos(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [finitos(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def amostrar(v: np.ndarray, f: np.ndarray, n: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, float]:
    """Pontos uniformes por área; devolve pontos, índice da face e área total."""
    t = v[f]
    area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2
    fi = rng.choice(len(f), n, p=area / area.sum())
    r, s = np.sqrt(rng.random(n)), rng.random(n)
    w = np.column_stack((1 - r, r * (1 - s), r * s))
    return np.einsum('ni,nij->nj', w, t[fi]), fi, float(area.sum())


def main(argv: Sequence[str] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('saida', type=Path)
    p.add_argument('uid')
    p.add_argument('original', type=Path)
    p.add_argument('scan', type=Path)
    p.add_argument('rotulos', type=Path)
    p.add_argument('condicoes', nargs='+', help='rotulo=caminho')
    p.add_argument('--semente', type=int, default=102202)
    p.add_argument('--recomecos', type=int, default=5)
    p.add_argument('--amostras', type=int, default=80000)
    p.add_argument('--longe-mm', type=float, default=1.0)
    p.add_argument('--sem-v3', action='store_true')
    args = p.parse_args(argv)
    args.saida.mkdir(parents=True, exist_ok=False)

    def carregar(x):
        return trimesh.load(x, force='mesh', process=False)

    m, s = carregar(args.original), carregar(args.scan)
    va, fa, vg, fg = (np.asarray(x) for x in (m.vertices, m.faces, s.vertices, s.faces))
    lab = np.asarray(json.loads(args.rotulos.read_text())['labels'])
    ids = [int(i) for i in np.unique(lab) if i > 0 and (lab == i).sum() >= 150]
    centro, eixo = PD.referencial(vg, lab)
    g = (vg - centro) @ eixo.T
    fl = lab[fg]
    coroa = (fl[:, 0] > 0) & (fl == fl[:, :1]).all(1)
    fc, lc = fg[coroa], fl[coroa, 0]
    lo, hi = g.min(0) - PD.MARGEM, g.max(0) + PD.MARGEM
    shape = (int((hi[1] - lo[1]) / PD.PX) + 1, int((hi[0] - lo[0]) / PD.PX) + 1)

    # alinhamento: semelhança ajustada só à original, o menor custo entre os recomeços
    PD.SEMENTE = args.semente
    rng = np.random.default_rng(args.semente)
    gt, gn = PD.amostra_pontos(g, fg, 60000, rng)
    gc, gcn = PD.amostra_pontos(g, fc, 30000, rng)
    ps = PD.amostra_pontos(va, fa, 20000, rng)[0]
    arv, melhor = cKDTree(gt), None
    for k in range(args.recomecos):
        tr, escala = PD.registra(va, fa, gt, gn, gc, gcn, np.random.default_rng(args.semente + 1000 * (k + 1)))
        q = tr(ps)
        custo = float(np.minimum(arv.query(q)[0], 3).mean() + np.minimum(cKDTree(q).query(gc)[0], 3).mean())
        if melhor is None or custo < melhor[0]:
            melhor = (custo, tr, escala)
    custo, tr, escala = melhor

    # referência: pontos das coroas com o dente de cada um, nível cervical por dente e sentido oclusal
    G, gi, area_coroas = amostrar(g, fc, args.amostras, rng)
    dente_g = lc[gi]
    sentido = 1.0 if g[lab > 0, 2].mean() > g[lab == 0, 2].mean() else -1.0
    cervical = {int(i): float(np.percentile(sentido * G[dente_g == i, 2], 10)) for i in np.unique(dente_g)}
    cerv_g = np.array([cervical[int(i)] for i in dente_g])
    arv_g = cKDTree(G)
    G_iou = amostrar(g, fc, 300000, np.random.default_rng(args.semente + 9))[0]
    diag_coroas = float(np.linalg.norm(np.ptp(G_iou, 0)))

    def medir(caminho: str) -> Dict:
        q = carregar(caminho)
        v, f = tr(np.asarray(q.vertices, float)), np.asarray(q.faces)
        P, _, area = amostrar(v, f, args.amostras, np.random.default_rng(args.semente + 7))
        d, j = arv_g.query(P)
        dg = cKDTree(P).query(G)[0]
        sobra = (d > args.longe_mm) & (sentido * P[:, 2] >= cerv_g[j])
        r = dict(malha=descricao(Path(caminho)), area_mm2=area, chamfer_mm=float((d.mean() + dg.mean()) / 2),
                 malha_ate_coroas_mm=float(d.mean()), coroas_ate_malha_mm=float(dg.mean()),
                 sobra_mm2=float(sobra.mean() * area), falta_mm2=float((dg > args.longe_mm).mean() * area_coroas),
                 falta_por_dente_mm2={int(i): float(((dg > args.longe_mm) & (dente_g == i)).mean() * area_coroas)
                                      for i in np.unique(dente_g)})
        Pd = amostrar(v, f, 300000, np.random.default_rng(args.semente + 8))[0]
        lo_v = np.minimum(Pd.min(0), G_iou.min(0))
        for fr in (0.02, 0.01):
            lado = fr * diag_coroas
            ka = np.unique(np.floor((Pd - lo_v) / lado).astype(np.int64), axis=0)
            kb = np.unique(np.floor((G_iou - lo_v) / lado).astype(np.int64), axis=0)
            uniao = len(np.unique(np.vstack((ka, kb)), axis=0))
            r[f'iou_{round(fr * 100)}pct'] = float((len(ka) + len(kb) - uniao) / uniao)
        if not args.sem_v3:
            hg, lg = PD.mapa(g, fg, lo[0], lo[1], shape, np.random.default_rng(1 + args.semente), lab)
            hp = PD.mapa(v, f, lo[0], lo[1], shape, np.random.default_rng(2 + args.semente))
            cena = dict(G=g, F=fg, lab=lab, x0=lo[0], y0=lo[1], Q=v, Fp=f)
            dentes = PD.por_dente_v3(hg, lg, hp, ids, cena)
            laudo = PD.laudo_arcada(dentes) if dentes else None
            usaveis = [x for x in dentes if x.get('v3', {}).get('ok') and not x['v3'].get('rotulo_suspeito')
                       and not x['v3'].get('ambigua')]
            dt = [x['v3']['dt'] for x in usaveis]
            r.update(v3=dict(
                dentes=[dict(fdi=x['fdi'], lugar=float(x['lugar']['iou']), forma=float(x['forma']['iou']),
                             presente=float(x['presente']), **{k: x.get('v3', {}).get(k) for k in
                                                               ('ok', 'dt', 'dx', 'dy', 'dz', 'ang', 'custo', 'margem', 'ambigua',
                                                                'ang_ambigua', 'rotulo_suspeito')}) for x in dentes],
                laudo=None if laudo is None else {k: laudo[k] for k in ('nota', 'n_dentes', 'ruins', 'n_ruins', 'incertos')},
                ausentes=[L['fdi'] for L in (laudo['laudo'] if laudo else []) if L.get('motivo') == 'ausente'],
                fdis_usaveis=[x['fdi'] for x in usaveis],
                dt_mediana_mm=float(np.median(dt)) if dt else None, dt_media_mm=float(np.mean(dt)) if dt else None))
        return r

    resultado = dict(
        uid=args.uid, custo_alinhamento=custo, escala=escala, area_coroas_scan_mm2=area_coroas,
        proveniencia=dict(codigo=descricao(Path(__file__)), original=descricao(args.original), scan=descricao(args.scan),
                          rotulos=descricao(args.rotulos), codigo_por_dente=descricao(Path(PD.__file__)),
                          argumentos={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}),
        condicoes={})
    for c in [f'TeethDreamer={args.original}'] + args.condicoes:
        rot_c, cam = c.split('=', 1)
        r = resultado['condicoes'][rot_c] = medir(cam)
        v3 = r.get('v3') or {}
        print(args.uid, rot_c, f'CD {r["chamfer_mm"]:.3f} (m>s {r["malha_ate_coroas_mm"]:.3f} s>m {r["coroas_ate_malha_mm"]:.3f})',
              f'sobra {r["sobra_mm2"]:.0f} falta {r["falta_mm2"]:.0f} mm2',
              '' if not v3 else f'| v3 dt med {v3["dt_mediana_mm"]} usaveis {len(v3["fdis_usaveis"])}/{len(v3["dentes"])} '
                                f'ruins {v3["laudo"]["n_ruins"] if v3["laudo"] else None} ausentes {v3["ausentes"]}', flush=True)
    with (args.saida / 'relatorio.json').open('x') as out:
        json.dump(finitos(resultado), out, indent=1, allow_nan=False)
        out.write('\n')


if __name__ == '__main__':
    sys.exit(main())
