"""Um dente por vez: move cada dente da malha ao seu dente da foto oclusal e remove o que sobra.

Objetivo: vãos entre dentes e regiões sem dente. O ajuste da versão 2 mistura os movimentos entre
vizinhos e nunca remove material, então a malha contínua do TeethDreamer continua contínua.

Inferência: malha, condição oclusal, detecções da foto oclusal e câmera canônica (cond.pkl).
Não usa scan nem rótulos.

1. Câmera, dentes da foto, partição da malha (watershed com sementes da foto) e rígido 2D por
   dente: funções de `apoio_corte.py`, as mesmas do ajuste por dente usado nos experimentos.
2. Movimento: `--movimento rigido` aplica a cada peça só o seu movimento (sem mistura; as faces
   entre peças saem); `--movimento mistura` repete a mistura suave da versão 2.
3. Escultura: cada vértice, já movido, é levado ao referencial da foto pela semelhança global e
   fica só se cair dentro do seu dente da foto dilatado de `--folga` pixels. Sai assim o material
   em vãos, em regiões sem dente e em caudas. Face fica se os três vértices ficam.

Limites: a saída tem bordas abertas; dente que a foto não detectou é removido junto com a sobra;
dente ausente na malha não é criado; a foto é distorcida (anteriores incertos em 1 a 2,5 mm).
"""
import argparse
import json
import pickle
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
import trimesh

from apoio_corte import (INDICE_COND, ajustar_camera, descricao, iou, mascaras_na_grade, melhor_rigido,
                         projetar, rotacao, splat)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("malha", type=Path)
    p.add_argument("oclusal", type=Path, help="Imagem de condição oclusal segmentada")
    p.add_argument("deteccoes", type=Path)
    p.add_argument("metadados", type=Path)
    p.add_argument("saida", type=Path)
    p.add_argument("--arcada", choices=list(INDICE_COND), required=True)
    p.add_argument("--movimento", choices=["rigido", "mistura", "nenhum"], default="mistura")
    p.add_argument("--folga", type=float, default=0.01, help="Dilatação do dente da foto, fração da resolução; negativo não esculpe")
    p.add_argument("--criterio", choices=["uniao", "proprio"], default="uniao",
                   help="uniao: fica o que cai em qualquer dente da foto; proprio: só no dente da própria peça")
    p.add_argument("--esculpir-mantidos", action="store_true", help="Esculpe também as peças sem encaixe aceito")
    p.add_argument("--folga-mantidos", type=float, default=-1.0,
                   help="Folga das peças sem encaixe aceito, fração da resolução; negativo não esculpe essas peças")
    p.add_argument("--abstencao", type=float, default=0.08,
                   help="Raio, fração da resolução, em volta de dente da foto sem encaixe aceito onde nada é cortado; negativo desliga")
    p.add_argument("--vaos", action="store_true",
                   help="Abre o vão entre dentes vizinhos da foto: corta o material no fecho convexo de cada par "
                        "consecutivo que esteja fora dos dentes detectados E fora da silhueta da condição (com a folga); "
                        "vale mesmo dentro da zona de abstenção e em peças sem encaixe")
    p.add_argument("--vaos-modo", choices=["fecho_e_corredor", "corredor"], default="fecho_e_corredor",
                   help="Com --vaos: corta o fecho convexo de cada par e o corredor, ou só o corredor dos vãos reais")
    p.add_argument("--vao-minimo", type=float, default=0.012,
                   help="Com --vaos: vão mínimo entre dois dentes (além da folga), fração da resolução, para abrir o corredor inteiro")
    p.add_argument("--vao-largura", type=float, default=1.6,
                   help="Com --vaos: meia largura do corredor, em raios do maior dos dois dentes")
    p.add_argument("--fundo-raios", type=float, default=-1.0,
                   help="Não corta o material além do último dente da foto de cada lado, até este número de raios "
                        "desse dente (a foto oclusal encurta o fundo da arcada); negativo desliga")
    p.add_argument("--corte", choices=["remover", "rebaixar"], default="remover",
                   help="remover: apaga as faces cortadas (deixa bordas abertas); rebaixar: mantém a topologia e empurra "
                        "o material cortado, ao longo do raio da câmera oclusal, até o nível da superfície em volta dos dentes")
    p.add_argument("--piso-sigma", type=float, default=0.05,
                   help="Com --corte rebaixar: raio (fração da resolução) da média local que define o nível do piso")
    p.add_argument("--piso-margem", type=float, default=1.0,
                   help="Com --corte rebaixar: quanto o piso fica abaixo do nível médio local, em desvios-padrão locais")
    p.add_argument("--referencia", choices=["uniao", "condicao", "ambas"], default="uniao",
                   help="Onde a malha pode ficar: união dos dentes detectados, silhueta da condição, ou a interseção")
    p.add_argument("--resolucao", type=int, default=1024)
    p.add_argument("--giro-max", type=float, default=20.0)
    p.add_argument("--penalidade-giro", type=float, default=0.005)
    p.add_argument("--iou-minimo", type=float, default=0.55)
    p.add_argument("--razao-area", type=float, nargs=2, default=[0.5, 2.0])
    p.add_argument("--mistura", type=float, default=0.02)
    args = p.parse_args()
    args.saida.mkdir(parents=True, exist_ok=False)
    with (args.metadados / "cond.pkl").open("rb") as f:
        k, *_, poses = pickle.load(f)
    k, base = np.asarray(k, float), np.asarray(poses, float)[INDICE_COND[args.arcada]]
    malha = trimesh.load(args.malha, force="mesh", process=False)
    v, faces = np.asarray(malha.vertices, float), np.asarray(malha.faces)
    seg = cv2.imread(str(args.oclusal), cv2.IMREAD_COLOR)
    dim = seg.shape[0]
    alvo_baixa = np.any(seg > 8, axis=2).astype(np.uint8)
    amostra = v[np.random.default_rng(0).choice(len(v), min(len(v), 250000), replace=False)]
    x, dx, dy, iou_camera, f0, c0 = ajustar_camera(amostra, alvo_baixa, base, k)
    r, t, escala = rotacao(base, x), base[:, 3], float(np.exp(x[3]))
    res = args.resolucao
    z = res / dim
    foco, centro = f0 * escala * z, (c0 + [dx, dy]) * z
    uv, zc = projetar(v, r, t, foco, centro)
    nucleo_splat = max(3, int(2 * round(z) + 1))
    silhueta = splat(uv, res, nucleo_splat).astype(bool)

    det = np.load(args.deteccoes)
    w_foto, h_foto = det["tamanho_foto"]
    lado = max(w_foto, h_foto)
    foto_m, conf = mascaras_na_grade(det, lado, (lado - h_foto) // 2, (lado - w_foto) // 2, res)
    alvo = cv2.resize(alvo_baixa, (res, res), interpolation=cv2.INTER_NEAREST).astype(bool)
    ocupado, dentes = np.zeros((res, res), bool), []
    for i in np.argsort(-conf):
        m = foto_m[i]
        if m.sum() < 50 or (m & alvo).sum() < 0.5 * m.sum() or (m & ocupado).sum() > 0.6 * m.sum():
            continue
        m = m & ~ocupado
        ocupado |= m
        dentes.append((int(i), m))

    # Partição da malha por dente (como na versão 2).
    ij = np.floor(uv).astype(int)
    dentro = (ij >= 0).all(1) & (ij < res).all(1)
    prof = np.full((res, res), np.inf)
    np.minimum.at(prof, (ij[dentro, 1], ij[dentro, 0]), zc[dentro])
    prof = ndi.minimum_filter(prof, 5)
    finito = np.isfinite(prof) & silhueta
    lo, hi = np.percentile(prof[finito], [1, 99])
    elev = np.where(finito, np.clip((prof - lo) / max(hi - lo, 1e-9), 0, 1), 1.0)
    elev = (cv2.GaussianBlur(elev.astype(np.float32), (0, 0), 2) * 60000).astype(np.uint16)
    marcas = np.where(silhueta, 0, -1).astype(np.int32)
    registros = []
    for n, (i, m) in enumerate(dentes, 1):
        raio = np.sqrt(m.sum() / np.pi)
        nucleo = cv2.erode(m.astype(np.uint8), cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * int(0.3 * raio) + 1,) * 2)).astype(bool)
        apoio = nucleo & silhueta
        reg = dict(dente=n, deteccao=i, confianca=float(conf[i]), area_foto_px=int(m.sum()),
                   centro_foto_px=[float(np.nonzero(m)[1].mean()), float(np.nonzero(m)[0].mean())])
        if nucleo.sum() == 0 or apoio.sum() < 0.3 * nucleo.sum():
            reg["estado"] = "sem_malha_sob_o_dente_da_foto"
        else:
            marcas[apoio] = n
            reg["estado"] = "semeado"
        registros.append(reg)
    rotulos = ndi.watershed_ift(elev, marcas)
    rotulos[~silhueta] = 0

    # Rígido 2D por dente e semelhança global (como na versão 2).
    transformacoes, centros = {}, {}
    for reg, (i, m) in zip(registros, dentes):
        n = reg["dente"]
        s = rotulos == n
        if reg["estado"] != "semeado" or s.sum() < 50:
            continue
        ang, a, d, cs, antes, depois = melhor_rigido(s, m, args.giro_max, args.penalidade_giro)
        razao = float(s.sum() / m.sum())
        desloc = float(np.linalg.norm(a @ cs + d - cs))
        reg.update(area_malha_px=int(s.sum()), razao_area=razao, giro_graus=ang, deslocamento_px=desloc,
                   iou_antes=antes, iou_depois=depois)
        aceito = (depois >= args.iou_minimo and depois >= antes
                  and args.razao_area[0] <= razao <= args.razao_area[1]
                  and desloc <= 1.2 * np.sqrt(m.sum() / np.pi))
        reg["estado"] = "ajustado" if aceito else "mantido_encaixe_fraco"
        if aceito:
            transformacoes[n] = (a, d)
            centros[n] = cs
    sg, rg, tg = 1.0, np.eye(2), np.zeros(2)
    if len(transformacoes) >= 4:
        ns = sorted(transformacoes)
        cs_ = np.array([centros[n] for n in ns])
        ct_ = np.array([transformacoes[n][0] @ centros[n] + transformacoes[n][1] for n in ns])
        w = np.ones(len(ns))
        for _ in range(10):
            ms, mt = (w[:, None] * cs_).sum(0) / w.sum(), (w[:, None] * ct_).sum(0) / w.sum()
            x_, y_ = cs_ - ms, ct_ - mt
            h = (w[:, None] * x_).T @ y_
            ang = np.arctan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])
            rg = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
            sg = float((w * (y_ * (x_ @ rg.T)).sum(1)).sum() / (w * (x_**2).sum(1)).sum())
            tg = mt - sg * rg @ ms
            res_ = np.linalg.norm(sg * cs_ @ rg.T + tg - ct_, axis=1)
            delta = max(1.5 * np.median(res_), 1e-6)
            w = np.where(res_ <= delta, 1.0, delta / res_)
        for n in ns:
            a, d = transformacoes[n]
            alvo_c = (a @ centros[n] + d - tg) @ rg / sg
            a2 = rg.T @ a
            transformacoes[n] = (a2, alvo_c - a2 @ centros[n])
            for reg in registros:
                if reg["dente"] == n:
                    reg["deslocamento_relativo_px"] = float(np.linalg.norm(alvo_c - centros[n]))

    # Movimento.
    ijc = np.clip(ij, 0, res - 1)
    rot_v = np.where(dentro, rotulos[ijc[:, 1], ijc[:, 0]], 0)
    duv = np.zeros_like(uv)
    if args.movimento == "rigido":
        for n, (a, d) in transformacoes.items():
            sel = rot_v == n
            duv[sel] = uv[sel] @ a.T + d - uv[sel]
    elif args.movimento == "mistura":
        soma, sigma = np.zeros(len(v)), args.mistura * res
        for n in np.unique(rotulos):
            if n <= 0:
                continue
            w = ndi.map_coordinates(cv2.GaussianBlur((rotulos == n).astype(np.float32), (0, 0), sigma),
                                    [uv[:, 1] - 0.5, uv[:, 0] - 0.5], order=1, mode="nearest")
            soma += w
            if n in transformacoes:
                a, d = transformacoes[n]
                duv += w[:, None] * (uv @ a.T + d - uv)
        duv /= (soma + 1e-2)[:, None]
    dcam = np.zeros_like(v)
    dcam[:, :2] = duv * zc[:, None] / foco
    novo = v + dcam @ r

    # Escultura no referencial da foto.
    uv_foto = sg * (uv + duv) @ rg.T + tg
    q = np.clip(np.floor(uv_foto).astype(int), 0, res - 1)
    fica = np.ones(len(v), bool)
    if args.folga >= 0:
        fpx = int(round(args.folga * res))
        nucleo_d = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * fpx + 1,) * 2)
        if args.criterio == "proprio":
            fica[:] = False
            for n, (i, m) in enumerate(dentes, 1):
                md = cv2.dilate(m.astype(np.uint8), nucleo_d).astype(bool) if fpx else m
                sel = rot_v == n
                fica[sel] = md[q[sel, 1], q[sel, 0]]
        else:
            # Qualquer dente da foto serve. Peças semeadas sem encaixe aceito usam a folga maior
            # (--folga-mantidos; negativa = não esculpir): o dente pode estar só fora de lugar.
            # Material sem peça (rótulo <= 0, inundado pelo fundo) é tratado com a folga normal.
            ref = {"uniao": ocupado, "condicao": alvo, "ambas": ocupado & alvo}[args.referencia]
            uniao = cv2.dilate(ref.astype(np.uint8), nucleo_d).astype(bool) if fpx else ref
            fica = uniao[q[:, 1], q[:, 0]]
            if args.abstencao >= 0:
                # Perto de dente da foto sem encaixe aceito o registro não é confiável: não corta.
                duvida = np.zeros((res, res), np.uint8)
                for reg, (i, m) in zip(registros, dentes):
                    if reg["estado"] != "ajustado":
                        duvida |= m.astype(np.uint8)
                apx = int(round(args.abstencao * res))
                if duvida.any():
                    zona = cv2.dilate(duvida, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * apx + 1,) * 2)).astype(bool)
                    fica |= zona[q[:, 1], q[:, 0]]
            if args.fundo_raios >= 0 and len(dentes) >= 4:
                # Fundo da arcada: semiplano distal ao último dente da foto de cada lado, limitado em raios.
                cf = np.array([reg["centro_foto_px"] for reg in registros])
                ang_c = np.arctan2(*(cf - cf.mean(0)).T[::-1])
                ordem = np.argsort(ang_c)
                salto = np.diff(np.r_[ang_c[ordem], ang_c[ordem][0] + 2 * np.pi])
                ordem = np.roll(ordem, -(int(np.argmax(salto)) + 1))
                yy, xx = np.mgrid[:res, :res]
                zona_fundo = np.zeros((res, res), bool)
                for ult, ant in ((ordem[0], ordem[1]), (ordem[-1], ordem[-2])):
                    dire = (cf[ult] - cf[ant]) / max(np.linalg.norm(cf[ult] - cf[ant]), 1e-9)
                    raio_u = np.sqrt(registros[ult]["area_foto_px"] / np.pi)
                    ax, ay = xx + 0.5 - cf[ult][0], yy + 0.5 - cf[ult][1]
                    zona_fundo |= (ax * dire[0] + ay * dire[1] > 0) & (ax**2 + ay**2 < (args.fundo_raios * raio_u) ** 2)
                fica |= zona_fundo[q[:, 1], q[:, 0]]
            if not args.esculpir_mantidos:
                sem_encaixe = (rot_v > 0) & ~np.isin(rot_v, list(transformacoes))
                if args.folga_mantidos < 0:
                    fica |= sem_encaixe
                else:
                    gpx = int(round(args.folga_mantidos * res))
                    larga = cv2.dilate(ref.astype(np.uint8), cv2.getStructuringElement(
                        cv2.MORPH_ELLIPSE, (2 * gpx + 1,) * 2)).astype(bool) if gpx else ref
                    fica[sem_encaixe] = larga[q[sem_encaixe, 1], q[sem_encaixe, 0]]
    n_vao = n_corredores = 0
    if args.vaos and args.folga >= 0 and args.criterio == "uniao" and len(dentes) >= 3:
        # Vão entre dentes consecutivos na arcada: onde nem os dentes detectados nem a condição têm dente.
        cv_ = np.array([reg["centro_foto_px"] for reg in registros])
        ang_v = np.arctan2(*(cv_ - cv_.mean(0)).T[::-1])
        ord_v = np.argsort(ang_v)
        salto_v = np.diff(np.r_[ang_v[ord_v], ang_v[ord_v][0] + 2 * np.pi])
        ord_v = np.roll(ord_v, -(int(np.argmax(salto_v)) + 1))
        entre = np.zeros((res, res), np.uint8)
        yy_v, xx_v = np.mgrid[:res, :res]
        for i_, j_ in zip(ord_v[:-1], ord_v[1:]):
            if args.vaos_modo == "fecho_e_corredor":
                # Fecho convexo do par: pega também as reentrâncias do lado lingual da curva, onde um dente
                # verdadeiro mal registrado pode estar (visto em 31_63 lower, molar 47).
                pts = cv2.findNonZero((dentes[i_][1] | dentes[j_][1]).astype(np.uint8))
                cv2.fillConvexPoly(entre, cv2.convexHull(pts), 1)
            # Corredor: faixa estritamente entre os dois dentes ao longo da arcada, em toda a largura
            # vestíbulo-lingual (a malha costuma ficar deslocada para lingual e escapar do fecho convexo).
            eixo = cv_[j_] - cv_[i_]
            dist = float(np.linalg.norm(eixo))
            if dist < 1e-6:
                continue
            eixo /= dist
            pi_, pj_ = (np.argwhere(dentes[k_][1])[:, ::-1] + 0.5 - cv_[i_] for k_ in (i_, j_))
            ini, fim = float((pi_ @ eixo).max()) + fpx, float((pj_ @ eixo).min()) - fpx
            if fim - ini >= args.vao_minimo * res:
                larg = args.vao_largura * max(np.sqrt(registros[k_]["area_foto_px"] / np.pi) for k_ in (i_, j_))
                ao_longo = (xx_v + 0.5 - cv_[i_][0]) * eixo[0] + (yy_v + 0.5 - cv_[i_][1]) * eixo[1]
                atraves = -(xx_v + 0.5 - cv_[i_][0]) * eixo[1] + (yy_v + 0.5 - cv_[i_][1]) * eixo[0]
                entre[(ao_longo > ini) & (ao_longo < fim) & (np.abs(atraves) < larg)] = 1
                n_corredores += 1
        cheio = cv2.dilate((ocupado | alvo).astype(np.uint8), nucleo_d).astype(bool) if fpx else (ocupado | alvo)
        vao = entre.astype(bool) & ~cheio
        corta = vao[q[:, 1], q[:, 0]]
        n_vao = int((corta & fica).sum())
        fica &= ~corta
    n_rebaixados = 0
    if args.corte == "rebaixar" and not fica.all():
        # Piso: profundidade visível (vista oclusal) no anel logo fora dos dentes da foto, em média local.
        qi = np.clip(np.floor(uv_foto).astype(int), 0, res - 1)
        ok_f = ((uv_foto >= 0) & (uv_foto < res)).all(1)
        zc_n = zc + dcam[:, 2]
        pf = np.full((res, res), np.inf)
        np.minimum.at(pf, (qi[ok_f, 1], qi[ok_f, 0]), zc_n[ok_f])
        vis = np.isfinite(pf)
        apx_ = max(3, int(round(max(args.folga, 0.004) * res)))
        nuc = lambda n_: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * n_ + 1,) * 2)  # noqa: E731
        anel = cv2.dilate(ocupado.astype(np.uint8), nuc(3 * apx_)).astype(bool) & ~cv2.dilate(
            ocupado.astype(np.uint8), nuc(apx_)).astype(bool) & vis
        if anel.sum() < 200:
            anel = vis & ~ocupado
        sig = args.piso_sigma * res
        num = cv2.GaussianBlur(np.where(anel, pf, 0).astype(np.float32), (0, 0), sig)
        den = cv2.GaussianBlur(anel.astype(np.float32), (0, 0), sig)
        geral = float(np.median(pf[anel]))
        piso = np.where(den > 1e-3, num / np.maximum(den, 1e-6), geral)
        # O anel inclui topo de material a cortar (dente inventado vizinho): desce o piso em desvios locais.
        num2 = cv2.GaussianBlur(np.where(anel, pf**2, 0).astype(np.float32), (0, 0), sig)
        desvio = np.sqrt(np.maximum(np.where(den > 1e-3, num2 / np.maximum(den, 1e-6), geral**2) - piso**2, 0))
        piso = piso + args.piso_margem * desvio
        alvo_z = piso[qi[:, 1], qi[:, 0]]
        desce = ~fica & (zc_n < alvo_z)
        n_rebaixados = int(desce.sum())
        cam = novo @ r.T + t
        cam[desce] *= (alvo_z[desce] / zc_n[desce])[:, None]
        novo = (cam - t) @ r
        cv2.imwrite(str(args.saida / "piso.png"), np.clip(255 * (piso - np.percentile(pf[vis], 1)) / max(
            float(np.ptp(np.percentile(pf[vis], [1, 99]))), 1e-9), 0, 255).astype(np.uint8))
        fica = np.ones(len(v), bool)
    ff = fica[faces].all(1)
    if args.movimento == "rigido":
        ff &= (rot_v[faces] == rot_v[faces][:, :1]).all(1)
    saida_m = trimesh.Trimesh(novo, faces[ff], process=False)
    saida_m.remove_unreferenced_vertices()
    candidato = args.saida / ("esculpida" + args.malha.suffix.lower())
    saida_m.export(candidato)

    # Painel: silhueta de entrada e de saída no referencial da foto, com os dentes da foto.
    sil_antes = splat(sg * uv @ rg.T + tg, res, nucleo_splat).astype(bool)
    sil_depois = splat(uv_foto[np.unique(faces[ff])], res, nucleo_splat).astype(bool) if ff.any() else np.zeros_like(silhueta)
    paineis = []
    for titulo, sil in (("entrada", sil_antes), ("saida", sil_depois)):
        im = np.zeros((res, res, 3), np.uint8)
        im[sil] = (90, 90, 90)
        for reg, (i, m) in zip(registros, dentes):
            cs_, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cor = {"ajustado": (0, 255, 0), "mantido_encaixe_fraco": (0, 200, 255)}.get(reg["estado"], (0, 0, 255))
            cv2.drawContours(im, cs_, -1, cor, 2)
        cv2.putText(im, f"{titulo} | IoU com os dentes da foto {iou(sil, ocupado):.3f}", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
        paineis.append(im)
    cv2.imwrite(str(args.saida / "painel.png"), np.hstack(paineis))

    estados = [g["estado"] for g in registros]
    area = lambda fs: float(np.linalg.norm(np.cross(v[fs[:, 1]] - v[fs[:, 0]], v[fs[:, 2]] - v[fs[:, 0]]), axis=1).sum())
    rel = dict(malha=descricao(args.malha), oclusal=descricao(args.oclusal), deteccoes=descricao(args.deteccoes),
               codigo=descricao(Path(__file__)), candidato=descricao(candidato),
               parametros={a: getattr(args, a) for a in ("arcada", "movimento", "folga", "folga_mantidos", "abstencao", "vaos", "corte", "piso_sigma", "piso_margem", "vaos_modo", "vao_minimo", "vao_largura", "fundo_raios", "referencia", "criterio", "esculpir_mantidos", "resolucao", "giro_max",
                                                         "penalidade_giro", "iou_minimo", "razao_area", "mistura")},
               camera=dict(escala=escala, dx=dx, dy=dy, iou_resolucao_condicao=iou_camera),
               referencial=dict(escala=float(sg), giro_graus=float(np.degrees(np.arctan2(rg[1, 0], rg[0, 0]))), translacao_px=list(map(float, tg))),
               dentes_na_foto=len(dentes), ajustados=estados.count("ajustado"),
               mantidos=estados.count("mantido_encaixe_fraco"), sem_malha=estados.count("sem_malha_sob_o_dente_da_foto"),
               fracao_area_removida=1.0 - area(faces[ff]) / area(faces),
               vertices_cortados_em_vao=n_vao, vertices_rebaixados=n_rebaixados, corredores_de_vao=n_corredores,
               iou_uniao_dentes_x_condicao=iou(ocupado, alvo),
               fracao_condicao_sem_dente_detectado=float((alvo & ~ocupado).sum() / max(alvo.sum(), 1)),
               iou_dentes_foto_entrada=iou(sil_antes, ocupado), iou_dentes_foto_saida=iou(sil_depois, ocupado),
               componentes=int(len(saida_m.split(only_watertight=False))) if len(saida_m.faces) < 3_000_000 else None,
               dentes=registros, estado="candidato_nao_promovido; exige avaliacao independente")
    (args.saida / "relatorio.json").write_text(json.dumps(rel, indent=2) + "\n")
    print("dentes", len(dentes), "ajustados", rel["ajustados"], "mantidos", rel["mantidos"], "sem malha", rel["sem_malha"],
          "| area removida", round(rel["fracao_area_removida"], 3), "| IoU dentes da foto", round(rel["iou_dentes_foto_entrada"], 3),
          "->", round(rel["iou_dentes_foto_saida"], 3), flush=True)


if __name__ == "__main__":
    main()
