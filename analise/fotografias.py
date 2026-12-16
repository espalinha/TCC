"""Tabelas do pós-processamento guiado pelas fotografias (Cap. 6).

Lê <PASTA>/<uid>/aval/relatorio.json da avaliação de cada arcada (alinhamento fixo da malha original) e grava em
<PASTA>/csv/:
  metricas_por_arcada.csv  uma linha por (arcada, condição): Chamfer e lados, sobra/falta, IoU de voxels, métrica por dente
  por_dente.csv            uma linha por (arcada, condição, coroa do scan)
  processamento.csv        estatísticas do corte e do fechamento de bordas por arcada
  resumo.csv               por (grupo, condição, métrica): n, pacientes, média, mediana, dp
  pareado.csv              condição − TeethDreamer nas mesmas arcadas, por grupo: diferença média, IC 95% bootstrap de
                           pacientes (10 000, semente 0), Wilcoxon por arcada, melhores/piores
A métrica por dente (md3_*) só entra no resumo e no pareado fora da reserva da validação da métrica.
Grupos: desenvolvimento (arcadas usadas nas escolhas), nova, nova_paciente_independente (paciente sem nenhuma
arcada no desenvolvimento) e todas. Só "nova" é validação; "desenvolvimento" repete a escolha.

Uso: python -m analise.fotografias PASTA ARCADAS_DESENVOLVIMENTO.txt RESERVA.json [--excluir PREFIXO,...] [--csv SUBPASTA]
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Dict, List, Sequence

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

CORTE_V3 = 1.0  # custo de coroa sem registro (avaliacao.por_dente.CORTE)
MENOR = ['chamfer_mm', 'malha_ate_coroas_mm', 'coroas_ate_malha_mm', 'sobra_mm2', 'falta_mm2',
         'md3_custo_mm', 'md3_dt_mm', 'md3_ang_graus']
MAIOR = ['iou_2pct', 'iou_1pct', 'md3_lugar', 'md3_forma', 'md3_presentes', 'md3_registrados', 'md3_no_lugar']
GRUPOS: Dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    'desenvolvimento': lambda df: df.grupo == 'desenvolvimento',
    'nova': lambda df: df.grupo == 'nova',
    'nova_paciente_independente': lambda df: (df.grupo == 'nova') & ~df.paciente_no_desenvolvimento,
    'todas': lambda df: df.grupo.notna(),
}
CAMPOS_CORTE = ('dentes_na_foto', 'ajustados', 'mantidos', 'sem_malha', 'fracao_area_removida', 'vertices_cortados_em_vao',
                'corredores_de_vao', 'iou_uniao_dentes_x_condicao', 'fracao_condicao_sem_dente_detectado',
                'iou_dentes_foto_entrada', 'iou_dentes_foto_saida', 'componentes')


def resumo_v3(ds: List[Dict]) -> Dict[str, float]:
    ok = [d for d in ds if d.get('ok')]
    pres = [d for d in ds if d['presente'] >= .5]
    return dict(md3_n_dentes=len(ds), md3_lugar=np.mean([d['lugar'] for d in ds]),
                md3_forma=np.mean([d['forma'] for d in pres]) if pres else np.nan,
                md3_presentes=len(pres) / len(ds), md3_registrados=len(ok) / len(ds),
                md3_custo_mm=np.mean([d['custo'] if d.get('ok') else CORTE_V3 for d in ds]),
                md3_dt_mm=np.median([d['dt'] for d in ok]) if ok else np.nan,
                md3_ang_graus=np.median([abs(d['ang']) for d in ok]) if ok else np.nan,
                md3_no_lugar=sum(d['dt'] <= .5 for d in ok) / len(ds))


def boot(dif: np.ndarray, pac: np.ndarray, n: int = 10000, semente: int = 0) -> np.ndarray:
    grupos = [dif[pac == p] for p in np.unique(pac)]
    rng = np.random.default_rng(semente)
    medias = [np.concatenate([grupos[i] for i in rng.integers(len(grupos), size=len(grupos))]).mean() for _ in range(n)]
    return np.percentile(medias, [2.5, 97.5])


def gerar(pasta: Path, dev: set, reserva: set, excluir: Sequence[str], sub_csv: str = 'csv') -> None:
    pac_dev = {u.rsplit('_', 1)[0] for u in dev}
    linhas, dentes, proc = [], [], []
    for rel in sorted(pasta.glob('*/aval/relatorio.json')):
        r = json.loads(rel.read_text())
        u = r['uid']
        if any(u.startswith(x) for x in excluir):
            continue
        pac, maxilar = u.rsplit('_', 1)
        base = dict(uid=u, paciente=pac, maxilar=maxilar, grupo='desenvolvimento' if u in dev else 'nova',
                    paciente_no_desenvolvimento=pac in pac_dev, reserva_metrica=u in reserva,
                    custo_alinhamento=r['custo_alinhamento'])
        p = rel.parent.parent
        rc = json.loads((p / 'corte/relatorio.json').read_text())
        rf = json.loads((p / 'corte_fechado.json').read_text())
        proc.append(dict(uid=u, grupo=base['grupo'], **{k: rc.get(k) for k in CAMPOS_CORTE}, **rf))
        for cond, c in r['condicoes'].items():
            v3 = c.get('v3') or {}
            ds = v3.get('dentes') or []
            linhas.append(dict(base, condicao=cond, **{k: c.get(k) for k in MENOR[:5] + MAIOR[:2]},
                               area_mm2=c['area_mm2'], v3_usaveis=len(v3.get('fdis_usaveis', [])),
                               v3_dt_mediana_usaveis_mm=v3.get('dt_mediana_mm'), v3_ausentes=len(v3.get('ausentes', [])),
                               **(resumo_v3(ds) if ds else {})))
            for d in ds:
                dentes.append(dict(uid=u, grupo=base['grupo'], reserva_metrica=base['reserva_metrica'], condicao=cond, **d,
                                   falta_dente_mm2=c['falta_por_dente_mm2'].get(str(d['fdi']))))
    if not linhas:
        sys.exit('nenhum relatorio.json em ' + str(pasta))
    df = pd.DataFrame(linhas)
    out = pasta / sub_csv
    out.mkdir(exist_ok=True)
    df.to_csv(out / 'metricas_por_arcada.csv', index=False, float_format='%.4f')
    pd.DataFrame(dentes).to_csv(out / 'por_dente.csv', index=False, float_format='%.4f')
    pd.DataFrame(proc).to_csv(out / 'processamento.csv', index=False, float_format='%.4f')
    df.loc[df.reserva_metrica, [c for c in df if c.startswith('md3_')]] = np.nan  # só para resumo/pareado

    mets = [m for m in MENOR + MAIOR if m in df]
    res, par = [], []
    for g, sel in GRUPOS.items():
        sub = df[sel(df)]
        for cond, sc in sub.groupby('condicao', sort=False):
            for m in mets:
                x = sc[m].dropna()
                res.append(dict(grupo=g, condicao=cond, metrica=m, n=len(x), pacientes=sc.loc[x.index, 'paciente'].nunique(),
                                media=x.mean(), mediana=x.median(), dp=x.std(ddof=1)))
        piv = {m: sub.pivot(index='uid', columns='condicao', values=m) for m in mets}
        pac = sub.drop_duplicates('uid').set_index('uid').paciente
        for cond in [c for c in sub.condicao.unique() if c != 'TeethDreamer']:
            for m in mets:
                p = piv[m][['TeethDreamer', cond]].dropna()
                if len(p) < 2:
                    continue
                dif = (p[cond] - p['TeethDreamer']).to_numpy()
                melhor = -dif if m in MENOR else dif
                lim = 0.02 if m.endswith('_mm') else 0
                ic = boot(dif, pac[p.index].to_numpy())
                par.append(dict(grupo=g, condicao=cond, metrica=m, sentido='menor melhor' if m in MENOR else 'maior melhor',
                                n=len(p), pacientes=pac[p.index].nunique(), media_teethdreamer=p['TeethDreamer'].mean(),
                                media_condicao=p[cond].mean(), diferenca_media=dif.mean(),
                                variacao_pct=100 * dif.mean() / p['TeethDreamer'].mean(), ic95_inf=ic[0], ic95_sup=ic[1],
                                wilcoxon_p=wilcoxon(dif).pvalue if np.any(dif) else np.nan,
                                melhores=int((melhor > lim).sum()), piores=int((melhor < -lim).sum())))
    pd.DataFrame(res).to_csv(out / 'resumo.csv', index=False, float_format='%.4f')
    pd.DataFrame(par).to_csv(out / 'pareado.csv', index=False, float_format='%.4g')
    print(f'{df.uid.nunique()} arcadas, {len(df)} linhas -> {out}')


def main(argv: Sequence[str] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('pasta')
    p.add_argument('desenvolvimento', help='arquivo com as arcadas de desenvolvimento, uma por linha')
    p.add_argument('reserva', help='JSON {"uids": [...]} com a reserva da validação da métrica por dente')
    p.add_argument('--excluir', default='', help='prefixos de arcada a tirar por erro de dado, separados por vírgula')
    p.add_argument('--csv', default='csv')
    a = p.parse_args(argv)
    gerar(Path(a.pasta), set(Path(a.desenvolvimento).read_text().split()),
          set(json.loads(Path(a.reserva).read_text())['uids']), [x for x in a.excluir.split(',') if x], a.csv)


if __name__ == '__main__':
    main()
