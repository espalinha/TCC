"""Fusão das 6 amostras num único NeuS x amostra única (medoide), nas mesmas arcadas (tab:ajuste-fotos-fusao).

Entrada: metricas_fusao.csv (uma linha por modelo e arcada, medida com avaliacao.arcada.medir e avaliacao.arcada.f1
sobre a malha da fusão; cobertura e precisão a 2% vêm do med.txt da fusão) e metricas_por_arcada.csv da validação
(amostra única). Teste por paciente (média das diferenças das arcadas de cada paciente): t de uma amostra, Wilcoxon,
Holm entre os 2 modelos de cada métrica, d_z e IC 95% bootstrap de pacientes (10 000, semente 0).

Uso: python -m analise.fusao metricas_fusao.csv metricas_por_arcada.csv SAIDA
"""
import argparse
import os
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats

from analise.estatistica import holm

MODELOS = ["original", "v10f_s0_3000"]
MET = ["chamfer_mm", "chamfer_diag", "iou_2pct", "iou_1pct", "cobertura_2pct", "precisao_2pct", "F1"]


def boot(mp: pd.Series, n: int = 10000) -> np.ndarray:
    rng = np.random.default_rng(0)
    v = mp.values
    return np.percentile([v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)], [2.5, 97.5])


def pareado(fu: pd.DataFrame, um: pd.DataFrame) -> pd.DataFrame:
    """fusão − amostra única por modelo e métrica, com a média por paciente."""
    um = um[(um.entrada == "foto") & um.modelo.isin(MODELOS)]
    fu = fu.rename(columns={"chamfer_diag_med": "chamfer_diag"})
    linhas = []
    for m in MODELOS:
        a = fu[fu.modelo == m].set_index("uid")
        b = um[um.modelo == m].set_index("uid")
        us = sorted(set(a.index) & set(b.index))
        for met in MET:
            dif = (a.loc[us, met] - b.loc[us, met]).astype(float).dropna()
            pac = dif.index.str.rsplit("_", n=1).str[0]
            mp = dif.groupby(pac).mean()
            lo, hi = boot(mp)
            menor = met.startswith("chamfer")
            linhas.append(dict(modelo=m, metrica=met, n_arcadas=len(dif), n_pacientes=len(mp), unica=b.loc[dif.index, met].mean(),
                               fusao=a.loc[dif.index, met].mean(), dif=dif.mean(), dif_pac=mp.mean(), ic_lo=lo, ic_hi=hi,
                               dz=mp.mean() / mp.std(ddof=1), fusao_melhor=int(((dif < 0) if menor else (dif > 0)).sum()),
                               p_t=stats.ttest_1samp(mp, 0).pvalue, p_w=stats.wilcoxon(mp).pvalue if (mp != 0).any() else 1.0))
    t = pd.DataFrame(linhas)
    for _, g in t.groupby("metrica"):
        t.loc[g.index, "p_t_holm"] = holm(g.p_t)
        t.loc[g.index, "p_w_holm"] = holm(g.p_w)
    return t


def main(argv: Sequence[str] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("metricas_fusao")
    p.add_argument("metricas_por_arcada")
    p.add_argument("saida")
    a = p.parse_args(argv)
    os.makedirs(a.saida, exist_ok=True)
    t = pareado(pd.read_csv(a.metricas_fusao), pd.read_csv(a.metricas_por_arcada))
    t.to_csv(f"{a.saida}/pareado_fusao.csv", index=False, float_format="%.5g")
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
