"""Refaz os testes pareados com a média por paciente (as duas arcadas de um paciente não são independentes).

validacao: para cada linha de pareado_vs_original.csv e pareado_vs_outra.csv (tabelas_validacao), reconstrói a
  diferença por arcada e confere que reproduz dif_media e p_t; tira a média das diferenças das arcadas de cada
  paciente e refaz o t de uma amostra e o Wilcoxon, com Holm nas mesmas famílias; mede a correlação entre a
  diferença da arcada inferior e a da superior. Grava pareado_por_paciente.csv e lista as decisões que mudam.
fotografias: o mesmo Wilcoxon por paciente para o pareado.csv do pós-processamento (fotografias.py).

Uso: python -m analise.por_paciente validacao PASTA_TABELAS PASTA_SAIDA
     python -m analise.por_paciente fotografias PASTA_CSV
"""
import argparse
import os
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats

from analise.estatistica import holm
from analise.fotografias import GRUPOS
from analise.tabelas_validacao import AJUSTE, MEDIA3


def valores(f: pd.DataFrame, modelo: str, metrica: str) -> pd.Series:
    """Série por uid da métrica de um modelo; nos modelos da média das 3 sementes, a média por arcada."""
    if modelo.startswith(f"{MEDIA3}_"):
        p = modelo.rsplit("_", 1)[1]
        partes = [valores(f, f"{AJUSTE}_s{s}_{p}", metrica) for s in range(3)]
        us = sorted(set.intersection(*[set(x.index) for x in partes]))
        return sum(x[us] for x in partes) / 3
    return f[f.modelo == modelo].set_index("uid")[metrica].dropna()


def wilcoxon(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    if not np.any(x != 0):
        return 1.0
    try:
        return stats.wilcoxon(x).pvalue
    except ValueError:
        return np.nan


def validacao(pasta: str, saida: str) -> pd.DataFrame:
    os.makedirs(saida, exist_ok=True)
    d = pd.read_csv(f"{pasta}/metricas_por_arcada.csv")
    f = d[d.entrada == "foto"]
    outra = d[d.modelo == "outra"].set_index("uid")
    linhas = []
    for nome in ["pareado_vs_original.csv", "pareado_vs_outra.csv"]:
        par = pd.read_csv(f"{pasta}/{nome}")
        for _, r in par.iterrows():
            a = valores(f, r.modelo, r.metrica)
            b = outra[r.metrica].dropna() if r.referencia == "outra pessoa" else valores(f, r.referencia, r.metrica)
            us = sorted(set(a.index) & set(b.index))
            dif = (a[us] - b[us]).astype(float)
            pac = pd.Series([u.rsplit("_", 1)[0] for u in us], index=us)
            maxi = pd.Series([u.rsplit("_", 1)[1] for u in us], index=us)
            mp = dif.groupby(pac).mean()
            w = pd.DataFrame({"d": dif, "pac": pac, "max": maxi}).pivot_table(index="pac", columns="max", values="d").dropna()
            r_si = stats.pearsonr(w["lower"], w["upper"])[0] if len(w) >= 3 and w.std().min() > 0 else np.nan
            linhas.append(dict(
                arquivo=nome, familia=r.familia, metrica=r.metrica, modelo=r.modelo, referencia=r.referencia,
                n_arcadas=len(us), n_pacientes=len(mp), pares_sup_inf=len(w), r_sup_inf=r_si,
                dif_media_arcada=dif.mean(), dif_media_csv=r.dif_media,
                p_t_arcada=stats.ttest_1samp(dif, 0).pvalue, p_t_csv=r.p_t, p_t_holm_csv=r.p_t_holm,
                p_wilcoxon_holm_csv=r.p_wilcoxon_holm,
                dif_media_paciente=mp.mean(), p_t_paciente=stats.ttest_1samp(mp, 0).pvalue if len(mp) > 1 else np.nan,
                p_wilcoxon_paciente=wilcoxon(mp)))
    t = pd.DataFrame(linhas)
    for _, g in t.groupby(["arquivo", "familia", "metrica"]):
        t.loc[g.index, "p_t_holm_paciente"] = holm(g.p_t_paciente)
        t.loc[g.index, "p_wilcoxon_holm_paciente"] = holm(g.p_wilcoxon_paciente.fillna(1.0))
    t["reproduz_csv"] = np.isclose(t.dif_media_arcada, t.dif_media_csv, atol=1e-3) & np.isclose(t.p_t_arcada, t.p_t_csv, rtol=1e-2, atol=1e-4)
    t["muda_t"] = (t.p_t_holm_csv < .05) != (t.p_t_holm_paciente < .05)
    t["muda_wilcoxon"] = (t.p_wilcoxon_holm_csv < .05) != (t.p_wilcoxon_holm_paciente < .05)
    t.to_csv(f"{saida}/pareado_por_paciente.csv", index=False, float_format="%.5g")
    print(f"linhas: {len(t)}; reproduzem o CSV por arcada: {int(t.reproduz_csv.sum())}")
    print("r inferior x superior (chamfer_mm):", t[t.metrica == "chamfer_mm"].r_sup_inf.agg(["min", "max"]).round(2).tolist())
    cols = ["familia", "metrica", "modelo", "referencia", "p_t_holm_csv", "p_t_holm_paciente", "p_wilcoxon_holm_csv", "p_wilcoxon_holm_paciente"]
    print("\nmudam de decisão (t):")
    print(t[t.muda_t][cols].round(4).to_string(index=False))
    print("\nmudam de decisão (Wilcoxon):")
    print(t[t.muda_wilcoxon][cols].round(4).to_string(index=False))
    return t


def fotografias(pasta: str) -> pd.DataFrame:
    pasta = Path(pasta)
    df = pd.read_csv(pasta / "metricas_por_arcada.csv")
    par = pd.read_csv(pasta / "pareado.csv")
    linhas = []
    for _, r in par.iterrows():
        sub = df[GRUPOS[r.grupo](df)]
        if r.metrica.startswith("md3_"):
            sub = sub[~sub.reserva_metrica]
        piv = sub.pivot(index="uid", columns="condicao", values=r.metrica)[["TeethDreamer", r.condicao]].dropna()
        dif = piv[r.condicao] - piv["TeethDreamer"]
        pac = sub.drop_duplicates("uid").set_index("uid").paciente[dif.index]
        mp = dif.groupby(pac).mean()
        p = stats.wilcoxon(mp).pvalue if len(mp) > 1 and np.any(mp != 0) else np.nan
        linhas.append(dict(grupo=r.grupo, condicao=r.condicao, metrica=r.metrica, n_arcadas=len(dif),
                           n_pacientes=len(mp), diferenca_media=dif.mean(), diferenca_media_csv=r.diferenca_media,
                           wilcoxon_p_arcada_csv=r.wilcoxon_p, wilcoxon_p_paciente=p))
    t = pd.DataFrame(linhas)
    t["reproduz"] = np.isclose(t.diferenca_media, t.diferenca_media_csv, rtol=1e-3, atol=1e-4)
    t.to_csv(pasta / "pareado_por_paciente.csv", index=False, float_format="%.4g")
    print(f"{len(t)} linhas; reproduzem o pareado.csv: {int(t.reproduz.sum())}")
    print(t[(t.condicao == "corte_fechado")].drop(columns=["condicao", "diferenca_media_csv"]).round(4).to_string(index=False))
    return t


def main(argv: Sequence[str] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="qual", required=True)
    v = sub.add_parser("validacao")
    v.add_argument("pasta")
    v.add_argument("saida")
    f = sub.add_parser("fotografias")
    f.add_argument("pasta")
    a = p.parse_args(argv)
    if a.qual == "validacao":
        validacao(a.pasta, a.saida)
    else:
        fotografias(a.pasta)


if __name__ == "__main__":
    main()
