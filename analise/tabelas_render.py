"""Tabelas da validação por entrada (renderização e fotografias), da escolha do passo e do custo (Cap. 5 e 6).

Entrada: por_arcada.csv, uma linha por (entrada, modelo, arcada) com as colunas entrada, modelo, base, treino, passo,
semente_geracao, uid, paciente, maxilar, grupo e as métricas (cobertura_2pct, precisao_2pct, chamfer_diag, F1 e a
métrica por dente v1: lugar, forma, presentes, sobra); e, opcional, tempos_por_arcada.csv (uma linha por etapa).
Saída, na pasta pedida:
  resumo.csv               por (entrada, modelo, métrica): n, média, mediana, dp, IC 95% t e bootstrap por paciente
  pareado_vs_original.csv  cada modelo x original da mesma entrada nas mesmas arcadas (Holm dentro de cada entrada);
                           só a malha principal (a medoide) do treino de semente 0
  pareado_vs_outra.csv     o mesmo contra o escaneamento de outra pessoa, nas arcadas fora da reserva
  variacao_sementes.csv    variação entre as 6 sementes de geração e entre os 3 treinos
  tempos_resumo.csv        tempo, CPU, RAM e VRAM por (entrada, modelo, etapa); etapas com erro ficam fora das médias

Uso: python -m analise.tabelas_render por_arcada.csv PASTA_SAIDA [--tempos tempos_por_arcada.csv]
"""
import argparse
import os
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from analise.estatistica import pareado, resumo_col
from analise.tabelas_validacao import AJUSTE

METRICAS = ["cobertura_2pct", "precisao_2pct", "chamfer_diag", "F1", "lugar", "forma", "presentes", "sobra"]
MENOR_MELHOR = {"chamfer_diag", "sobra"}
N_SEMENTES_GERACAO = 6
S1, S2 = f"{AJUSTE}_s1", f"{AJUSTE}_s2"


def resumo(df: pd.DataFrame, met: Sequence[str]) -> pd.DataFrame:
    res = []
    for (e, m), g in df.groupby(["entrada", "modelo"], sort=False):
        for c in met:
            s = g[["uid", "paciente", c]].dropna()
            if len(s):
                res.append(dict(entrada=e, modelo=m, metrica=c, **resumo_col(s[c].to_numpy(float), s.paciente.to_numpy())))
    return pd.DataFrame(res)


def variacao_sementes(df: pd.DataFrame, met: Sequence[str]) -> pd.DataFrame:
    """Geração: dp entre as 6 sementes de cada arcada e a média disso. Treino: dp entre as médias dos 3 treinos."""
    var = []
    g6 = df[df.semente_geracao != "medoide"]
    for (b, u), g in g6.groupby(["base", "uid"]):
        if len(g) == N_SEMENTES_GERACAO:
            for c in met:
                x = g[c].dropna().to_numpy(float)
                if len(x) == N_SEMENTES_GERACAO:
                    var.append(dict(tipo="geracao_por_arcada", modelo=b, uid=u, metrica=c, n=len(x), media=x.mean(),
                                    dp=x.std(ddof=1), minimo=x.min(), maximo=x.max()))
    vg = pd.DataFrame(var)
    if len(vg):
        for (b, c), g in vg.groupby(["modelo", "metrica"]):
            var.append(dict(tipo="geracao_resumo", modelo=b, metrica=c, n=len(g), media=g.media.mean(), dp=g.dp.mean(),
                            minimo=g.dp.min(), maximo=g.dp.max()))
    tr = df[(df.entrada == "foto") & df.treino.str.match(rf"{AJUSTE}_s\d") & (df.semente_geracao == "medoide")]
    for p, g in tr.groupby("passo"):
        us = set.intersection(*[set(x.uid) for _, x in g.groupby("treino")]) if g.treino.nunique() == 3 else set()
        if len(us) >= 3:
            for c in met:
                m3 = g[g.uid.isin(us)].groupby("treino")[c].mean().dropna()
                if len(m3) == 3:
                    var.append(dict(tipo="treino_resumo", modelo=f"{AJUSTE}_{p}", metrica=c, n=len(us), media=m3.mean(),
                                    dp=m3.std(ddof=1), minimo=m3.min(), maximo=m3.max(),
                                    **{f"media_{k}": v for k, v in m3.items()}))
    return pd.DataFrame(var)


def tempos_resumo(tp: pd.DataFrame) -> pd.DataFrame:
    for c in ["wall_s", "cpu_user_s", "cpu_sys_s", "ram_pico_mb", "vram_pico_mb"]:
        tp[c] = pd.to_numeric(tp[c], errors="coerce")
    tp["erro"] = tp.status.astype(str).str.startswith("erro")
    ok = tp[~tp.erro]
    tr = ok.groupby(["entrada", "modelo", "etapa"], sort=False).agg(
        n=("uid", "nunique"), wall_media_s=("wall_s", "mean"), wall_mediana_s=("wall_s", "median"),
        cpu_user_media_s=("cpu_user_s", "mean"), ram_pico_media_mb=("ram_pico_mb", "mean"),
        ram_pico_max_mb=("ram_pico_mb", "max"), vram_pico_media_mb=("vram_pico_mb", "mean"),
        vram_pico_max_mb=("vram_pico_mb", "max")).reset_index()
    chave = ["entrada", "modelo", "etapa"]
    erros = tp[tp.erro].groupby(chave).size().rename("n_erro").reset_index()
    tr = tr.merge(erros, how="outer", on=chave).fillna({"n_erro": 0, "n": 0})
    tr["n_erro"] = tr.n_erro.astype(int)
    return tr[["entrada", "modelo", "etapa", "n", "n_erro"] + [c for c in tr.columns if c not in chave + ["n", "n_erro"]]]


def gerar(df: pd.DataFrame, saida: str, tempos: Optional[pd.DataFrame] = None) -> None:
    os.makedirs(saida, exist_ok=True)
    met = [c for c in METRICAS if c in df]
    resumo(df, met).to_csv(f"{saida}/resumo.csv", index=False, float_format="%.4f")
    variacao_sementes(df, met).to_csv(f"{saida}/variacao_sementes.csv", index=False, float_format="%.4f")
    if tempos is not None:
        tempos_resumo(tempos).to_csv(f"{saida}/tempos_resumo.csv", index=False, float_format="%.1f")
    principal = (df.semente_geracao == "medoide") & ~df.treino.isin([S1, S2])

    def por_entrada(ref: str, mets: Sequence[str], livre: bool) -> pd.DataFrame:
        fs = []
        for e in ("render", "foto"):
            sub = df[principal & ((df.entrada == e) | ((df.entrada == "scan") & (ref == "outra")))]
            if livre:
                sub = sub[sub.grupo == "livre"]
            r = pareado(sub, ref, mets, "outra pessoa" if ref == "outra" else "original", MENOR_MELHOR)
            if len(r):
                r.insert(0, "entrada", e)
                fs.append(r)
        return pd.concat(fs) if fs else pd.DataFrame()
    por_entrada("original", met, False).to_csv(f"{saida}/pareado_vs_original.csv", index=False, float_format="%.4g")
    por_entrada("outra", [c for c in met if c in ("lugar", "forma", "presentes", "sobra", "F1")], True).to_csv(
        f"{saida}/pareado_vs_outra.csv", index=False, float_format="%.4g")


def ler(caminho: str) -> pd.DataFrame:
    df = pd.read_csv(caminho, dtype={"semente_geracao": str})
    df["passo"] = df.passo.astype("Int64")
    for c in ("treino", "base"):
        df[c] = df[c].fillna(df.modelo).astype(str)
    return df


def main(argv: Sequence[str] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("por_arcada")
    p.add_argument("saida")
    p.add_argument("--tempos", default=None)
    a = p.parse_args(argv)
    tp = None
    if a.tempos:
        tp = pd.read_csv(a.tempos, dtype={"gpu": str})
    gerar(ler(a.por_arcada), a.saida, tp)


if __name__ == "__main__":
    main()
