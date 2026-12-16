"""Tabelas da validação por fotografias (Cap. 6) a partir das medidas por arcada.

Entrada: metricas_por_arcada.csv, uma linha por (entrada, modelo, arcada), com as colunas de identificação
(entrada, modelo, treino, passo, uid, paciente, maxilar, grupo) e uma coluna por métrica.
Saída, na pasta pedida:
  resumo.csv               por (entrada, modelo, métrica): n, média, mediana, dp, IC 95% t e bootstrap por paciente
  pareado_vs_original.csv  modelo − original nas mesmas arcadas; família principal (treino s0, 3 passos) e as
                           complementares (média das 3 sementes de treino por arcada; s1 e s2 separados)
  pareado_vs_outra.csv     controle da métrica por dente: malha do modelo x escaneamento de outra pessoa
  variacao_treino.csv      média de cada semente de treino nas arcadas comuns e dp entre as 3

Uso: python -m analise.tabelas_validacao metricas_por_arcada.csv PASTA_SAIDA
"""
import argparse
import os
from typing import List, Sequence

import pandas as pd

from analise.estatistica import pareado, resumo_col

GLOBAIS = ["chamfer_diag", "chamfer_mm", "iou_2pct", "iou_1pct", "cobertura_2pct", "precisao_2pct"]
DENTE = ["md3_lugar", "md3_forma", "md3_presentes", "md3_registrados", "md3_custo_mm", "md3_dt_mm", "md3_ang_graus", "md3_no_lugar"]
DENTE_V1 = ["v1_lugar", "v1_forma", "v1_presentes", "v1_sobra"]
MENOR_MELHOR = {"chamfer_diag", "sobra", "chamfer_mm", "md3_custo_mm", "md3_dt_mm", "md3_ang_graus", "v1_sobra"}
# modelos: "original" (TeethDreamer sem ajuste) e "<treino>_s<semente>_<passo>" (ajuste fino, 3 sementes de treino)
AJUSTE = "v10f"  # prefixo dos modelos do ajuste fino com fotografias nos CSVs das medidas
S0, S1, S2, MEDIA3 = f"{AJUSTE}_s0", f"{AJUSTE}_s1", f"{AJUSTE}_s2", f"{AJUSTE}_media3"


def metricas(df: pd.DataFrame) -> List[str]:
    return [c for c in GLOBAIS + ["F1"] + DENTE + DENTE_V1 if c in df]


def com_media3(df: pd.DataFrame, met: Sequence[str]) -> pd.DataFrame:
    """Acrescenta, por passo e arcada, a média das 3 sementes de treino (modelo <ajuste>_media3_<passo>)."""
    f3 = df[(df.entrada == "foto") & df.treino.str.match(rf"{AJUSTE}_s\d")]
    extra = []
    for (p, u), g in f3.groupby(["passo", "uid"]):
        if g.treino.nunique() == 3:
            extra.append(dict(entrada="foto", modelo=f"{MEDIA3}_{p}", treino=MEDIA3, passo=p, uid=u, paciente=g.paciente.iloc[0],
                              maxilar=g.maxilar.iloc[0], grupo=g.grupo.iloc[0], **{c: g[c].mean() for c in met}))
    return pd.concat([df, pd.DataFrame(extra)], ignore_index=True) if extra else df


def resumo(dfe: pd.DataFrame, met: Sequence[str]) -> pd.DataFrame:
    res = []
    for (e, m), g in dfe.groupby(["entrada", "modelo"], sort=False):
        for c in met:
            s = g[["paciente", c]].dropna()
            if len(s):
                res.append(dict(entrada=e, modelo=m, metrica=c, **resumo_col(s[c].to_numpy(float), s.paciente.to_numpy())))
    return pd.DataFrame(res)


def familia(sub: pd.DataFrame, ref: str, mets: Sequence[str], nome: str, rotulo: str) -> pd.DataFrame:
    r = pareado(sub, ref, mets, nome, MENOR_MELHOR)
    if len(r):
        r.insert(0, "familia", rotulo)
        r.insert(0, "entrada", "foto")
    return r


def pareado_vs_original(dfe: pd.DataFrame, met: Sequence[str]) -> pd.DataFrame:
    foto = dfe[dfe.entrada == "foto"]
    s0 = foto[foto.treino.isin(["original", S0])]
    m3 = foto[foto.treino.isin(["original", MEDIA3])]
    tudo = foto[foto.treino != MEDIA3]
    return pd.concat([familia(s0, "original", met, "original", f"principal: {S0}, 3 passos (Holm entre os 3)"),
                      familia(m3, "original", met, "original", "complementar: média de s0, s1 e s2 por arcada (Holm entre os 3)"),
                      familia(tudo[tudo.treino.isin(["original", S1, S2])], "original", met, "original",
                              f"complementar: {S1} e {S2}, 3 passos cada (Holm entre os 6)")])


def pareado_vs_outra(dfe: pd.DataFrame) -> pd.DataFrame:
    liv = dfe[(dfe.grupo == "livre") & ((dfe.entrada == "foto") & dfe.treino.isin(["original", S0]) | (dfe.entrada == "scan"))]
    return familia(liv, "outra", [c for c in DENTE if c in dfe], "outra pessoa", "controle: malha do modelo x scan de outra pessoa")


def variacao_treino(df: pd.DataFrame, met: Sequence[str]) -> pd.DataFrame:
    f3 = df[(df.entrada == "foto") & df.treino.str.match(rf"{AJUSTE}_s\d")]
    var = []
    for p, g in f3.groupby("passo"):
        us = set.intersection(*[set(x.uid) for _, x in g.groupby("treino")]) if g.treino.nunique() == 3 else set()
        for c in met:
            gg = g[g.uid.isin(us)][["treino", c]].dropna()
            m3_ = gg.groupby("treino")[c].mean()
            if len(m3_) == 3:
                var.append(dict(modelo=f"{AJUSTE}_{p}", metrica=c, n_arcadas=int(gg.groupby("treino").size().min()), media=m3_.mean(),
                                dp_entre_treinos=m3_.std(ddof=1), minimo=m3_.min(), maximo=m3_.max(),
                                **{f"media_{k}": v for k, v in m3_.items()}))
    return pd.DataFrame(var)


def gerar(df: pd.DataFrame, saida: str) -> None:
    os.makedirs(saida, exist_ok=True)
    met = metricas(df)
    dfe = com_media3(df, met)
    resumo(dfe, met).to_csv(f"{saida}/resumo.csv", index=False, float_format="%.4f")
    pareado_vs_original(dfe, met).to_csv(f"{saida}/pareado_vs_original.csv", index=False, float_format="%.4g")
    if any(c in df for c in DENTE):
        pareado_vs_outra(dfe).to_csv(f"{saida}/pareado_vs_outra.csv", index=False, float_format="%.4g")
    variacao_treino(df, met).to_csv(f"{saida}/variacao_treino.csv", index=False, float_format="%.4f")


def ler(caminho: str) -> pd.DataFrame:
    df = pd.read_csv(caminho)
    df["passo"] = df.passo.astype("Int64")
    df["treino"] = df.treino.fillna(df.modelo).astype(str)
    return df


def main(argv: Sequence[str] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("metricas_por_arcada")
    p.add_argument("saida")
    a = p.parse_args(argv)
    gerar(ler(a.metricas_por_arcada), a.saida)


if __name__ == "__main__":
    main()
