"""Testes da estatística: valores conhecidos e os números da monografia que saem dos dados publicados."""
from pathlib import Path

import numpy as np
import pandas as pd

from analise import controles, estatistica, renderizacoes, tabelas_validacao

RAIZ = Path(__file__).resolve().parents[2]


def test_holm_valores_conhecidos() -> None:
    assert np.allclose(estatistica.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert estatistica.holm([0.6, 0.9]).max() == 1.0


def test_resumo_col_e_bootstrap_por_paciente() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0])
    r = estatistica.resumo_col(x, np.array(["a", "a", "b", "b"]))
    assert r["n"] == 4 and r["n_pacientes"] == 2 and r["media"] == 2.5
    assert r["ic95_boot_inf"] >= 1.5 and r["ic95_boot_sup"] <= 3.5


def test_pareado_conta_vitorias_e_sentido() -> None:
    us = [f"p{i}_lower" for i in range(6)]
    df = pd.DataFrame(dict(modelo=["ref"] * 6 + ["m"] * 6, uid=us * 2,
                           chamfer_diag=[1, 1, 1, 1, 1, 1, .5, .6, .7, .8, .9, 1.2]))
    r = estatistica.pareado(df, "ref", ["chamfer_diag"], "ref", {"chamfer_diag"}).iloc[0]
    assert r.arcadas_modelo_melhor == 5 and r.arcadas_ref_melhor == 1
    assert r.dif_media < 0 and r.p_t_holm == r.p_t


def test_tabelas_validacao_gera_os_quatro_csv(tmp_path) -> None:
    linhas = []
    for k in range(4):
        u = f"p{k}_lower"
        linhas.append(dict(entrada="foto", modelo="original", treino="original", passo=pd.NA, uid=u, paciente=f"p{k}",
                           maxilar="lower", grupo="livre", chamfer_mm=1.0 + k / 10))
        for s in range(3):
            linhas.append(dict(entrada="foto", modelo=f"v10f_s{s}_1000", treino=f"v10f_s{s}", passo=1000, uid=u, paciente=f"p{k}",
                               maxilar="lower", grupo="livre", chamfer_mm=0.9 + k / 10 + s / 100))
    df = pd.DataFrame(linhas)
    df["passo"] = df.passo.astype("Int64")
    tabelas_validacao.gerar(df, str(tmp_path))
    v = pd.read_csv(tmp_path / "variacao_treino.csv")
    assert len(v) == 1 and abs(v.media[0] - 1.06) < 1e-9
    p = pd.read_csv(tmp_path / "pareado_vs_original.csv")
    assert set(p.modelo) == {"v10f_s0_1000", "v10f_media3_1000", "v10f_s1_1000", "v10f_s2_1000"}


def test_controles_estatistica() -> None:
    lo, hi = controles.wilson(10, 10)
    assert abs(hi - 1.0) < 1e-12 and 0.69 < lo < 0.73
    assert controles.mcnemar_exato(0, 0) == 1.0
    assert controles.mcnemar_exato(10, 0) < 0.01
    assert controles.auc([2, 3], [0, 1]) == 1.0 and controles.auc([1], [1]) == 0.5


def test_renderizacoes_reproduz_o_texto_do_capitulo() -> None:
    dados = renderizacoes.ler(str(RAIZ / "dados/renderizacoes_por_arcada.csv"), [])
    assert len(dados) == 67
    assert sum(d["ca"] > d["co"] for d in dados) == 61
    assert round(renderizacoes.ganho(dados), 3) == 0.061
    lo, hi = renderizacoes.boot(dados, renderizacoes.ganho, n=10000)
    assert (round(lo, 3), round(hi, 3)) == (0.048, 0.075)
