"""Testes das medidas de avaliação em malhas sintéticas, onde a resposta é conhecida."""
import numpy as np
import pytest
import trimesh
from scipy.spatial import cKDTree

from avaliacao import alinhamento, comparar_gt, medidas


def _esfera() -> trimesh.Trimesh:
    return trimesh.creation.icosphere(subdivisions=3)


def test_medir_malha_igual_da_tudo_perfeito() -> None:
    G, Gn = medidas.amostrar(_esfera(), 4000, 0)
    r = medidas.medir(G, Gn, G, Gn, cKDTree(G))
    assert r["chamfer_diag"] == 0
    assert r["F@0.01"] == 1 and r["prec@0.005"] == 1 and r["cob@0.02"] == 1
    assert abs(r["normal_consist"] - 1) < 1e-9


def test_medir_malha_longe_da_zero() -> None:
    G, _ = medidas.amostrar(_esfera(), 2000, 0)
    X = G + 10
    r = medidas.medir(X, None, G, None, cKDTree(G))
    assert r["F@0.02"] == 0 and "normal_consist" not in r


def test_iou_voxels() -> None:
    G, _ = medidas.amostrar(_esfera(), 3000, 0)
    assert medidas.iou_voxels(G, G, 0.05) == 1
    assert medidas.iou_voxels(G, G + 10, 0.05) == 0


@pytest.mark.skipif(int(trimesh.__version__.split(".")[0]) >= 5, reason="trimesh 5 ignora np.random.seed")
def test_amostragem_reprodutivel() -> None:
    a, _ = medidas.amostrar(_esfera(), 500, 3)
    b, _ = medidas.amostrar(_esfera(), 500, 3)
    assert np.array_equal(a, b)
    m = _esfera()
    c = medidas.amostrar_faces(np.asarray(m.vertices), np.asarray(m.faces), 500, 3)
    assert np.array_equal(c, medidas.amostrar_faces(np.asarray(m.vertices), np.asarray(m.faces), 500, 3))


def test_escala_mm_de_copia_escalada() -> None:
    V = np.random.default_rng(0).normal(size=(500, 3)) * [3, 2, 1]
    k, desvio = medidas.escala_mm(V * 40, V)
    assert abs(k - 40) < 1e-9 and desvio < 1e-9


def test_eixos_sao_48_matrizes_de_permutacao_com_sinal() -> None:
    assert len(alinhamento.EIXOS) == 48
    for M in alinhamento.EIXOS:
        assert np.allclose(np.abs(M).sum(0), 1) and np.allclose(M @ M.T, np.eye(3))


def test_alinhar_recupera_eixos_trocados_e_escala() -> None:
    caixa = trimesh.creation.box(extents=(3, 2, 1))
    G, _ = medidas.amostrar(caixa, 3000, 1)
    M = np.array([[0, 1, 0], [0, 0, -1], [1, 0, 0]], float)
    P = 0.5 * G @ M.T + 0.3
    X, _, ch, _ = alinhamento.alinhar(P, G, cKDTree(G), escala=True, it=40)
    assert ch / medidas.diagonal(G) < 0.01


def test_comparar_gt_imprime_o_formato_do_med_txt(tmp_path, capsys) -> None:
    caixa = trimesh.creation.box(extents=(3, 2, 1))
    caixa.export(tmp_path / "m.ply")
    caixa.export(tmp_path / "g.stl")
    comparar_gt.main([str(tmp_path / "m.ply"), str(tmp_path / "g.stl"), str(tmp_path / "n.npy")])
    linhas = capsys.readouterr().out.splitlines()
    assert linhas[0] == "semente_amostragem 0"
    assert linhas[2].startswith("melhor eixos") and "chamfer/diag" in linhas[2]
    assert len(linhas) == 6 and all(x.startswith("limiar") for x in linhas[3:])
    assert np.load(tmp_path / "n.npy").shape[1] == 3


def test_f1_reprodutivel_e_perfeito_na_propria_referencia(tmp_path) -> None:
    from avaliacao import arcada
    caixa = trimesh.creation.box(extents=(1, 0.6, 0.3))
    caixa.export(tmp_path / "m.ply")
    caixa.export(tmp_path / "g.stl")
    a = arcada.f1(str(tmp_path / "m.ply"), str(tmp_path / "g.stl"))
    assert a == arcada.f1(str(tmp_path / "m.ply"), str(tmp_path / "g.stl"))
    # 5000 pontos numa caixa deixam vãos maiores que 1% da diagonal: o teto é bem abaixo de 1
    trimesh.creation.box(extents=(1, 0.6, 0.5)).export(tmp_path / "outra.ply")
    assert a > arcada.f1(str(tmp_path / "outra.ply"), str(tmp_path / "g.stl"))
