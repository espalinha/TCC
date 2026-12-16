"""Testes das funções de apoio dos programas do corte guiado pela fotografia."""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "posprocessamento"))

from apoio_corte import descricao, iou, melhor_rigido, splat, translacao  # noqa: E402


def _quadrado(dim: int, x: int, y: int, lado: int) -> np.ndarray:
    m = np.zeros((dim, dim), np.uint8)
    m[y:y + lado, x:x + lado] = 1
    return m


def test_iou_de_mascaras_conhecidas():
    a = _quadrado(10, 0, 0, 4)
    b = _quadrado(10, 2, 0, 4)
    assert iou(a, a) == 1.0
    assert iou(a, b) == 8 / 24
    assert iou(np.zeros((3, 3)), np.zeros((3, 3))) == 0.0


def test_splat_marca_os_pixels_e_ignora_pontos_fora():
    m = splat(np.array([[1.2, 2.7], [50.0, 50.0], [-1.0, 0.0]]), 8, fecho=1)
    assert m.sum() == 1 and m[2, 1] == 1


def test_translacao_recupera_o_deslocamento():
    ref = _quadrado(32, 10, 12, 6)
    pred = _quadrado(32, 7, 10, 6)
    dx, dy, valor = translacao(pred, ref)
    assert (dx, dy) == (3, 2)
    assert valor == 1.0


def test_melhor_rigido_alinha_mascara_deslocada():
    s = _quadrado(64, 20, 20, 10).astype(bool)
    t = _quadrado(64, 26, 24, 10).astype(bool)
    _, _, _, _, antes, depois = melhor_rigido(s, t, giro_max=5, penal=0.0)
    assert depois > antes and depois > 0.9


def test_descricao_registra_tamanho_e_hash(tmp_path: Path):
    arquivo = tmp_path / "a.txt"
    arquivo.write_bytes(b"abc")
    d = descricao(arquivo)
    assert d["bytes"] == 3
    assert d["sha256"] == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
