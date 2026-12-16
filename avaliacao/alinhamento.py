"""Alinhamento da malha reconstruída à referência: 48 orientações de eixos (permutação + sinal) e ICP.

A malha do NeuS sai no referencial das câmeras da geração, com escala e eixos arbitrários. Cada uma das
48 orientações iniciais é refinada por ICP ponto a ponto e fica a de menor Chamfer.
"""
import itertools
from typing import List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree


def _eixos() -> List[np.ndarray]:
    eixos = []
    for perm in itertools.permutations(range(3)):
        for sg in itertools.product([1, -1], repeat=3):
            M = np.zeros((3, 3))
            M[range(3), perm] = sg
            eixos.append(M)
    return eixos


EIXOS = _eixos()  # as 48 matrizes, na ordem em que são testadas (a ordem desempata)


def chamfer(X: np.ndarray, G: np.ndarray, tg: cKDTree) -> float:
    """Média da distância de X à referência + média da distância da referência a X, sem quadrado."""
    return tg.query(X)[0].mean() + cKDTree(X).query(G)[0].mean()


def icp(X: np.ndarray, G: np.ndarray, tg: cKDTree, escala: bool, it: int) -> Tuple[np.ndarray, np.ndarray]:
    """ICP ponto a ponto (com ou sem escala). Devolve X alinhado e a rotação acumulada (para girar normais)."""
    Rt = np.eye(3)
    for _ in range(it):
        _, j = tg.query(X)
        Y = G[j]
        mx, my = X.mean(0), Y.mean(0)
        U, S, Vt = np.linalg.svd((X - mx).T @ (Y - my))
        R = (U @ Vt).T
        if np.linalg.det(R) < 0:
            Vt[-1] *= -1
            R = (U @ Vt).T
        s = S.sum() / ((X - mx) ** 2).sum() if escala else 1.0
        X = s * (X - mx) @ R.T + my
        Rt = R @ Rt
    return X, Rt


def inicio(P: np.ndarray, G: np.ndarray, M: np.ndarray, escala: bool) -> np.ndarray:
    """Aplica os eixos M e leva o centro de P ao da referência; com escala, iguala também o raio RMS."""
    X = P @ M.T
    if escala:
        return (X - X.mean(0)) * (np.sqrt(((G - G.mean(0)) ** 2).sum(1).mean()) /
                                  np.sqrt(((X - X.mean(0)) ** 2).sum(1).mean())) + G.mean(0)
    return X - X.mean(0) + G.mean(0)


def alinhar(P: np.ndarray, G: np.ndarray, tg: cKDTree, escala: bool, it: int
            ) -> Tuple[np.ndarray, np.ndarray, float, Tuple[np.ndarray, int]]:
    """Busca nas 48 orientações. Devolve (X alinhado, rotação total, Chamfer, (eixos, índice da orientação))."""
    melhor: Optional[tuple] = None
    for k, M in enumerate(EIXOS):
        X, R = icp(inicio(P, G, M, escala), G, tg, escala, it)
        ch = chamfer(X, G, tg)
        if melhor is None or ch < melhor[2]:
            melhor = (X, R @ M, ch, (M, k))
    assert melhor is not None
    return melhor


def icp_transformacao(P: np.ndarray, G: np.ndarray, tg: cKDTree, M: np.ndarray, it: int = 40
                      ) -> Tuple[np.ndarray, np.ndarray, float]:
    """ICP com escala que guarda a transformação (X = P @ A.T + b), para aplicá-la a outra amostra da malha.

    Começa dos eixos M já escolhidos. Devolve (A, b, Chamfer).
    """
    X = P @ M.T
    c, gm = X.mean(0), G.mean(0)
    s0 = np.sqrt(((G - gm) ** 2).sum(1).mean()) / np.sqrt(((X - c) ** 2).sum(1).mean())
    A, b = s0 * M, gm - s0 * c
    for _ in range(it):
        X = P @ A.T + b
        Y = G[tg.query(X)[1]]
        mx, my = X.mean(0), Y.mean(0)
        U, S, Vt = np.linalg.svd((X - mx).T @ (Y - my))
        R = (U @ Vt).T
        if np.linalg.det(R) < 0:
            Vt[-1] *= -1
            R = (U @ Vt).T
        s = S.sum() / ((X - mx) ** 2).sum()
        A, b = s * R @ A, s * (b - mx) @ R.T + my
    X = P @ A.T + b
    return A, b, float(tg.query(X)[0].mean() + cKDTree(X).query(G)[0].mean())
