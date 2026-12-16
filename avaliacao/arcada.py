"""Medidas globais de uma arcada para as tabelas da monografia: Chamfer em mm, IoU de voxels e F@1%.

Refaz o alinhamento do comparar_gt a partir dos eixos que ele escolheu (lidos do med.txt) com outra amostra de
pontos e o ICP com escala que guarda a transformação. Se o Chamfer refeito se afasta mais de 0,002 do med.txt
(a amostra nova caiu em outra bacia), refaz a busca das 48 orientações.
"""
import itertools
import re
from typing import Dict, Tuple

import numpy as np
from scipy.spatial import cKDTree

from avaliacao.alinhamento import alinhar, icp_transformacao
from avaliacao.medidas import amostrar_faces, carregar, escala_mm, iou_voxels, normalizar
from avaliacao.medidas import medir as medir_pontos

FRACS = (0.02, 0.01)
N_ALINHA, N_IOU = 30000, 300000


def ler_med(texto: str) -> Tuple[Tuple[int, int, int], Tuple[int, int, int], float]:
    """Eixos (permutação e sinais) e chamfer/diag escritos pelo comparar_gt."""
    e = re.search(r"melhor eixos \((\d), (\d), (\d)\) \((-?1), (-?1), (-?1)\) chamfer/diag ([\d.]+)", texto)
    return (tuple(int(e.group(i)) for i in (1, 2, 3)), tuple(int(e.group(i)) for i in (4, 5, 6)), float(e.group(7)))


def _matriz(perm, sinais) -> np.ndarray:
    M = np.zeros((3, 3))
    M[range(3), perm] = sinais
    return M


def medir(Vm: np.ndarray, Fm: np.ndarray, Vg: np.ndarray, Fg: np.ndarray, med_txt: str, coroas_scan: np.ndarray) -> Dict:
    """Malha (Vm, Fm) contra a referência normalizada (Vg, Fg); coroas_scan são os vértices das coroas do scan em mm."""
    perm, sg, ch_med = ler_med(med_txt)
    P, G = amostrar_faces(Vm, Fm, N_ALINHA, 0), amostrar_faces(Vg, Fg, N_ALINHA, 1)
    tg = cKDTree(G)
    diag = float(np.linalg.norm(np.ptp(G, 0)))
    A, b, ch = icp_transformacao(P, G, tg, _matriz(perm, sg))
    busca48 = False
    if abs(ch / diag - ch_med) > 0.002:
        busca48 = True
        for pm in itertools.permutations(range(3)):
            for s3 in itertools.product([1, -1], repeat=3):
                r2 = icp_transformacao(P, G, tg, _matriz(pm, s3))
                if r2[2] < ch:
                    A, b, ch = r2
    r = dict(chamfer_diag_med=ch_med, chamfer_diag_re=ch / diag, busca48=busca48, diag_gt=diag)
    Xd, Gd = amostrar_faces(Vm, Fm, N_IOU, 2) @ A.T + b, amostrar_faces(Vg, Fg, N_IOU, 3)
    for f in FRACS:
        r[f"iou_{round(f * 100)}pct"] = iou_voxels(Xd, Gd, f * diag)
    esc, desvio = escala_mm(coroas_scan, Vg)
    r.update(escala_mm=esc, escala_desvio=desvio, nv_gt=len(Vg), nv_coroas_scan=int(len(coroas_scan)),
             diag_mm=diag * esc, chamfer_mm=ch_med * diag * esc)
    return r


def _amostra_normais(m, n: int, semente: int) -> Tuple[np.ndarray, np.ndarray]:
    """Pontos uniformes na superfície e a normal da face de cada um, reprodutíveis em qualquer versão do trimesh."""
    V, F = np.asarray(m.vertices, float), np.asarray(m.faces)
    rng = np.random.default_rng(semente)
    T = V[F]
    a = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    fi = rng.choice(len(F), n, p=a / a.sum())
    r = np.sqrt(rng.random(n))[:, None]
    s = rng.random(n)[:, None]
    P = (1 - r) * T[fi, 0] + r * (1 - s) * T[fi, 1] + r * s * T[fi, 2]
    return P, np.asarray(m.face_normals, float)[fi]


def f1(malha: str, referencia: str) -> float:
    """F@1% em escala fixa: a malha vai para a convenção da referência normalizada e só gira e translada (ICP de 30 passos).

    5000 pontos por lado, sementes 0 (malha) e 1 (referência). O sorteio usa gerador próprio: na monografia ele
    dependia do trimesh 5, que ignora np.random.seed, e o F@1% variava cerca de 0,01 entre execuções.
    """
    P, Pn = _amostra_normais(carregar(malha), 5000, 0)
    G, Gn = _amostra_normais(carregar(referencia), 5000, 1)
    G = normalizar(G)
    tg = cKDTree(G)
    X, R, _, _ = alinhar(normalizar(P), G, tg, escala=False, it=30)
    return float(medir_pontos(X, Pn @ R.T, G, Gn, tg)["F@0.01"])
