"""Medidas de superfície entre a malha alinhada e a referência.

- Chamfer: média das distâncias de vizinho mais próximo nos dois sentidos, sem quadrado, dividida pela
  diagonal da caixa da referência.
- Precisão (malha perto da referência) e cobertura (referência perto da malha) a uma fração da diagonal;
  F-score é a média harmônica das duas (F@1% = limiar de 1%).
- IoU dos voxels ocupados pelas duas superfícies, com voxel de 2% da diagonal.
"""
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import trimesh
from scipy.spatial import cKDTree

LIMIARES = (0.005, 0.01, 0.02)


def carregar(caminho: str) -> trimesh.Trimesh:
    return trimesh.load(caminho, force="mesh")


def amostrar(malha: trimesh.Trimesh, n: int, semente: int) -> Tuple[np.ndarray, np.ndarray]:
    """Pontos uniformes na superfície (semente fixa: a mesma malha dá sempre os mesmos pontos) e suas normais.

    Depende do trimesh 4.x, que sorteia com o gerador global do numpy. No trimesh 5 o sorteio ignora
    np.random.seed e os números deixam de ser reprodutíveis: os da monografia saíram do trimesh 4.12.2.
    """
    np.random.seed(semente)
    pts, fi = trimesh.sample.sample_surface(malha, n)
    return np.asarray(pts, float), np.asarray(malha.face_normals[fi], float)


def amostrar_faces(V: np.ndarray, F: np.ndarray, n: int, semente: int) -> np.ndarray:
    """Pontos uniformes na superfície com gerador próprio (não mexe no estado global do numpy)."""
    rng = np.random.default_rng(semente)
    T = V[F]
    a = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    fi = rng.choice(len(F), n, p=a / a.sum())
    r = np.sqrt(rng.random(n))[:, None]
    s = rng.random(n)[:, None]
    return (1 - r) * T[fi, 0] + r * (1 - s) * T[fi, 1] + r * s * T[fi, 2]


def normalizar(P: np.ndarray) -> np.ndarray:
    """Convenção das referências normalizadas (centro da caixa, maior dimensão = 1), com caixa robusta a fiapos."""
    lo, hi = np.percentile(P, 0.5, axis=0), np.percentile(P, 99.5, axis=0)
    return (P - (lo + hi) / 2) / (hi - lo).max()


def diagonal(G: np.ndarray) -> float:
    return float(np.linalg.norm(np.ptp(G, 0)))


def distancias(X: np.ndarray, G: np.ndarray, tg: cKDTree) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Distâncias (e índices) malha -> referência e referência -> malha."""
    d_xg, j_xg = tg.query(X)
    d_gx, j_gx = cKDTree(X).query(G)
    return d_xg, j_xg, d_gx, j_gx


def medir(X: np.ndarray, Xn: Optional[np.ndarray], G: np.ndarray, Gn: Optional[np.ndarray], tg: cKDTree,
          limiares: Iterable[float] = LIMIARES) -> Dict[str, float]:
    """Chamfer/diagonal, precisão, cobertura e F-score em cada limiar e, com normais, a consistência das normais."""
    diag = np.linalg.norm(np.ptp(G, 0))
    d_xg, j_xg, d_gx, j_gx = distancias(X, G, tg)
    r = {"chamfer_diag": float((d_xg.mean() + d_gx.mean()) / diag)}
    for t in limiares:
        p, c = float((d_xg < t * diag).mean()), float((d_gx < t * diag).mean())
        r[f"prec@{t:g}"], r[f"cob@{t:g}"] = p, c
        r[f"F@{t:g}"] = 0.0 if p + c == 0 else 2 * p * c / (p + c)
    if Xn is not None and Gn is not None:
        r["normal_consist"] = float((np.abs((Xn * Gn[j_xg]).sum(1)).mean() + np.abs((Gn * Xn[j_gx]).sum(1)).mean()) / 2)
    return r


def iou_voxels(X: np.ndarray, G: np.ndarray, voxel: float) -> float:
    """IoU dos voxels ocupados pelas duas nuvens (sem dilatação). Não é IoU volumétrico: as superfícies são abertas."""
    lo = np.minimum(X.min(0), G.min(0))
    va = set(map(tuple, np.unique(np.floor((X - lo) / voxel).astype(np.int64), axis=0)))
    vb = set(map(tuple, np.unique(np.floor((G - lo) / voxel).astype(np.int64), axis=0)))
    return len(va & vb) / len(va | vb)


def escala_mm(coroas_scan: np.ndarray, vertices_referencia: np.ndarray) -> Tuple[float, float]:
    """mm por unidade da referência normalizada: raio RMS das coroas do scan (mm) / raio RMS da referência.

    Devolve também o desvio relativo entre os 3 eixos principais (0 = a referência é semelhança exata do scan).
    """
    sc = np.linalg.svd(coroas_scan - coroas_scan.mean(0), compute_uv=False) / np.sqrt(len(coroas_scan))
    sn = np.linalg.svd(vertices_referencia - vertices_referencia.mean(0), compute_uv=False) / np.sqrt(len(vertices_referencia))
    return float(np.sqrt((sc ** 2).sum() / (sn ** 2).sum())), float(np.ptp(sc / sn) / (sc / sn).mean())
