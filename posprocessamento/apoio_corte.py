"""Funções de geometria e projeção usadas pelos programas do corte guiado pela fotografia.

Reunidas, sem alteração, dos módulos de experimento em que foram escritas, para que
os três programas do corte não dependam do resto do código experimental.
"""
import hashlib
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

def descricao(caminho: Path) -> dict:
    caminho = caminho.resolve(strict=True)
    if not caminho.is_file():
        raise ValueError(f"Não é arquivo: {caminho}")
    digest = hashlib.sha256()
    with caminho.open("rb") as arquivo:
        for bloco in iter(lambda: arquivo.read(1024 * 1024), b""):
            digest.update(bloco)
    return {"caminho": str(caminho), "bytes": caminho.stat().st_size, "sha256": digest.hexdigest()}


INDICE_COND = {"lower": 4, "upper": 3}


def rotacao(base, x):
    return Rotation.from_euler("xyz", x[:3], degrees=True).as_matrix() @ base[:, :3]


def projetar(v, r, t, foco, centro):
    x = v @ r.T + t
    return foco * x[:, :2] / x[:, 2:3] + centro, x[:, 2]


def splat(uv, dim, fecho=3):
    ij = np.floor(uv).astype(int)
    ok = (ij >= 0).all(1) & (ij < dim).all(1)
    m = np.zeros((dim, dim), np.uint8)
    m[ij[ok, 1], ij[ok, 0]] = 1
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((fecho, fecho), np.uint8))


def translacao(pred, ref):
    n = pred.shape[0]
    a, b = np.zeros((2*n, 2*n)), np.zeros((2*n, 2*n))
    a[:n, :n], b[:n, :n] = ref, pred
    c = np.fft.irfft2(np.fft.rfft2(a) * np.conj(np.fft.rfft2(b)), s=a.shape)
    dy, dx = np.unravel_index(np.argmax(c), c.shape)
    inter = c[dy, dx]
    dy, dx = (dy - 2*n if dy >= n else dy), (dx - 2*n if dx >= n else dx)
    return int(dx), int(dy), float(inter / (ref.sum() + pred.sum() - inter))


def iou(a, b):
    a, b = a.astype(bool), b.astype(bool)
    return float((a & b).sum() / max((a | b).sum(), 1))


def ajustar_camera(amostra, alvo, base, k, inclinacao_max=15.0):
    dim = alvo.shape[0]
    t, f0, c0 = base[:, 3], k[0, 0] * dim / (2 * k[0, 2]), np.array([dim / 2, dim / 2])
    avaliar = lambda x: translacao(splat(projetar(amostra, rotacao(base, x), t, f0 * np.exp(x[3]), c0)[0], dim), alvo)
    grade = [(avaliar(np.array([0, 0, c, np.log(s)]))[2], c, s)
             for c in np.arange(-25, 26, 5.0) for s in np.arange(0.8, 2.01, 0.1)]
    _, c_ini, s_ini = max(grade)
    x0 = np.array([0, 0, c_ini, np.log(s_ini)])
    custo = lambda x: -avaliar(x)[2] + 0.05 * np.clip(np.abs(x[:2]) - inclinacao_max, 0, None).sum()
    o = minimize(custo, x0, method="Nelder-Mead",
                 options=dict(initial_simplex=np.vstack([x0, x0 + np.diag([4, 4, 3, 0.04])]),
                              xatol=0.05, fatol=1e-4, maxfev=400))
    dx, dy, valor = avaliar(o.x)
    return o.x, dx, dy, valor, f0, c0


def mascaras_na_grade(deteccoes, lado, topo, esq, res):
    """Leva as máscaras da miniatura 900x600 ao quadrado preenchido, na resolução de trabalho."""
    m, conf, (w, h) = deteccoes["mascaras"], deteccoes["confiancas"], deteccoes["tamanho_foto"]
    z = res / lado
    saida = np.zeros((len(m), res, res), bool)
    wr, hr = int(round(w * z)), int(round(h * z))
    x0, y0 = int(round(esq * z)), int(round(topo * z))
    for i, mi in enumerate(m):
        r = cv2.resize(mi.astype(np.uint8), (wr, hr), interpolation=cv2.INTER_LINEAR) > 0
        saida[i, y0:y0 + hr, x0:x0 + wr] = r[:res - y0, :res - x0]
    return saida, conf


def melhor_rigido(s, t, giro_max, penal):
    """Giro em torno do centroide de s + translação que maximiza IoU(s transformado, t) - penal*|giro|."""
    ys, xs = np.nonzero(s)
    yt, xt = np.nonzero(t)
    cs, ct = np.array([xs.mean(), ys.mean()]), np.array([xt.mean(), yt.mean()])
    melhor = None
    for ang in np.arange(-giro_max, giro_max + 0.5, 1.0):
        c, sn = np.cos(np.radians(ang)), np.sin(np.radians(ang))
        a = np.array([[c, -sn], [sn, c]])
        m = np.hstack([a, (ct - a @ cs)[:, None]])
        w = cv2.warpAffine(s.astype(np.uint8), m, s.shape[::-1], flags=cv2.INTER_NEAREST) > 0
        valor = iou(w, t) - penal * abs(ang)
        if melhor is None or valor > melhor[0]:
            melhor = (valor, ang, a, w)
    _, ang, a, w = melhor
    # Refino da translação por correlação numa janela.
    y0, y1 = max(min(ys.min(), yt.min()) - 40, 0), min(max(ys.max(), yt.max()) + 40, s.shape[0])
    x0, x1 = max(min(xs.min(), xt.min()) - 40, 0), min(max(xs.max(), xt.max()) + 40, s.shape[1])
    lado = max(y1 - y0, x1 - x0)
    wa, ta = np.zeros((lado, lado), np.uint8), np.zeros((lado, lado), np.uint8)
    wa[:y1 - y0, :x1 - x0], ta[:y1 - y0, :x1 - x0] = w[y0:y1, x0:x1], t[y0:y1, x0:x1]
    dx, dy, _ = translacao(wa, ta)
    d = ct - a @ cs + [dx, dy]
    m = np.hstack([a, d[:, None]])
    final = cv2.warpAffine(s.astype(np.uint8), m, s.shape[::-1], flags=cv2.INTER_NEAREST) > 0
    return float(ang), a, d, cs, iou(s, t), iou(final, t)
