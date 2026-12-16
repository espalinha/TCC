"""Métrica por dente: compara a malha reconstruída com o escaneamento rotulado (FDI) sem segmentar a malha.

Vista oclusal: cada superfície vira um mapa de altura de 0,25 mm com o que se vê de cima. Para cada coroa da
referência mede o lugar (IoU de colunas sem mover nada), procura a pose (correlação normalizada no mapa e
registro 3D rígido por coroa) e mede a forma depois de desfazer essa pose. A configuração é a congelada antes
da avaliação (Cap. 5): giro só no eixo z + translação, partidas de -60 a 60 graus, margem de 0,02 mm.

Organização: por_dente_v1 (mapa e pose 2D) -> por_dente_v2 (janela do lugar sem os vizinhos e segundo pico)
-> por_dente_v3 (registro 3D por coroa). Cada etapa acrescenta campos à anterior.
"""
from typing import Dict, List, Tuple

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from avaliacao.alinhamento import EIXOS

# --- mapa de altura e pose 2D ---
RAIO = .6        # alcance da busca, em larguras: menos que a distância ao vizinho
PX = .25         # mm por pixel do mapa
MARGEM = 40.     # mm em volta da referência no mapa
ANEL = 1.        # mm em volta da coroa
PENAL = .15      # penalidade por largura de deslocamento na busca da pose
COM_ANEL = True
SUAVE = .08
VOLTAS = 3
SEMENTE = 0
REGS = 5         # registros globais com amostras diferentes; fica o de menor custo
GIROS = (-12, -6, 6, 12)
ROT24 = [M for M in EIXOS if np.linalg.det(M) > 0]
NOME = {1: "incisivo central", 2: "incisivo lateral", 3: "canino", 4: "1º pré-molar", 5: "2º pré-molar", 6: "1º molar",
        7: "2º molar", 8: "3º molar"}

# --- janela do lugar e segundo pico ---
JANELA = True
POSE = True
MARGEM_V2 = .05  # escore: abaixo disso a pose 2D é ambígua
SEP = .25        # raio, em larguras do dente, fora do qual se procura o segundo pico
ANG = True
ANG_VARRE = 30
ANG_DELTA = .03
ANG_MAX = 5.
PERFIL = False
ANGULOS = range(-45, 46, 5)

# --- registro 3D por coroa ---
N_DENTE = 2000       # pontos sorteados na coroa da referência
N_PREV = 200000      # pontos sorteados na malha prevista inteira
CORTE = 1.0          # mm: par mais longe que isso não entra (no fim do ICP)
CORTE0 = 3.0         # mm: corte no começo do ICP
FICA = .8            # fração dos melhores pares que entra em cada passo
ITER = 30
ROT_RAZAO = 1.5      # razão de largura com o dente do outro lado acima disso: rótulo suspeito
GIROS_PARTIDA = (0., -60., -45., -30., -20., -10., 10., 20., 30., 45., 60.)  # graus somados ao giro da pose 2D
LIVRES = [2, 3, 4, 5]  # 4 graus de liberdade: giro no eixo z + translação
DIF_ANG, DIF_MM = 3., .5
MARGEM3 = .02        # mm de custo: abaixo disso a pose é ambígua
SD_FATOR = 1.0
SD_MAX = 2.0


def referencial(V, lab):
    """Plano oclusal pelos centros das coroas, z apontando para fora da gengiva. Rotação própria: não muda a quiralidade."""
    ids = [i for i in np.unique(lab) if i > 0 and (lab == i).sum() >= 150]
    C = np.array([V[lab == i].mean(0) for i in ids])
    c = C.mean(0)
    B = np.linalg.svd(C - c)[2]
    if (V[lab > 0].mean(0) - V[lab == 0].mean(0)) @ B[2] < 0:
        B[2] *= -1
    if np.linalg.det(B) < 0:
        B[1] *= -1
    return c, B


def amostra_pontos(V, F, n, rng):
    """Pontos e normais sorteados na superfície."""
    T = V[F]
    N = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    a = np.linalg.norm(N, axis=1)
    fi = rng.choice(len(F), n, p=a / a.sum())
    r = np.sqrt(rng.random(n))[:, None]
    s = rng.random(n)[:, None]
    return (1 - r) * T[fi, 0] + r * (1 - s) * T[fi, 1] + r * s * T[fi, 2], N[fi] / (a[fi, None] + 1e-12)


def registra(Vp, Fp, G, Gn, Gc, Gcn, rng, it=25):
    """Semelhança sem reflexão: escolhe entre 24 orientações e refina ponto a plano (ponto a ponto converge devagar demais na escala). Direções malha -> scan e coroas -> malha, com corte dos 25% piores; não usa o rótulo de cada dente."""
    Pf = amostra_pontos(Vp, Fp, 40000, rng)[0]
    P = Pf[:4000]
    cp = np.median(Pf, 0)
    lo, hi = np.percentile(Pf, [.5, 99.5], axis=0)
    glo, ghi = np.percentile(Gc, [.5, 99.5], axis=0)
    s0 = np.ptp([glo, ghi], axis=0).max() / np.ptp([lo, hi], axis=0).max()
    tg = cKDTree(G)
    Gc0 = Gc[:4000]

    def rigido(M, f):
        R, t, e = M.copy(), Gc.mean(0), s0 * f
        for _ in range(8):
            X = e * (P - cp) @ R.T + t
            d, i = tg.query(X)
            m = d <= np.percentile(d, 75)
            A, B = P[m] - cp, G[i[m]]
            U, _, Vt = np.linalg.svd((A - A.mean(0)).T @ (B - B.mean(0)))
            R = (U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt).T
            t = B.mean(0) - e * A.mean(0) @ R.T
        X = e * (P - cp) @ R.T + t
        return np.minimum(tg.query(X)[0], 3).mean() + np.minimum(cKDTree(X).query(Gc0)[0], 3).mean(), R, t, e

    inicios = sorted((rigido(M, f) for M in ROT24 for f in (1, 1.12, 1.25)), key=lambda x: x[0])[:4]
    melhor = min((fino(Pf, cp, *i[1:], G, Gn, Gc, Gcn, tg, it) for i in inicios), key=lambda x: x[0])
    # a arcada é um arco: o ICP para deslizado ao longo dele; recomeça girada no plano e fica só com o que baixar o custo
    for _ in range(VOLTAS):
        T0, e0 = melhor[1], melhor[2]
        b0 = T0(np.zeros((1, 3)))[0]
        A0 = (T0(np.eye(3)) - b0).T
        c0 = Gc.mean(0)
        novos = []
        for g in GIROS:
            c, s = np.cos(np.radians(g)), np.sin(np.radians(g))
            Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            R1 = Rz @ A0 / e0
            t1 = (cp @ A0.T + b0 - c0) @ Rz.T + c0
            novos.append(fino(Pf, cp, R1, t1, e0, G, Gn, Gc, Gcn, tg, it))
        n = min(novos, key=lambda x: x[0])
        if n[0] >= melhor[0] - 1e-4:
            break
        melhor = n
    return melhor[1:]


def fino(Pf, cp, R, t, s0, G, Gn, Gc, Gcn, tg, it):
    """Refino ponto a plano; devolve o custo final para comparar os pontos de partida."""
    A0 = s0 * (Pf - cp) @ R.T + t       # a partir daqui, passos pequenos sobre os pontos já movidos
    T = lambda Q: s0 * (Q - cp) @ R.T + t
    S, Rc, tc = 1.0, np.eye(3), np.zeros(3)
    for _ in range(it):
        X = S * A0 @ Rc.T + tc
        d1, i1 = tg.query(X)
        d2, i2 = cKDTree(X).query(Gc)
        m1, m2 = d1 <= np.percentile(d1, 75), d2 <= np.percentile(d2, 75)
        p = np.vstack([X[m1], X[i2[m2]]])
        q = np.vstack([G[i1[m1]], Gc[m2]])
        n = np.vstack([Gn[i1[m1]], Gcn[m2]])
        # n . (p + w x p + e p + u - q) = 0, com rotação w, escala e, translação u pequenas
        o = p.mean(0)
        pc = p - o
        J = np.column_stack([np.cross(pc, n), (pc * n).sum(1), n])
        x = np.linalg.lstsq(J, ((q - p) * n).sum(1), rcond=None)[0]
        w, e, u = x[:3], x[3], x[4:]
        W = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
        U_, _, Vt_ = np.linalg.svd(np.eye(3) + W)
        dR = U_ @ Vt_
        k = 1 + e
        # x -> k dR (x - o) + o + u, acumulado em S, Rc, tc
        S, Rc, tc = S * k, dR @ Rc, k * (tc - o) @ dR.T + o + u
    X = S * A0 @ Rc.T + tc
    custo = np.minimum(tg.query(X)[0], 3).mean() + np.minimum(cKDTree(X).query(Gc)[0], 3).mean()
    return custo, (lambda Q: S * T(Q) @ Rc.T + tc), S * s0


def mapa(V, F, x0, y0, shape, rng, lab=None):
    """Altura e rótulo do ponto mais alto em cada pixel."""
    T = V[F]
    a = .5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    n = np.minimum(np.ceil(a / PX ** 2 * 5).astype(int) + 1, 400)
    fi = np.repeat(np.arange(len(F)), n)
    r = np.sqrt(rng.random(len(fi)))[:, None]
    s = rng.random(len(fi))[:, None]
    p = (1 - r) * T[fi, 0] + r * (1 - s) * T[fi, 1] + r * s * T[fi, 2]
    i = np.floor((p[:, 1] - y0) / PX).astype(int)
    j = np.floor((p[:, 0] - x0) / PX).astype(int)
    k = (i >= 0) & (i < shape[0]) & (j >= 0) & (j < shape[1])
    i, j, z, fi = i[k], j[k], p[k, 2], fi[k]
    o = np.argsort(z)
    H = np.full(shape, np.nan, np.float32)
    H[i[o], j[o]] = z[o]
    # buraco de um pixel é só amostragem; buraco maior continua vazio
    vazio = np.isnan(H)
    viz = ndimage.maximum_filter(np.nan_to_num(H, nan=-1e6), 3)
    H[vazio & (viz > -1e5) & (ndimage.uniform_filter(vazio.astype(float), 3) < .35)] = viz[vazio & (viz > -1e5) & (ndimage.uniform_filter(vazio.astype(float), 3) < .35)]
    if lab is None:
        return H
    L = np.zeros(shape, np.int32)
    L[i[o], j[o]] = lab[F[fi[o], 0]]
    return H, L


def giro(a, cx, cy):
    c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
    return np.array([[c, -s, cx - c * cx + s * cy], [s, c, cy - s * cx - c * cy]])


def iou_col(a, b, m):
    return float(np.minimum(a, b)[m].sum() / max(np.maximum(a, b)[m].sum(), 1e-6))


def iou_mask(a, b, m):
    u = ((a | b) & m).sum()
    return float((a & b & m).sum() / u) if u else 1.0


def concord(a, b):
    """Concordância de Lin: 1 só com mesmo padrão e mesma amplitude."""
    ma, mb = a.mean(), b.mean()
    return float(2 * ((a - ma) * (b - mb)).mean() / max(a.var() + b.var() + (ma - mb) ** 2, 1e-9))


def sulco(h, r):
    """Fundo de vale: quanto o fechamento morfológico sobe acima do mapa."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.morphologyEx(h.astype(np.float32), cv2.MORPH_CLOSE, k) - h


def zona_contato(S, outras, mm=1.5):
    """Faixa entre o dente e os vizinhos: é onde dentes fundidos aparecem, e fica fora das máscaras do dente."""
    r = int(mm / PX)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(S.astype(np.uint8), k).astype(bool) & cv2.dilate(outras.astype(np.uint8), k).astype(bool)


def busca_pose(busca, tA, tM, pc, Rs, w):
    """Devolve a função que testa um ângulo; perto=(dx, dy) limita a procura à vizinhança desse ponto."""
    def tenta(ang, perto=None):
        M = giro(ang, *pc)
        ta = cv2.warpAffine(tA, M, tA.shape[::-1], flags=cv2.INTER_LINEAR)
        tw = cv2.warpAffine(tM, M, tA.shape[::-1], flags=cv2.INTER_NEAREST)
        if tw.sum() < 20:
            return -9, 0, 0, 0
        c = np.nan_to_num(cv2.matchTemplate(busca, ta, cv2.TM_CCOEFF_NORMED, mask=tw.astype(np.float32)), nan=-1, posinf=-1, neginf=-1)
        c[(c > 1.001) | (c < -1.001)] = -1
        yy, xx = np.mgrid[:c.shape[0], :c.shape[1]]
        s = c - PENAL * np.hypot(yy - Rs, xx - Rs) / w
        y0, x0 = 0, 0
        sub = s
        if perto is not None:
            y0, x0 = max(perto[1] + Rs - 3, 0), max(perto[0] + Rs - 3, 0)
            sub = s[y0:perto[1] + Rs + 4, x0:perto[0] + Rs + 4]
        q = np.unravel_index(np.argmax(sub), sub.shape)
        return float(sub[q]), float(c[y0 + q[0], x0 + q[1]]), int(x0 + q[1] - Rs), int(y0 + q[0] - Rs)
    return tenta


def por_dente_v1(Hg, Lg, Hp, ids):
    R = []
    mpx = int(ANEL / PX)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * mpx + 1, 2 * mpx + 1))
    coroas = Lg > 0
    for i in ids:
        S = Lg == i
        rot, n = ndimage.label(S)
        if n > 1:
            S = rot == 1 + np.argmax(ndimage.sum(S, rot, range(1, n + 1)))
        if S.sum() * PX ** 2 < 4:
            continue
        D = cv2.dilate(S.astype(np.uint8), k).astype(bool)
        W = D & ~(coroas & ~S)
        anel = D & ~coroas & ~np.isnan(Hg)
        z0 = float(np.median(Hg[anel])) if anel.sum() > 20 else float(np.percentile(Hg[S], 5))
        h = float(np.percentile(Hg[S], 98) - z0)
        if h < 1:
            z0, h = float(np.percentile(Hg[S], 5)), float(np.ptp(Hg[S]))
        cap = 1.5 * h
        a = np.clip(np.nan_to_num(Hg, nan=z0) - z0, 0, cap)
        b = np.clip(np.nan_to_num(Hp, nan=z0) - z0, 0, cap)
        lugar = {"iou": iou_col(a, b, W)}
        for t in (.25, .5, .75):
            lugar[f"f{int(t * 100)}"] = iou_mask(a > t * h, b > t * h, W)
        presente = float((b[S & (a > .5 * h)] > .5 * h).mean())
        Z = zona_contato(S, coroas & ~S)
        ameia = iou_col(a, b, Z) if Z.sum() >= 8 else float("nan")

        ys, xs = np.nonzero(S)
        cy, cx = ys.mean(), xs.mean()
        w = max(np.ptp(xs), np.ptp(ys)) + 1
        hw = int(w * .75) + mpx + 2
        Rs = int(RAIO * w)
        icy, icx = int(round(cy)), int(round(cx))
        y0, y1, x0, x1 = icy - hw, icy + hw + 1, icx - hw, icx + hw + 1
        tA, tW, tS = a[y0:y1, x0:x1].astype(np.float32), W[y0:y1, x0:x1].astype(np.uint8), S[y0:y1, x0:x1].astype(np.uint8)
        busca = b[y0 - Rs:y1 + Rs, x0 - Rs:x1 + Rs].astype(np.float32)
        pc = (cx - x0, cy - y0)
        tenta = busca_pose(busca, tA, tS, pc, Rs, w)
        if SUAVE or COM_ANEL:   # o lugar sai do volume do dente e do que há em volta; o ângulo, do detalhe da coroa
            sa = cv2.GaussianBlur(tA, (0, 0), SUAVE * w) if SUAVE else tA
            sb = cv2.GaussianBlur(busca, (0, 0), SUAVE * w) if SUAVE else busca
            lugar_de = busca_pose(sb, sa, tW if COM_ANEL else tS, pc, Rs, w)
        else:
            lugar_de = tenta

        g0 = max(((*lugar_de(g), g) for g in range(-45, 46, 5)), key=lambda x: x[0])
        perto = (g0[2], g0[3])
        melhor = max(((*tenta(g, perto), g) for g in range(-45, 46, 5)), key=lambda x: x[0])
        melhor = max([melhor] + [(*tenta(melhor[4] + g, perto), melhor[4] + g) for g in range(-4, 5) if g], key=lambda x: x[0])
        _, ncc, dx, dy, ang = melhor

        forma_shape = Hg.shape[1], Hg.shape[0]
        # o bloco é colocado na grade inteira: só ele importa, o resto fica fora da máscara
        pa = np.zeros(Hg.shape, np.float32)
        pa[y0:y1, x0:x1] = np.nan_to_num(Hg, nan=z0)[y0:y1, x0:x1] - z0
        Mt = giro(ang, cx, cy)
        Mt[:, 2] += (dx, dy)
        ga = cv2.warpAffine(pa, Mt, forma_shape, flags=cv2.INTER_LINEAR)
        gs = cv2.warpAffine(S.astype(np.uint8), Mt, forma_shape, flags=cv2.INTER_NEAREST).astype(bool)
        gw = cv2.warpAffine(W.astype(np.uint8), Mt, forma_shape, flags=cv2.INTER_NEAREST).astype(bool)
        Hbr = np.nan_to_num(Hp, nan=z0) - z0
        dz = float(np.median((Hbr - ga)[gs]))
        ca = np.clip(ga, 0, cap)
        cb = np.clip(Hbr - dz, 0, cap)
        forma = {"iou": iou_col(ca, cb, gw)}
        for t in (.25, .5, .75):
            forma[f"f{int(t * 100)}"] = iou_mask(ca > t * h, cb > t * h, gw)

        # relevo: tira o formato geral (sigma de 1/6 da largura) e compara o que sobra dentro da coroa
        er = cv2.erode(gs.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))).astype(bool)
        sg = max(w / 6, 1.5)
        pb = lambda q: q - cv2.GaussianBlur(q.astype(np.float32), (0, 0), sg)
        da, db = pb(ga), pb(Hbr)
        rel = {"detalhe": concord(da[er], db[er]) if er.sum() > 20 else float("nan"),
               "amp": float(db[er].std() / max(da[er].std(), 1e-6)) if er.sum() > 20 else float("nan")}
        rf = int(np.ceil(sg))   # longe da borda, onde o filtro já não vê o degrau coroa/gengiva
        fundo = cv2.erode(gs.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rf + 1, 2 * rf + 1))).astype(bool)
        rel["detalhe_fundo"] = concord(da[fundo], db[fundo]) if fundo.sum() > 20 else float("nan")
        r = max(int(w * .18), 2)
        sa, sb = sulco(ga, r), sulco(Hbr, r)
        tau = .25
        rel["sulco"] = iou_mask(sa > tau, sb > tau, er) if (((sa > tau) | (sb > tau)) & er).any() else float("nan")   # sem vale nos dois lados não há o que comparar
        rel["sulco_gt"] = float((sa[er] > tau).mean()) if er.sum() else 0.0
        R.append(dict(fdi=int(i), largura=float(w * PX), altura=h, n_px=int(S.sum()), lugar=lugar, presente=presente, ameia=ameia, satura=bool(np.hypot(dx, dy) >= .9 * Rs),
                      dx=dx * PX, dy=dy * PX, dt=float(np.hypot(dx, dy) * PX), ang=float(ang), dz=dz, ncc=ncc, forma=forma, rel=rel))
    return R


def sobra(Hg, Lg, Hp, ids, z_ref):
    mpx = int(ANEL / PX)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * mpx + 1, 2 * mpx + 1))
    D = cv2.dilate((Lg > 0).astype(np.uint8), k).astype(bool)
    x = (~D) & (np.nan_to_num(Hp, nan=-1e6) > np.maximum(np.nan_to_num(Hg, nan=z_ref), z_ref) + 1.5)
    rot, n = ndimage.label(x)
    area = ndimage.sum(x, rot, range(1, n + 1)) * PX ** 2 if n else np.zeros(0)
    return float(area[area >= 4].sum()), int((area >= 10).sum())


def imposto(V, Vp, lab, tr, c, B, ids):
    """Pose que o controle aplicou em cada coroa, já no referencial medido (depois do registro global)."""
    Q = (tr(Vp) - c) @ B.T
    G = (V - c) @ B.T
    out = {}
    for i in ids:
        a, b = G[lab == i][:, :2], Q[lab == i][:, :2]
        ma, mb = a.mean(0), b.mean(0)
        U, _, Vt = np.linalg.svd((a - ma).T @ (b - mb))
        Rm = (U @ np.diag([1, np.sign(np.linalg.det(U @ Vt))]) @ Vt).T
        out[int(i)] = (*(mb - ma).tolist(), float(np.degrees(np.arctan2(Rm[1, 0], Rm[0, 0]))))
    return out


def segundo_pico(busca, tA, tM, pc, Rs, w, melhor_xy):
    """Melhor encaixe (escore penalizado, como em busca_pose) fora de SEP·w px do encaixe escolhido, em qualquer
    ângulo da grade. O diagnóstico de 11/11 mostrou que a alternativa certa costuma estar em outro ângulo e lugar."""
    best, xy, ang2 = -9., (0, 0), 0
    for ang in ANGULOS:
        M = giro(ang, *pc)
        ta = cv2.warpAffine(tA, M, tA.shape[::-1], flags=cv2.INTER_LINEAR)
        tw = cv2.warpAffine(tM, M, tA.shape[::-1], flags=cv2.INTER_NEAREST)
        if tw.sum() < 20:
            continue
        c = np.nan_to_num(cv2.matchTemplate(busca, ta, cv2.TM_CCOEFF_NORMED, mask=tw.astype(np.float32)), nan=-1, posinf=-1, neginf=-1)
        c[(c > 1.001) | (c < -1.001)] = -1
        yy, xx = np.mgrid[:c.shape[0], :c.shape[1]]
        s = c - PENAL * np.hypot(yy - Rs, xx - Rs) / w
        s[np.hypot(yy - (melhor_xy[1] + Rs), xx - (melhor_xy[0] + Rs)) <= SEP * w] = -9
        q = np.unravel_index(np.argmax(s), s.shape)
        if s[q] > best:
            best, xy, ang2 = float(s[q]), (int(q[1] - Rs), int(q[0] - Rs)), ang
    return (best if best > -9 else float("nan")), xy, ang2


def por_dente_v2(Hg, Lg, Hp, ids):
    """por_dente com as correções ligadas. Os campos da v1 continuam; os novos vão em 'v2'."""
    R = por_dente_v1(Hg, Lg, Hp, ids)
    if not (JANELA or POSE):
        return R
    mpx = int(ANEL / PX)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * mpx + 1, 2 * mpx + 1))
    coroas = Lg > 0
    for r in R:
        i = r["fdi"]
        S = Lg == i
        rot, n = ndimage.label(S)
        if n > 1:
            S = rot == 1 + np.argmax(ndimage.sum(S, rot, range(1, n + 1)))
        D = cv2.dilate(S.astype(np.uint8), k).astype(bool)
        anel = D & ~coroas & ~np.isnan(Hg)
        z0 = float(np.median(Hg[anel])) if anel.sum() > 20 else float(np.percentile(Hg[S], 5))
        h = float(np.percentile(Hg[S], 98) - z0)
        if h < 1:
            z0, h = float(np.percentile(Hg[S], 5)), float(np.ptp(Hg[S]))
        cap = 1.5 * h
        a = np.clip(np.nan_to_num(Hg, nan=z0) - z0, 0, cap)
        b = np.clip(np.nan_to_num(Hp, nan=z0) - z0, 0, cap)
        v2 = {"lugar_v1": dict(r["lugar"])}
        if JANELA:
            perto = cv2.dilate((coroas & ~S).astype(np.uint8), k).astype(bool)
            W = (D & ~(coroas & ~S) & ~perto) | S
            lugar = {"iou": iou_col(a, b, W)}
            for t in (.25, .5, .75):
                lugar[f"f{int(t * 100)}"] = iou_mask(a > t * h, b > t * h, W)
            r["lugar"] = lugar
            v2["px_janela"] = int(W.sum())
        if POSE:
            ys, xs = np.nonzero(S)
            cy, cx = ys.mean(), xs.mean()
            w = max(np.ptp(xs), np.ptp(ys)) + 1
            hw = int(w * .75) + mpx + 2
            Rs = int(RAIO * w)
            icy, icx = int(round(cy)), int(round(cx))
            y0, y1, x0, x1 = icy - hw, icy + hw + 1, icx - hw, icx + hw + 1
            tA, tS = a[y0:y1, x0:x1].astype(np.float32), S[y0:y1, x0:x1].astype(np.uint8)
            busca = b[y0 - Rs:y1 + Rs, x0 - Rs:x1 + Rs].astype(np.float32)
            bx, by = int(round(r["dx"] / PX)), int(round(r["dy"] / PX))
            s1 = r["ncc"] - PENAL * np.hypot(bx, by) / w
            s2, xy2, ang2 = segundo_pico(busca, tA, tS, (cx - x0, cy - y0), Rs, w, (bx, by))
            v2.update(escore=float(s1), escore2=s2, segundo_mm=(xy2[0] * PX, xy2[1] * PX), segundo_ang=ang2,
                      margem=float(s1 - s2) if s2 == s2 else float("nan"))
            v2["ambigua"] = bool(v2["margem"] < MARGEM_V2) if s2 == s2 else False
            if ANG:
                # perfil de escore no ângulo, com a posição livre em ±3 px do encaixe escolhido: mede quão definido é o ângulo
                tenta = busca_pose(busca, tA, tS, (cx - x0, cy - y0), Rs, w)
                a0 = int(round(r["ang"]))
                perfil = [tenta(a0 + k, (bx, by))[0] for k in range(-ANG_VARRE, ANG_VARRE + 1)]
                topo = max(perfil)
                dentro = [k for k, s in zip(range(-ANG_VARRE, ANG_VARRE + 1), perfil) if s >= topo - ANG_DELTA]
                v2["ang_meia_largura"] = float(max(abs(k) for k in dentro))
                v2["ang_ambigua"] = bool(v2["ang_meia_largura"] > ANG_MAX)
                if PERFIL:
                    v2["perfil_ang"] = [round(float(s), 4) for s in perfil]
        r["v2"] = v2
    return R


def rz(a):
    c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


def exp_so3(w):
    t = np.linalg.norm(w)
    if t < 1e-12:
        return np.eye(3)
    k = w / t
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def icp(P, R, t, arv, Qp, Qn, c):
    """ICP ponto-a-plano rígido com corte; rotação em torno de c. Devolve R, t, custo, sd do giro (graus), pares."""
    Pc = P - c
    for k in range(ITER):
        X = Pc @ R.T + c + t
        d, j = arv.query(X)
        # corte que cai de CORTE0 a CORTE na primeira metade: a coroa pode estar até 2 mm fora (pose3) e o corte fixo de
        # 1 mm jogava fora os pares certos logo no começo (o 31 ia para o vizinho)
        ok = d < max(CORTE, CORTE0 - (CORTE0 - CORTE) * k / max(ITER // 2, 1))
        if ok.sum() < 50:
            return R, t, np.inf, np.nan, int(ok.sum())
        lim = np.quantile(d[ok], FICA)
        ok &= d <= lim
        x, q, n = X[ok], Qp[j[ok]], Qn[j[ok]]
        r = ((x - q) * n).sum(1)
        J = np.hstack([np.cross(x - c - t, n), n])
        Jl = J[:, LIVRES]
        dx = np.zeros(6)
        dx[LIVRES] = -np.linalg.solve(Jl.T @ Jl + 1e-9 * np.eye(len(LIVRES)), Jl.T @ r)
        dR = exp_so3(dx[:3])
        # rotação em torno de c + t (centro atual da coroa), depois translação
        t = t + dx[3:]
        R = dR @ R
        if np.abs(dx).max() < 1e-6:
            break
    X = Pc @ R.T + c + t
    d, j = arv.query(X)
    ok = d < CORTE
    if ok.sum() < 50:
        return R, t, np.inf, np.nan, int(ok.sum())
    ok &= d <= np.quantile(d[ok], FICA)
    x, q, n = X[ok], Qp[j[ok]], Qn[j[ok]]
    r = ((x - q) * n).sum(1)
    J = np.hstack([np.cross(x - c - t, n), n])
    J = J[:, LIVRES]
    s2 = float((r ** 2).sum() / max(len(r) - len(LIVRES), 1))
    try:
        cov = s2 * np.linalg.inv(J.T @ J)
        sd = float(np.degrees(np.sqrt(max(cov[LIVRES.index(2), LIVRES.index(2)], 0))))
    except np.linalg.LinAlgError:
        sd = np.nan
    return R, t, float(np.sqrt(np.mean(r ** 2))), sd, int(ok.sum())


def pose_2d(a, b):
    """Como imposto: ajuste rígido 2D de a para b (vértices no plano); devolve dx, dy, ângulo em graus."""
    ma, mb = a.mean(0), b.mean(0)
    U, _, Vt = np.linalg.svd((a - ma).T @ (b - mb))
    Rm = (U @ np.diag([1, np.sign(np.linalg.det(U @ Vt))]) @ Vt).T
    return (*(mb - ma).tolist(), float(np.degrees(np.arctan2(Rm[1, 0], Rm[0, 0]))))


def por_dente_v3(Hg, Lg, Hp, ids, cena):
    R = por_dente_v2(Hg, Lg, Hp, ids)
    if "Q" not in cena:
        return R
    G, F, lab, Q, Fp = cena["G"], cena["F"], cena["lab"], cena["Q"], cena["Fp"]
    rng = np.random.default_rng(7 + SEMENTE)
    Qp, Qn = amostra_pontos(Q, Fp, N_PREV, rng)
    arv = cKDTree(Qp)
    for r in R:
        i = r["fdi"]
        Fi = F[(lab[F] == i).all(1)]
        if len(Fi) < 20:
            continue
        P, _ = amostra_pontos(G, Fi, N_DENTE, rng)
        Vi = G[lab == i]
        c = Vi.mean(0)
        t0 = np.array([r["dx"], r["dy"], r["dz"]])
        # a v2 gira o mapa em torno do centro dos pixels da coroa; aqui o giro é em torno do centro 3D: corrige a translação
        S = Lg == i
        rot, nc = ndimage.label(S)
        if nc > 1:
            S = rot == 1 + np.argmax(ndimage.sum(S, rot, range(1, nc + 1)))
        ys, xs = np.nonzero(S)
        cm = np.array([cena["x0"] + (xs.mean() + .5) * PX, cena["y0"] + (ys.mean() + .5) * PX, c[2]])
        # partidas: a pose da v2 com giros extras, o dente parado no lugar e o segundo pico da v2. Os erros grandes da
        # primeira versão (3 partidas) vinham todos de uma partida da v2 já errada (20° a 44°, ou o vizinho).
        v2 = r.get("v2", {})
        partidas = [(r["ang"] + g, t0) for g in GIROS_PARTIDA] + [(0., np.array([0., 0., r["dz"]]))]
        if v2.get("segundo_mm") is not None and v2.get("escore2") == v2.get("escore2"):
            partidas.append((float(v2["segundo_ang"]), np.array([*v2["segundo_mm"], r["dz"]])))
        sols = []
        for a0, tp in partidas:
            R0 = rz(a0)
            res = icp(P, R0, tp + (cm - c) - (cm - c) @ R0.T, arv, Qp, Qn, c)
            if not np.isfinite(res[2]):
                continue
            Rf, tf = res[0], res[1]
            dd = arv.query((P - c) @ Rf.T + c + tf)[0]
            Vt = (Vi - c) @ Rf.T + c + tf
            sols.append(dict(R=Rf, t=tf, rms=res[2], sd=res[3], pares=res[4], a0=a0, custo=float(np.minimum(dd, CORTE).mean()),
                             pose=pose_2d(Vi[:, :2], Vt[:, :2])))
        if not sols:
            r["v3"] = dict(ok=False)
            continue
        sols.sort(key=lambda s: s["custo"])
        b = sols[0]
        dx, dy, ang = b["pose"]
        # margem: melhor custo entre as soluções DIFERENTES (giro > DIF_ANG ou posição > DIF_MM) menos o custo escolhido
        outras = [s["custo"] for s in sols[1:] if abs(s["pose"][2] - ang) > DIF_ANG or np.hypot(s["pose"][0] - dx, s["pose"][1] - dy) > DIF_MM]
        margem = float(outras[0] - b["custo"]) if outras else float("nan")
        sd_c = b["sd"] * SD_FATOR
        amb = bool(margem < MARGEM3) if outras else False
        r["v3"] = dict(ok=True, ang=ang, dx=dx, dy=dy, dt=float(np.hypot(dx, dy)), dz=float(b["t"][2]), rms=b["rms"], pares=b["pares"],
                       custo=b["custo"], margem=margem, ambigua=amb, sd_ang=sd_c,
                       ang_ambigua=bool(amb or not (sd_c <= SD_MAX)), partida=float(b["a0"]), n_sol=len(sols),
                       inclina=float(np.degrees(np.arccos(np.clip(b["R"][2, 2], -1, 1)))))
    # rótulo suspeito: largura muito diferente da do dente do outro lado (11 <-> 21, 31 <-> 41...). Nas 60 de
    # desenvolvimento, os erros de giro de 17° a 27° na cópia rígida eram 31 com 5,8-6,0 mm e 41 com 11,3-11,4 mm:
    # o rótulo 41 cobria parte do 31, e a "verdade" do controle movia meia coroa.
    larg = {r["fdi"]: r["largura"] for r in R}
    par = {1: 2, 2: 1, 3: 4, 4: 3}
    for r in R:
        q, t = divmod(r["fdi"], 10)
        o = larg.get(par.get(q, 0) * 10 + t)
        if "v3" in r:
            r["v3"]["rotulo_suspeito"] = bool(o is not None and max(o, r["largura"]) / max(min(o, r["largura"]), 1e-6) > ROT_RAZAO)
    return R



def avaliar(uid: str, V: np.ndarray, F: np.ndarray, lab: np.ndarray, Vp: np.ndarray, Fp: np.ndarray) -> Dict:
    """Mede a malha prevista (Vp, Fp) contra o escaneamento (V, F) com rótulos FDI por vértice.

    O uid só alimenta as sementes dos sorteios, para que a mesma arcada dê sempre o mesmo resultado.
    """
    rng = np.random.default_rng(sum(uid.encode()) + SEMENTE)
    c, B = referencial(V, lab)
    G = (V - c) @ B.T
    ids = [int(x) for x in np.unique(lab) if x > 0 and (lab == x).sum() >= 150]
    Gt, Gtn = amostra_pontos(G, F, 60000, rng)
    Gc, Gcn = amostra_pontos(G, F[(lab[F] > 0).all(1)], 30000, rng)
    # registro global: semelhança sem reflexão, várias vezes com amostras diferentes
    Ps = amostra_pontos(Vp, Fp, 20000, np.random.default_rng(sum(uid.encode()) + SEMENTE + 999))[0]
    tcusto = cKDTree(Gt)
    menor = np.inf
    for k in range(REGS):
        tr0, s0 = registra(Vp, Fp, Gt, Gtn, Gc, Gcn, np.random.default_rng(sum(uid.encode()) + SEMENTE + 1000 * (k + 1)))
        X = tr0(Ps)
        cst = np.minimum(tcusto.query(X)[0], 3).mean() + np.minimum(cKDTree(X).query(Gc)[0], 3).mean()
        if cst < menor:
            menor, s = cst, s0
            br = tr0(np.zeros((1, 3)))[0]
            Ar = (tr0(np.eye(3)) - br).T

    def tr(q: np.ndarray) -> np.ndarray:
        return q @ Ar.T + br

    Q = tr(Vp)
    lo, hi = G.min(0) - MARGEM, G.max(0) + MARGEM
    shape = (int((hi[1] - lo[1]) / PX) + 1, int((hi[0] - lo[0]) / PX) + 1)
    Hg, Lg = mapa(G, F, lo[0], lo[1], shape, np.random.default_rng(1 + SEMENTE), lab)
    Hp = mapa(Q, Fp, lo[0], lo[1], shape, np.random.default_rng(2 + SEMENTE))
    cena = dict(G=G, F=F, lab=lab, x0=lo[0], y0=lo[1], Q=Q, Fp=Fp)
    Qs = amostra_pontos(Q, Fp, 20000, rng)[0]
    custo = float(np.minimum(cKDTree(Gt).query(Qs)[0], 3).mean() + np.minimum(cKDTree(Qs).query(Gc)[0], 3).mean())
    rs = por_dente_v3(Hg, Lg, Hp, ids, cena)
    z_ref = float(np.median([np.percentile(Hg[Lg == r["fdi"]], 98) - r["altura"] for r in rs]))
    sob, nsob = sobra(Hg, Lg, Hp, ids, z_ref)
    if len(Vp) == len(V):
        imp = imposto(G, Vp, lab, tr, np.zeros(3), np.eye(3), ids)
        for r in rs:
            r["imposto"] = imp.get(r["fdi"])
    return dict(uid=uid, escala=float(s), custo=custo, sobra_mm2=sob, sobra_n=nsob, dentes=rs)


CAMPOS_V3 = ("dt", "dx", "dy", "dz", "ang", "custo", "margem", "inclina", "ambigua", "ang_ambigua", "rotulo_suspeito")


def dentes(resultado: Dict) -> List[Dict]:
    """Uma linha por coroa: lugar, forma, presente e a pose do registro 3D."""
    ds = []
    for d in resultado["dentes"]:
        v3 = d.get("v3", {})
        ds.append(dict(fdi=int(d["fdi"]), lugar=float(d["lugar"]["iou"]), forma=float(d["forma"]["iou"]), presente=float(d["presente"]),
                       v3_ok=bool(v3.get("ok", False)),
                       **{f"v3_{k}": (float(v3[k]) if isinstance(v3.get(k), (int, float, np.floating)) and not isinstance(v3.get(k), bool) else v3.get(k))
                          for k in CAMPOS_V3}))
    return ds


def resumo_arcada(ds: List[Dict]) -> Dict[str, float]:
    """Medidas da arcada: lugar médio, forma média das coroas presentes, fração presente, registrada e no lugar."""
    if not ds:
        return {}
    ok = [d for d in ds if d["v3_ok"]]
    pres = [d for d in ds if d["presente"] >= .5]
    fm = [d["forma"] for d in pres if d["forma"] == d["forma"]]
    return dict(md3_n_dentes=len(ds), md3_lugar=float(np.mean([d["lugar"] for d in ds])),
                md3_forma=float(np.mean(fm)) if fm else np.nan, md3_presentes=len(pres) / len(ds), md3_registrados=len(ok) / len(ds),
                md3_custo_mm=float(np.mean([d["v3_custo"] if d["v3_ok"] else CORTE for d in ds])),
                md3_dt_mm=float(np.median([d["v3_dt"] for d in ok])) if ok else np.nan,
                md3_ang_graus=float(np.median([abs(d["v3_ang"]) for d in ok])) if ok else np.nan,
                md3_no_lugar=sum(d["v3_dt"] <= .5 for d in ok) / len(ds))


# --- laudo por dente (usado pelo avaliador do pós-processamento) ---
ID_MIN = .8      # identidade: forma.iou * ncc
POS_MAX = .5     # mm: tolerância de posição (Grünheid, Loh e Larson 2017: >= 0,5 mm é relevante)
GIRO_MAX = 5.    # graus: giro tolerado no laudo (suposição, sem fonte clínica)


def laudo_dente_v2(d: Dict) -> Dict:
    """Três perguntas por dente ('sim', 'nao' ou 'incerto'): é o dente do paciente, está no lugar, qual o ângulo."""
    v2 = d.get("v2", {})
    if d["presente"] < .5:
        return dict(fdi=d["fdi"], dente_certo="nao", motivo="ausente", no_lugar="incerto", angulo="incerto")
    ident = d["forma"]["iou"] * d["ncc"]
    certo = "sim" if ident >= ID_MIN else "nao"
    if v2.get("ambigua"):
        lugar = "incerto"
    else:
        lugar = "sim" if d["dt"] <= POS_MAX else "nao"
    ang = "incerto" if v2.get("ang_ambigua", True) else dict(graus=d["ang"], mais_menos=v2.get("ang_meia_largura"))
    return dict(fdi=d["fdi"], dente_certo=certo, identidade=float(ident), no_lugar=lugar,
                deslocamento_mm=(d["dx"], d["dy"]), angulo=ang)


def laudo_dente(d: Dict) -> Dict:
    """Como laudo_dente_v2, com posição e giro do registro 3D quando ele convergiu."""
    L = laudo_dente_v2(d)
    v3 = d.get("v3", {})
    if L["dente_certo"] == "nao" and L.get("motivo") == "ausente" or not v3.get("ok"):
        L["fonte_pose"] = "v2"
        return L
    L.update(fonte_pose="v3", deslocamento_mm=(v3["dx"], v3["dy"]), no_lugar="sim" if v3["dt"] <= POS_MAX else "nao")
    if v3["ang_ambigua"]:
        L["angulo"], L["giro_ok"] = "incerto", "incerto"
    else:
        L["angulo"] = dict(graus=v3["ang"], mais_menos=2 * v3["sd_ang"])
        L["giro_ok"] = "sim" if abs(v3["ang"]) <= GIRO_MAX else "nao"
    return L


def laudo_arcada(dentes_: List[Dict]) -> Dict:
    """Nota da arcada pela média do lugar e a contagem do laudo: dentes errados, fora do lugar, girados e incertos."""
    L = [laudo_dente(d) for d in dentes_]
    v = np.array([d["lugar"]["iou"] for d in dentes_])
    ruim = [x["fdi"] for x in L if x["dente_certo"] == "nao" or x["no_lugar"] == "nao" or x.get("giro_ok") == "nao"]
    incerto = [x["fdi"] for x in L if x["fdi"] not in ruim and (x["no_lugar"] == "incerto" or x.get("giro_ok") == "incerto")]
    return dict(nota=float(v.mean()), minimo=float(v.min()), pior=int(dentes_[int(v.argmin())]["fdi"]),
                n_dentes=len(L), ruins=ruim, n_ruins=len(ruim), incertos=incerto, laudo=L)
