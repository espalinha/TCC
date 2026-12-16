"""Validação da métrica por dente com alterações conhecidas nos escaneamentos (tab:controles-coroa, Cap. 6).

Os critérios foram escritos antes da rodada nas 94 arcadas (opostas às do desenvolvimento) e comparam o escore
por dente (avaliacao.por_dente) com o Chamfer por dente.
  T1 localização: com um dente alterado por arcada (deslocado 1 mm, girado 10° ou removido), acerta quem dá o pior
     escore ao dente alterado. 4 sementes de perturbação x 94 arcadas x 3 controles = 1128 pares. Passa se o McNemar
     exato bicaudal dá p < 0,05 a favor do escore.
     escore = dt/0,5 mm + |giro|/5° (dente ausente = pior possível); Chamfer = Chamfer do dente.
  T2 identidade: positivos = dentes certos deslocados até 2 mm e girados até 10°; negativos = 3 dentes trocados pelos
     de outra pessoa no lugar certo. Escore = custo do registro 3D (sem registro = pior). AUC = P(negativo > positivo).
     Passa se o IC 95% (bootstrap por arcada) da diferença de AUC fica acima de 0 e o limite inferior da AUC >= 0,90.
  T3 giro: nos dentes utilizáveis (registrados, não ambíguos, sem rótulo suspeito), P(|erro| <= 5°) com Wilson
     inferior >= 0,95 e fração de utilizáveis com Wilson inferior >= 0,80.

Uso: python -m analise.controles t1 --pares V3_p0.jsonl,CH_p0.jsonl ... --saida t1_agregado.json
     python -m analise.controles t2t3 --v3 V3_p0.jsonl --cham CH_p0.jsonl --saida t2t3_s0.json
"""
import argparse
import json
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats

Z = 1.959963984540054
NB, SEMENTE_BOOT = 2000, 20261112
Tabela = Dict[Tuple[str, str], Dict]


def wilson(k: int, n: int, z: float = Z) -> Tuple[float, float]:
    """Intervalo de Wilson (escore) para k acertos em n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    m = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(m - h), float(m + h)


def mcnemar_exato(b: int, c: int) -> float:
    """b = só a métrica A acerta, c = só B acerta. Bicaudal exato (binomial com p = 1/2)."""
    if b + c == 0:
        return 1.0
    return float(min(1.0, 2 * stats.binom.cdf(min(b, c), b + c, .5)))


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(pos > neg) + P(empate)/2 (Mann-Whitney)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    return float(((pos[:, None] > neg[None]).sum() + .5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


def carrega(arqs: Sequence[str]) -> Tabela:
    T = {}
    for a in arqs:
        for r in map(json.loads, open(a)):
            if "erro" not in r:
                T[(r["uid"], r["tipo"])] = r
    return T


def pose_v3(d: Dict) -> Tuple[float, float]:
    v = d.get("v3") or {}
    if v.get("ok"):
        return v["dt"], v["ang"]
    return d["dt"], d["ang"]


def escore_loc(d: Dict) -> float:
    if d["presente"] < .5:
        return np.inf
    dt, ang = pose_v3(d)
    return dt / .5 + abs(ang) / 5


def linhas_t1(V: Tabela, C: Tabela) -> List[Tuple[str, str, int, int]]:
    """(arcada, controle, acerto do escore, acerto do Chamfer) para cada arcada com um dente alterado."""
    out = []
    for (u, t), r in V.items():
        if not t.startswith(("um_dsl", "um_rot", "um_tira")) or (u, t) not in C:
            continue
        alvo = r["meta"]["dente"]
        sv = {d["fdi"]: escore_loc(d) for d in r["dentes"]}
        sc = {int(k): x["chamfer"] for k, x in C[(u, t)]["dentes"].items()}
        com = sorted(set(sv) & set(sc))
        if alvo not in com:
            continue
        out.append((u, t, int(max(com, key=lambda i: sv[i]) == alvo), int(max(com, key=lambda i: sc[i]) == alvo)))
    return out


def t1(pares: Sequence[Tuple[str, str]]) -> Dict:
    """Junta as sementes de perturbação; McNemar sobre o total e bootstrap por arcada da diferença de acerto."""
    L = []
    for k, (v, c) in enumerate(pares):
        L += [(k,) + x for x in linhas_t1(carrega([v]), carrega([c]))]
    y = np.array([[x[3], x[4]] for x in L])
    b, c = int(((y[:, 0] == 1) & (y[:, 1] == 0)).sum()), int(((y[:, 0] == 0) & (y[:, 1] == 1)).sum())
    p = mcnemar_exato(b, c)
    us = np.array([x[1] for x in L])
    uni = np.unique(us)
    idx = {u: np.nonzero(us == u)[0] for u in uni}
    rng = np.random.default_rng(SEMENTE_BOOT)
    d = []
    for _ in range(NB):
        k = np.concatenate([idx[u] for u in rng.choice(uni, len(uni))])
        d.append(y[k, 0].mean() - y[k, 1].mean())
    ic = np.percentile(d, [2.5, 97.5])
    por = {}
    for t in sorted({x[2] for x in L}):
        m = np.array([x[2] == t for x in L])
        por[t] = dict(n=int(m.sum()), v3=int(y[m, 0].sum()), chamfer=int(y[m, 1].sum()))
    return dict(n_pares=len(L), arcadas=len(uni), b_so_v3=b, c_so_chamfer=c, p_mcnemar=p,
                acerto_v3=float(y[:, 0].mean()), acerto_chamfer=float(y[:, 1].mean()),
                dif=float(y[:, 0].mean() - y[:, 1].mean()), ic_dif_boot_arcada=ic.tolist(), por_controle=por,
                passa=bool(p < .05 and b > c))


def t1_por_semente(V: Tabela, C: Tabela) -> Dict:
    """T1 de uma semente só, por controle (descritivo)."""
    por = {}
    b = c = 0
    for t in sorted({t for (_, t) in V if t.split("+")[-1].startswith(("um_dsl", "um_rot", "um_tira"))}):
        hv = hc = n = 0
        for u, tt, av, ac in linhas_t1({k: r for k, r in V.items() if k[1] == t}, C):
            n += 1
            hv += av
            hc += ac
            b += av and not ac
            c += ac and not av
        por[t] = dict(n=n, v3=[hv, wilson(hv, n)], chamfer=[hc, wilson(hc, n)])
    p = mcnemar_exato(b, c)
    return dict(por_controle=por, b_so_v3=b, c_so_chamfer=c, p_mcnemar=p, passa=bool(p < .05 and b > c))


def escore_id(d: Dict) -> float:
    v = d.get("v3") or {}
    if d["presente"] < .5 or not v.get("ok") or not np.isfinite(v.get("custo", np.inf)):
        return np.inf
    return v["custo"]


def pares_id(V: Tabela, C: Tabela, tipo_pos: str) -> List[Tuple[str, int, float, float]]:
    """(arcada, 1 = dente dele, escore, Chamfer)."""
    out = []
    for (u, t), r in V.items():
        if (u, t) not in C or t not in (tipo_pos, "hib3"):
            continue
        sc = {int(k): x["chamfer"] for k, x in C[(u, t)]["dentes"].items()}
        alvo = set(r["meta"]["trocados"]) if t == "hib3" else {d["fdi"] for d in r["dentes"]}
        for d in r["dentes"]:
            if d["fdi"] in alvo and d["fdi"] in sc:
                out.append((u, int(t != "hib3"), escore_id(d), sc[d["fdi"]]))
    return out


def auc_menor(y: np.ndarray, s: np.ndarray) -> float:
    """AUC com 'menor escore = positivo'; inf entra como o maior valor."""
    s = np.where(np.isfinite(s), s, 1e9)
    return auc(-s[y == 1], -s[y == 0])


def t2(V: Tabela, C: Tabela, tipo_pos: str = "pose3") -> Dict:
    P = pares_id(V, C, tipo_pos)
    if not P:
        return dict(n=0, passa=False)
    us = np.array([p[0] for p in P])
    y, sv, sc = (np.array([p[k] for p in P], float) for k in (1, 2, 3))
    a_v, a_c = auc_menor(y, sv), auc_menor(y, sc)
    rng = np.random.default_rng(SEMENTE_BOOT)
    uni = np.unique(us)
    idx = {u: np.nonzero(us == u)[0] for u in uni}
    dv, av = [], []
    for _ in range(NB):
        k = np.concatenate([idx[u] for u in rng.choice(uni, len(uni))])
        if len(np.unique(y[k])) < 2:
            continue
        x, z = auc_menor(y[k], sv[k]), auc_menor(y[k], sc[k])
        av.append(x)
        dv.append(x - z)
    ic_d, ic_v = np.percentile(dv, [2.5, 97.5]), np.percentile(av, [2.5, 97.5])
    return dict(n_pos=int(y.sum()), n_neg=int((1 - y).sum()), arcadas=len(uni), auc_v3=a_v, auc_chamfer=a_c,
                ic_auc_v3=ic_v.tolist(), dif=a_v - a_c, ic_dif=ic_d.tolist(), v3_sem_registro=int(np.isinf(sv).sum()),
                passa=bool(ic_d[0] > 0 and ic_v[0] >= .90))


def t3(V: Tabela) -> Dict:
    e, n, us = [], 0, 0
    for (u, t), r in V.items():
        if t != "pose3":
            continue
        for d in r["dentes"]:
            if d.get("imposto") is None:
                continue
            n += 1
            v = d.get("v3") or {}
            if not v.get("ok") or v.get("ambigua") or v.get("rotulo_suspeito"):
                continue
            us += 1
            e.append(abs(v["ang"] - d["imposto"][2]))
    e = np.array(e)
    if len(e) == 0:
        return dict(n=0, passa=None)
    k = int((e <= 5).sum())
    return dict(n=n, usaveis=[us, wilson(us, n)], ate5=[k, len(e), wilson(k, len(e))],
                mediana=float(np.median(e)), p90=float(np.percentile(e, 90)), acima10=int((e > 10).sum()),
                passa=bool(wilson(k, len(e))[0] >= .95 and wilson(us, n)[0] >= .80))


def t2t3(v3: Sequence[str], cham: Sequence[str]) -> Dict:
    V, C = carrega(v3), carrega(cham)
    R = dict(T1=t1_por_semente(V, C), T2=t2(V, C), T2_secundario_proprio=t2(V, C, "proprio"), T3=t3(V),
             n_v3=len(V), n_cham=len(C))
    R["criterios"] = {k: v for k, v in dict(T1=R["T1"]["passa"], T2=R["T2"]["passa"], T3=R["T3"]["passa"]).items() if v is not None}
    return R


def main(argv: Sequence[str] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="qual", required=True)
    a1 = sub.add_parser("t1")
    a1.add_argument("--pares", nargs="+", required=True, help="v3.jsonl,chamfer.jsonl por semente de perturbação")
    a1.add_argument("--saida", required=True)
    a2 = sub.add_parser("t2t3")
    a2.add_argument("--v3", nargs="+", required=True)
    a2.add_argument("--cham", nargs="+", required=True)
    a2.add_argument("--saida", required=True)
    a = p.parse_args(argv)
    if a.qual == "t1":
        R = t1([tuple(x.split(",")) for x in a.pares])
        json.dump(R, open(a.saida, "w"), indent=1)
        print(json.dumps(R, indent=1))
    else:
        R = t2t3(a.v3, a.cham)
        json.dump(R, open(a.saida, "w"), indent=1, default=float)
        print(json.dumps(R, indent=1, default=float))


if __name__ == "__main__":
    main()
