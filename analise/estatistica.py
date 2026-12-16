"""Resumo por métrica e comparação pareada com a correção de Holm.

Arcadas do mesmo paciente (superior e inferior) não são independentes: o intervalo bootstrap reamostra
pacientes, não arcadas. O t pareado e o Wilcoxon tratam as arcadas como independentes e ficam um pouco
otimistas; por isso os dois aparecem junto do bootstrap.
"""
from typing import Dict, Iterable, Sequence, Set

import numpy as np
import pandas as pd
from scipy import stats

N_BOOT, SEMENTE_BOOT = 10000, 0


def boot_media(d: np.ndarray, pac: np.ndarray) -> np.ndarray:
    """IC 95% (percentis) da média, reamostrando pacientes com reposição."""
    rng = np.random.default_rng(SEMENTE_BOOT)
    ug = sorted(set(pac))
    idx = [np.flatnonzero(pac == g) for g in ug]
    v = [d[np.concatenate([idx[k] for k in rng.choice(len(ug), len(ug))])].mean() for _ in range(N_BOOT)]
    return np.percentile(v, [2.5, 97.5])


def n_poder(dz: float, alvo: float = .8, alfa: float = .05) -> float:
    """n de pares para o t pareado bilateral ter poder `alvo` se o efeito verdadeiro fosse o d_z observado (indicativo)."""
    if not np.isfinite(dz) or dz == 0:
        return np.nan
    for n in range(3, 5001):
        tc = stats.t.ppf(1 - alfa / 2, n - 1)
        nc = abs(dz) * np.sqrt(n)
        if 1 - stats.nct.cdf(tc, n - 1, nc) + stats.nct.cdf(-tc, n - 1, nc) >= alvo:
            return n
    return np.nan


def resumo_col(x: np.ndarray, pac: np.ndarray) -> Dict[str, float]:
    """n, média, mediana, dp, erro padrão, IC 95% t de Student e IC 95% bootstrap por paciente."""
    n = len(x)
    m, s = x.mean(), x.std(ddof=1) if n > 1 else np.nan
    se = s / np.sqrt(n) if n > 1 else np.nan
    t = stats.t.ppf(.975, n - 1) if n > 1 else np.nan
    b = boot_media(x, pac) if n > 1 else (np.nan, np.nan)
    return dict(n=n, n_pacientes=len(set(pac)), media=m, mediana=float(np.median(x)), dp=s, erro_padrao=se,
                ic95_t_inf=m - t * se, ic95_t_sup=m + t * se, ic95_boot_inf=b[0], ic95_boot_sup=b[1])


def holm(ps: Sequence[float]) -> np.ndarray:
    """p corrigidos por Holm, na ordem de entrada."""
    ps = np.asarray(ps, float)
    ordem = np.argsort(ps)
    adj = np.maximum.accumulate([(len(ps) - i) * ps[j] for i, j in enumerate(ordem)])
    out = np.empty(len(ps))
    for i, j in enumerate(ordem):
        out[j] = min(1.0, adj[i])
    return out


def pareado(df: pd.DataFrame, ref: str, metricas: Iterable[str], nome_ref: str, menor_melhor: Set[str]) -> pd.DataFrame:
    """Cada modelo de `df` contra `ref` nas mesmas arcadas, por métrica. Holm entre os modelos da mesma métrica.

    df tem as colunas modelo, uid (<paciente>_<maxilar>) e uma coluna por métrica. dif = modelo − referência.
    """
    linhas = []
    for met in metricas:
        bloco = []
        for m in [x for x in df.modelo.unique() if x != ref and x != "outra"]:
            a = df[df.modelo == m].set_index("uid")[met].dropna()
            b = df[df.modelo == ref].set_index("uid")[met].dropna()
            us = sorted(set(a.index) & set(b.index))
            if len(us) < 3:
                continue
            d = (a[us] - b[us]).to_numpy(float)
            pac = np.array([u.rsplit("_", 1)[0] for u in us])
            sd = d.std(ddof=1)
            t, p = stats.ttest_rel(a[us], b[us])
            try:
                pw = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
            except ValueError:
                pw = np.nan
            dz = d.mean() / sd if sd > 0 else np.nan
            bi = boot_media(d, pac)
            se = sd / np.sqrt(len(d))
            tc = stats.t.ppf(.975, len(d) - 1)
            melhor = -1 if met in menor_melhor else 1
            bloco.append(dict(metrica=met, modelo=m, referencia=nome_ref, n_pares=len(d), n_pacientes=len(set(pac)),
                              media_modelo=float(a[us].mean()), media_ref=float(b[us].mean()), dif_media=d.mean(), dif_dp=sd,
                              dif_ic95_t_inf=d.mean() - tc * se, dif_ic95_t_sup=d.mean() + tc * se,
                              dif_ic95_boot_inf=bi[0], dif_ic95_boot_sup=bi[1], t=t, p_t=p, p_wilcoxon=pw, d_cohen_z=dz,
                              n_80pct_poder=n_poder(dz), arcadas_modelo_melhor=int((melhor * d > 0).sum()),
                              arcadas_ref_melhor=int((melhor * d < 0).sum())))
        if bloco:
            for col in ("p_t", "p_wilcoxon"):
                for r, q in zip(bloco, holm([r[col] for r in bloco])):
                    r[f"{col}_holm"] = q
        linhas += bloco
    return pd.DataFrame(linhas)

