"""Figuras da monografia a partir dos CSVs; só lê, não recalcula nada.

validacao PASTA SAIDA [--sem-titulo]: a partir das tabelas de tabelas_validacao (Cap. 6, ajuste fino nas fotografias)
  1_diferenca_vs_original  diferença modelo − original com IC 95% bootstrap por paciente, uma coluna por métrica
  2_chamfer_por_arcada     Chamfer de cada arcada: original (x) × ajuste fino no passo 3000 (y), com a diagonal
  3_sementes_passos        média de cada semente de treino nos 3 passos, com a linha do original
fotografias CSV SAIDA.pdf: variação do Chamfer de cada arcada, TeethDreamer -> corte + fechamento (metricas_por_arcada.csv
  de fotografias.py); dois painéis (desenvolvimento, novas), eixo limitado a [-20%, +30%], o que passa fica na borda.
Cada figura da validação sai em PNG (300 dpi) e PDF. Com --sem-titulo o título fica para a legenda do LaTeX.
"""
import argparse
import os
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analise.tabelas_validacao import AJUSTE, MEDIA3, S0, S1, S2  # noqa: E402

# paleta categórica de referência (3 primeiros slots: passam CVD em todos os pares)
AZUL, LARANJA, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
CINZA, TINTA, TINTA2 = "#8a8985", "#0b0b0b", "#52514e"
COR_SEMENTE = {S0: AZUL, S1: LARANJA, S2: AQUA}

ESTILO = {
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "axes.edgecolor": "#c9c8c3",
    "axes.labelcolor": TINTA2, "xtick.color": TINTA2, "ytick.color": TINTA2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#ecebe7", "grid.linewidth": 0.6,
    "legend.frameon": False, "figure.dpi": 100, "savefig.bbox": "tight",
}

NOME = {
    "chamfer_mm": "Chamfer (mm)\nmenor é melhor", "iou_2pct": "IoU voxel 2%\nmaior é melhor",
    "cobertura_2pct": "Cobertura 2%\nmaior é melhor", "precisao_2pct": "Precisão 2%\nmaior é melhor",
    "F1": "F@1%\nmaior é melhor", "md3_lugar": "Lugar por dente\nmaior é melhor",
    "md3_forma": "Forma por dente\nmaior é melhor", "md3_dt_mm": "Deslocamento por dente (mm)\nmenor é melhor",
}




def salva(fig: plt.Figure, saida: str, nome: str, sem_titulo: bool) -> None:
    if sem_titulo and fig._suptitle is not None:  # na monografia o título vai na legenda
        fig._suptitle.remove()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(saida, f"{nome}.{ext}"), dpi=300)
    plt.close(fig)
    print("ok", nome)


def validacao(ent: str, saida: str, sem_titulo: bool) -> None:
    os.makedirs(saida, exist_ok=True)
    plt.rcParams.update(ESTILO)
    pa = pd.read_csv(os.path.join(ent, "pareado_vs_original.csv"))
    ar = pd.read_csv(os.path.join(ent, "metricas_por_arcada.csv"))
    foto = ar[ar.entrada == "foto"]

    # 1. Diferença contra o original ------------------------------------------------------------------
    mets = ["chamfer_mm", "iou_2pct", "cobertura_2pct", "precisao_2pct", "F1", "md3_lugar"]
    linhas = [(f"{S0}_1000", "semente 0, passo 1000"), (f"{S0}_2000", "semente 0, passo 2000"), (f"{S0}_3000", "semente 0, passo 3000"),
              (f"{MEDIA3}_1000", "média de 3 sementes, passo 1000"), (f"{MEDIA3}_2000", "média de 3 sementes, passo 2000"),
              (f"{MEDIA3}_3000", "média de 3 sementes, passo 3000")]
    fig, axs = plt.subplots(2, 3, figsize=(8.5, 6), sharey=True, gridspec_kw={"hspace": 0.45, "wspace": 0.12})
    axs = axs.ravel()
    ys = np.arange(len(linhas))[::-1]
    for ax, m in zip(axs, mets):
        for y, (mod, _) in zip(ys, linhas):
            r = pa[(pa.metrica == m) & (pa.modelo == mod)]
            if r.empty:
                continue
            r = r.iloc[0]
            cor = AZUL if "s0" in mod else LARANJA
            ax.plot([r.dif_ic95_boot_inf, r.dif_ic95_boot_sup], [y, y], color=cor, lw=2, solid_capstyle="round")
            ax.plot(r.dif_media, y, "o", ms=6, color=cor, mec="white", mew=1.2, zorder=3)
            if r.p_t_holm < 0.05:  # marca o que passa com Holm
                ax.annotate("*", (r.dif_ic95_boot_sup, y), xytext=(3, -3), textcoords="offset points", color=TINTA, fontsize=10)
        ax.axvline(0, color=TINTA2, lw=0.9)
        ax.set_title(NOME[m], color=TINTA)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="x", labelsize=7.5)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    for ax in axs:
        ax.axhline(2.5, color="#c9c8c3", lw=0.8, ls=(0, (2, 2)))
    axs[0].set_yticks(ys)
    axs[0].set_yticklabels([n for _, n in linhas])
    fig.suptitle("Diferença para o TeethDreamer original nas mesmas 33 arcadas (média e IC 95% bootstrap por paciente; "
                 "* = p < 0,05 com Holm; lugar por dente: 15 arcadas)", fontsize=9, color=TINTA, x=0.01, ha="left", y=1.04)
    salva(fig, saida, "1_diferenca_vs_original", sem_titulo)

    # 2. Chamfer por arcada: original × v10f_s0_3000 -------------------------------------------------
    o = foto[foto.modelo == "original"].set_index("uid").chamfer_mm
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.9), gridspec_kw={"wspace": 0.42})
    for ax, (mod, rot, cor) in zip(axs, [(f"{S0}_3000", "ajuste fino, semente 0, passo 3000", AZUL),
                                         (f"{MEDIA3}_3000", "ajuste fino, média de 3 sementes, passo 3000", LARANJA)]):
        if mod == f"{MEDIA3}_3000":
            v = foto[foto.treino.str.match(rf"{AJUSTE}_s\d") & (foto.passo == 3000)].groupby("uid").chamfer_mm.mean()
        else:
            v = foto[foto.modelo == mod].set_index("uid").chamfer_mm
        c = o.index.intersection(v.index)
        x, y = o[c].to_numpy(), v[c].to_numpy()
        lo, hi = min(x.min(), y.min()) - 0.1, max(x.max(), y.max()) + 0.1
        ax.fill_between([lo, hi], [lo, lo], [lo, hi], color="#eef4fb", lw=0)  # região "modelo melhor"
        ax.plot([lo, hi], [lo, hi], color=TINTA2, lw=0.9)
        ax.scatter(x, y, s=28, color=cor, edgecolor="white", linewidth=1, zorder=3)
        melhor = int((y < x).sum())
        ax.text(0.03, 0.97, f"abaixo da diagonal: {melhor} de {len(c)}\n(ajuste fino melhor que o original)", transform=ax.transAxes,
                ha="left", va="top", fontsize=8, color=TINTA2)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
        ax.set_xlabel("Chamfer do original (mm)")
        ax.set_ylabel(f"Chamfer (mm)\n{rot}", fontsize=8)
    fig.suptitle("Chamfer por arcada (cada ponto é uma arcada; abaixo da diagonal = ajuste fino melhor)", fontsize=9, color=TINTA,
                 x=0.01, ha="left")
    salva(fig, saida, "2_chamfer_por_arcada", sem_titulo)

    # 3. Sementes de treino × passos ------------------------------------------------------------------
    mets3 = ["chamfer_mm", "iou_2pct", "precisao_2pct", "md3_lugar"]
    fig, axs = plt.subplots(2, 2, figsize=(8, 6), gridspec_kw={"hspace": 0.55, "wspace": 0.3})
    axs = axs.ravel()
    passos = [1000, 2000, 3000]
    for ax, m in zip(axs, mets3):
        ref = foto[foto.modelo == "original"][m].mean()
        ax.axhline(ref, color=CINZA, lw=1.4, ls=(0, (4, 2)), label="original")
        for tr, cor in COR_SEMENTE.items():
            mu = [foto[foto.modelo == f"{tr}_{p}"][m].mean() for p in passos]
            ax.plot(passos, mu, "-o", color=cor, lw=2, ms=6, mec="white", mew=1.2, label=tr.replace(f"{AJUSTE}_s", "ajuste fino, semente "))
        ax.set_xticks(passos)
        ax.set_xlim(800, 3200)
        ax.set_xlabel("passo do ajuste fino")
        ax.set_title(NOME[m], color=TINTA)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04), fontsize=8)
    fig.suptitle("Média por semente de treino e passo (33 arcadas; lugar por dente: 15). A linha tracejada é o original.",
                 fontsize=9, color=TINTA, x=0.01, ha="left", y=1.04)
    salva(fig, saida, "3_sementes_passos", sem_titulo)


def fotografias(csv: str, saida: str) -> None:
    df = pd.read_csv(csv)
    p = df.pivot(index='uid', columns='condicao', values='chamfer_mm')
    info = df.drop_duplicates('uid').set_index('uid')
    var = 100 * (p['corte_fechado'] - p['TeethDreamer']) / p['TeethDreamer']
    LIM = (-20, 30)
    TINTA, GRADE = '#1a1a19', '#d9d8d2'
    plt.rcParams.update({'font.size': 8, 'axes.edgecolor': GRADE, 'axes.labelcolor': TINTA,
                         'xtick.color': TINTA, 'ytick.color': TINTA})
    grupos = [('desenvolvimento', 'Desenvolvimento (18 arcadas)', AZUL, 'o'), ('nova', 'Novas (15 arcadas)', LARANJA, 's')]
    fig, eixos = plt.subplots(1, 2, figsize=(6.3, 4.6), sharex=True)
    for ax, (g, titulo, cor, marca) in zip(eixos, grupos):
        v = var[info.grupo == g].sort_values()
        y = range(len(v))
        ax.axvline(0, color='#8a8980', lw=1)
        for x in (-10, 10, 20):
            ax.axvline(x, color=GRADE, lw=0.6, zorder=0)
        xs = v.clip(*LIM)
        ax.hlines(list(y), 0, xs, color=cor, lw=1.2)
        ax.scatter(xs, list(y), s=26, color=cor, marker=marca, edgecolor='white', linewidth=1.2, zorder=3)
        for yi, (u, val) in zip(y, v.items()):
            if val > LIM[1]:
                ax.annotate(f'+{val:.0f}% →', (LIM[1], yi), xytext=(-4, 5), textcoords='offset points', ha='right', fontsize=7)
        rot = [u.replace('_anos', '').replace('_lower', ' inf.').replace('_upper', ' sup.') for u in v.index]
        ax.set_yticks(list(y), rot, fontsize=6.5)
        ax.set_xlim(*LIM)
        ax.set_title(titulo, fontsize=8.5, loc='left', color=TINTA)
        ax.tick_params(length=0)
        for lado in ('top', 'right', 'left'):
            ax.spines[lado].set_visible(False)
        ax.set_xlabel('Variação do Chamfer (%) — negativo é melhor')
    fig.tight_layout()
    fig.savefig(saida)
    plt.close(fig)
    print("ok", saida)


def main(argv: Sequence[str] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="qual", required=True)
    v = sub.add_parser("validacao")
    v.add_argument("pasta")
    v.add_argument("saida")
    v.add_argument("--sem-titulo", action="store_true")
    f = sub.add_parser("fotografias")
    f.add_argument("csv")
    f.add_argument("saida")
    a = p.parse_args(argv)
    if a.qual == "validacao":
        validacao(a.pasta, a.saida, a.sem_titulo)
    else:
        fotografias(a.csv, a.saida)


if __name__ == "__main__":
    main()
