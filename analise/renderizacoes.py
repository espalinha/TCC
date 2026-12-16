"""Números do texto da comparação com renderizações (Cap. 6): modelo ajustado x original, por arcada.

Lê os valores por arcada (partições de teste e validação) e recalcula médias,
vitórias, a diferença de cobertura com IC 95% por bootstrap de pacientes (10 000 reamostragens, semente 0), a
diferença entre arcadas superiores e inferiores, os grupos de idade e as arcadas cuja oposta ficou fora do treino.

Uso: python -m analise.renderizacoes dados/renderizacoes_por_arcada.csv --excluir 63_74_anos_f_63920
"""
import argparse
import csv
import re
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

Arcada = Dict[str, object]


def ler(caminho: str, excluir: Sequence[str]) -> List[Arcada]:
    """Uma linha por arcada fora do treino (dados/renderizacoes_por_arcada.csv): cobertura e precisão a 2% e chamfer/diag."""
    dados = []
    with open(caminho, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            nome = r["arcada"]
            if any(nome.startswith(x) for x in excluir):
                continue
            pac, arc = nome.rsplit("_", 1)
            dados.append(dict(nome=nome, pac=pac, arc=arc, conj=r["conjunto"], idade=int(re.search(r"_(\d+)_anos", nome).group(1)),
                              ca=float(r["cobertura_ajustado"]), co=float(r["cobertura_original"]),
                              cha=float(r["chamfer_diag_ajustado"]), cho=float(r["chamfer_diag_original"]),
                              pa=float(r["precisao_ajustado"]), po=float(r["precisao_original"])))
    return dados


def boot(sub: List[Arcada], fn: Callable[[List[Arcada]], Optional[float]], n: int = 10000) -> np.ndarray:
    """IC 95% de fn reamostrando pacientes (as duas arcadas de um paciente saem juntas)."""
    ps = sorted({d["pac"] for d in sub})
    pp = {p: [d for d in sub if d["pac"] == p] for p in ps}
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(n):
        am = [d for p in rng.choice(ps, len(ps), replace=True) for d in pp[p]]
        v = fn(am)
        if v is not None:
            bs.append(v)
    return np.percentile(bs, [2.5, 97.5])


def ganho(am: List[Arcada]) -> float:
    """Diferença média de cobertura a 2% (ajustado − original)."""
    return np.mean([d["ca"] - d["co"] for d in am])


def dif_si(am: List[Arcada]) -> Optional[float]:
    s = [d for d in am if d["arc"] == "upper"]
    i = [d for d in am if d["arc"] == "lower"]
    return ganho(s) - ganho(i) if s and i else None


def relatorio(dados: List[Arcada], excluir: Sequence[str]) -> None:
    N = len(dados)
    pacs = sorted({d["pac"] for d in dados})
    contagem = {p: sum(d["pac"] == p for d in dados) for p in pacs}
    print(f"arcadas {N}, pacientes {len(pacs)}, excluídas: {list(excluir)}")
    for nome, sub in (("todas", dados), ("teste", [d for d in dados if d["conj"] == "teste"]),
                      ("val", [d for d in dados if d["conj"] == "val"])):
        w = sum(d["ca"] > d["co"] for d in sub)
        print(f"{nome} ({len(sub)}): ajust {np.mean([d['ca'] for d in sub]):.3f} {np.mean([d['cha'] for d in sub]):.4f} "
              f"{np.mean([d['pa'] for d in sub]):.3f} | orig {np.mean([d['co'] for d in sub]):.3f} {np.mean([d['cho'] for d in sub]):.4f} "
              f"{np.mean([d['po'] for d in sub]):.3f} | ajust ganha {w} de {len(sub)}, original {len(sub) - w}")
    lo, hi = boot(dados, ganho)
    print(f"dif cobertura {ganho(dados):+.4f} IC [{lo:.3f}; {hi:.3f}]; dif chamfer {np.mean([d['cha'] - d['cho'] for d in dados]):+.4f}; "
          f"dif precisão {np.mean([d['pa'] - d['po'] for d in dados]):+.4f}")
    for a in ("upper", "lower"):
        s = [d for d in dados if d["arc"] == a]
        print(f"{a}: {len(s)} arcadas, ganho {ganho(s):+.3f} (de {np.mean([d['co'] for d in s]):.3f} para {np.mean([d['ca'] for d in s]):.3f}),"
              f" vitórias {sum(d['ca'] > d['co'] for d in s)}")
    lo, hi = boot(dados, dif_si)
    print(f"sup - inf {dif_si(dados):+.3f} IC [{lo:+.3f}; {hi:+.3f}]")
    for nome, s in (("<18", [d for d in dados if d["idade"] < 18]), (">=18", [d for d in dados if d["idade"] >= 18])):
        lo, hi = boot(s, ganho)
        print(f"idade {nome}: {len(s)} arcadas, ganho {ganho(s):+.3f} IC [{lo:+.3f}; {hi:+.3f}]")
    amb = [d for d in dados if contagem[d["pac"]] == 2]
    uma = [d for d in dados if contagem[d["pac"]] == 1]
    lo, hi = boot(amb, ganho)
    rng = np.random.default_rng(0)
    ba = np.percentile([ganho([amb[i] for i in rng.integers(0, len(amb), len(amb))]) for _ in range(10000)], [2.5, 97.5])
    print(f"oposta fora do treino (as duas arcadas no conjunto): {len(amb)} arcadas de {len(amb) // 2} pacientes, ganho {ganho(amb):+.3f}, "
          f"vitórias {sum(d['ca'] > d['co'] for d in amb)}, IC pac [{lo:+.3f}; {hi:+.3f}], IC arcadas [{ba[0]:+.3f}; {ba[1]:+.3f}]; "
          f"oposta no treino: {len(uma)} arcadas, ganho {ganho(uma):+.3f}")
    print(f"precisão < cobertura: ajust {sum(d['pa'] < d['ca'] for d in dados)} de {N}, orig {sum(d['po'] < d['co'] for d in dados)} de {N}")
    pior = sorted(dados, key=lambda d: d["ca"])[:5]
    print("piores (ajust):", [(d["nome"], d["ca"], d["co"]) for d in pior])


def main(argv: Sequence[str] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv")
    p.add_argument("--excluir", default="", help="prefixos de arcada a tirar por erro de dado, separados por vírgula")
    a = p.parse_args(argv)
    excluir = [x for x in a.excluir.split(",") if x]
    relatorio(ler(a.csv, excluir), excluir)


if __name__ == "__main__":
    main()
