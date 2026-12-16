"""Alinha a malha do NeuS à referência normalizada e mede Chamfer, precisão e cobertura (protocolo da monografia).

Testa as 48 orientações de eixos com ICP rígido + escala (40 passos) e fica a de menor Chamfer. A amostragem
usa semente fixa (padrão 0): a mesma malha dá sempre o mesmo número.

Uso: python -m avaliacao.comparar_gt MALHA REFERENCIA NAO_COBERTOS.npy [--semente 0] > med.txt
"""
import argparse
from typing import Sequence

import numpy as np
from scipy.spatial import cKDTree

from avaliacao import alinhamento, medidas

N_PONTOS = 30000
PASSOS_ICP = 40


def main(argv: Sequence[str] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("malha")
    p.add_argument("referencia")
    p.add_argument("nao_cobertos", help="pontos da referência a mais de 1% da diagonal da malha (.npy)")
    p.add_argument("--semente", type=int, default=0)
    a = p.parse_args(argv)
    P, _ = medidas.amostrar(medidas.carregar(a.malha), N_PONTOS, a.semente)
    G, _ = medidas.amostrar(medidas.carregar(a.referencia), N_PONTOS, a.semente + 1)
    print("semente_amostragem", a.semente)
    print("bbox neus", np.ptp(P, 0).round(3), "bbox gt", np.ptp(G, 0).round(3))
    tg = cKDTree(G)
    X, _, ch, (M, _) = alinhamento.alinhar(P, G, tg, escala=True, it=PASSOS_ICP)
    perm = tuple(int(np.nonzero(M[i])[0][0]) for i in range(3))
    sg = tuple(int(M[i, perm[i]]) for i in range(3))
    d_ng, _, d_gn, _ = medidas.distancias(X, G, tg)
    diag = np.linalg.norm(np.ptp(G, 0))
    print("melhor eixos", perm, sg, "chamfer/diag %.4f" % (ch / diag))
    for t in medidas.LIMIARES:
        print("limiar %.3f*diag: precisao (neus perto do gt) %.3f | cobertura (gt perto do neus) %.3f"
              % (t, (d_ng < t * diag).mean(), (d_gn < t * diag).mean()))
    np.save(a.nao_cobertos, G[d_gn > 0.01 * diag])


if __name__ == "__main__":
    main()
