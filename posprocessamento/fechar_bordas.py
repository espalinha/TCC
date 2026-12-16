"""Fecha as bordas abertas deixadas pela escultura (esculpir_por_dente.py --corte remover).

Cada laço de borda simples (todo vértice com uma aresta de borda entrando e uma saindo) recebe um vértice no
centroide e um leque de triângulos com a orientação das faces vizinhas. Laços com junção não variedade ficam
abertos e são contados no relatório. Não move nenhum vértice existente. Inferência: só a malha.

Uso: fechar_bordas.py ENTRADA.ply SAIDA.ply [--laco-minimo 3]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh


def bordas(faces):
    """Arestas dirigidas (como aparecem nas faces) que pertencem a uma única face."""
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    chave = np.sort(e, axis=1)
    _, inv, cont = np.unique(chave, axis=0, return_inverse=True, return_counts=True)
    return e[cont[inv.ravel()] == 1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("entrada", type=Path)
    p.add_argument("saida", type=Path)
    p.add_argument("--laco-minimo", type=int, default=3)
    args = p.parse_args()
    if args.saida.exists():
        p.error("Escolha uma saída nova")
    m = trimesh.load(args.entrada, force="mesh", process=False)
    v, f = np.asarray(m.vertices, float), np.asarray(m.faces)
    b = bordas(f)
    # Percurso por aresta: num vértice com mais de uma borda saindo (junção), segue qualquer aresta ainda livre
    # e fecha o laço na primeira volta a um vértice já no caminho.
    sai = {}
    for a, c in b:
        sai.setdefault(int(a), []).append(int(c))
    novos_v, novas_f, fechados, abertos = [], [], 0, 0
    for ini in list(sai):
        while sai.get(ini):
            caminho, pos, a = [ini], {ini: 0}, ini
            while sai.get(a):
                a = sai[a].pop()
                if a in pos:
                    laco = caminho[pos[a]:]
                    for x in laco[1:]:
                        del pos[x]
                    caminho = caminho[:pos[a] + 1]
                    if len(laco) >= args.laco_minimo:
                        c = len(v) + len(novos_v)
                        novos_v.append(v[laco].mean(0))
                        novas_f += [(y, x, c) for x, y in zip(laco, laco[1:] + laco[:1])]
                        fechados += 1
                    else:
                        abertos += 1
                else:
                    pos[a] = len(caminho)
                    caminho.append(a)
            if len(caminho) > 1:
                abertos += 1
    if novos_v:
        v, f = np.vstack([v, novos_v]), np.vstack([f, np.array(novas_f)])
    trimesh.Trimesh(v, f, process=False).export(args.saida)
    rel = dict(arestas_de_borda_antes=int(len(b)), arestas_de_borda_depois=int(len(bordas(f))),
               lacos_fechados=fechados, lacos_deixados_abertos=abertos, faces_criadas=len(novas_f))
    args.saida.with_suffix(".json").write_text(json.dumps(rel, indent=2) + "\n")
    print(json.dumps(rel), flush=True)


if __name__ == "__main__":
    main()
