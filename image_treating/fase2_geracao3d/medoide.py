"""Escolha da amostra medoide entre as sementes do TeethDreamer, sem usar a referência.

Para cada par de sementes calcula o IoU médio das silhuetas nas 8 vistas geradas. Procura o maior grupo
em que todos os pares têm IoU >= limiar (desempate: maior IoU médio) e, dentro dele, a semente com o
maior IoU médio com as outras: a amostra "típica", que vai para o NeuS.
"""
import itertools
import json
import os
import shutil
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image

from errors import PipelineError
from pipeline_config import PathLayout, PipelineConfig

LARGURA_VISTA = 256  # o TeethDreamer devolve as 8 vistas lado a lado, cada uma com 256 px
N_VISTAS = 8


def silhueta(caminho: str) -> np.ndarray:
    """Máscara da amostra sem fundo: alfa > 127."""
    return np.array(Image.open(caminho).convert("RGBA"))[..., 3] > 127


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return (a & b).sum() / max((a | b).sum(), 1)


def iou_medio_vistas(a: np.ndarray, b: np.ndarray) -> float:
    """IoU médio entre as silhuetas de duas amostras, vista a vista."""
    w = LARGURA_VISTA
    return float(np.mean([iou(a[:, i * w:(i + 1) * w], b[:, i * w:(i + 1) * w]) for i in range(N_VISTAS)]))


def escolher_medoide(silhuetas: Dict[int, np.ndarray], limiar: float) -> Tuple[int, List[int]]:
    """Devolve (semente medoide, grupo concordante). A ordem das chaves desempata, como no script original."""
    sementes = list(silhuetas)
    par = {(a, b): iou_medio_vistas(silhuetas[a], silhuetas[b]) for a in sementes for b in sementes if a < b}

    def p(a: int, b: int) -> float:
        return par[(min(a, b), max(a, b))]

    melhor = None
    for k in range(len(sementes), 0, -1):
        for grupo in itertools.combinations(sementes, k):
            if all(p(a, b) >= limiar for a, b in itertools.combinations(grupo, 2)):
                m = np.mean([p(a, b) for a, b in itertools.combinations(grupo, 2)]) if k > 1 else 0
                if melhor is None or m > melhor[0]:
                    melhor = (m, grupo)
        if melhor:
            break
    assert melhor is not None  # com k = 1 todo grupo de uma semente serve
    grupo = list(melhor[1])
    medoide = max(grupo, key=lambda a: np.mean([p(a, b) for b in grupo if b != a]) if len(grupo) > 1 else 0)
    return medoide, grupo


class EscolhaMedoideStep:
    name = "Escolha da amostra medoide"

    def __init__(self, config: PipelineConfig, layout: PathLayout) -> None:
        self._config, self._layout = config, layout

    def run(self) -> None:
        sementes: Sequence[int] = self._config.sementes
        pastas = {s: self._layout.td_seed_dir(s) for s in sementes}
        for s, pasta in pastas.items():
            if not os.path.isdir(pasta):
                raise PipelineError(f"saida da semente {s} nao encontrada: {pasta}")
        nomes = sorted(f for f in os.listdir(pastas[sementes[0]]) if f.endswith("_nobg.png"))
        if not nomes:
            raise PipelineError(f"nenhuma amostra sem fundo em {pastas[sementes[0]]}")
        registro = {}
        for nome in nomes:
            silhuetas = {s: silhueta(os.path.join(pastas[s], nome)) for s in sementes}
            medoide, grupo = escolher_medoide(silhuetas, self._config.limiar_medoide)
            shutil.copy2(os.path.join(pastas[medoide], nome), os.path.join(self._layout.td_output_dir, nome))
            registro[nome] = {"medoide": medoide, "grupo": grupo}
            print(f"  {nome}: semente {medoide} (grupo {grupo})")
        with open(os.path.join(self._layout.td_output_dir, "medoide.json"), "w") as f:
            json.dump({"limiar": self._config.limiar_medoide, "sementes": list(sementes), "escolhas": registro}, f, indent=2)
