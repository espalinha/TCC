"""Testes da geração por semente e da escolha da amostra medoide."""
import dataclasses
import json
import os

import numpy as np
import pytest
from PIL import Image

from errors import PipelineError
from fase2_geracao3d.medoide import LARGURA_VISTA, N_VISTAS, EscolhaMedoideStep, escolher_medoide, iou_medio_vistas
from fase2_geracao3d.teethdreamer import TeethDreamerStep
from pipeline_config import PathLayout


def _faixa(desloc: int) -> np.ndarray:
    """8 vistas lado a lado, cada uma com um quadrado deslocado de `desloc` pixels."""
    m = np.zeros((LARGURA_VISTA, LARGURA_VISTA * N_VISTAS), bool)
    for i in range(N_VISTAS):
        x = i * LARGURA_VISTA + 60 + desloc
        m[60:180, x:x + 120] = True
    return m


def _salva(caminho: str, mascara: np.ndarray) -> None:
    os.makedirs(os.path.dirname(caminho), exist_ok=True)
    rgba = np.zeros(mascara.shape + (4,), np.uint8)
    rgba[mascara, 3] = 255
    Image.fromarray(rgba).save(caminho)


def test_iou_medio_vistas_de_amostras_iguais_e_1():
    assert iou_medio_vistas(_faixa(0), _faixa(0)) == 1.0


def test_medoide_e_a_amostra_do_meio():
    silhuetas = {1: _faixa(0), 2: _faixa(10), 3: _faixa(20)}
    medoide, grupo = escolher_medoide(silhuetas, limiar=0.45)
    assert grupo == [1, 2, 3] and medoide == 2


def test_amostra_discordante_fica_fora_do_grupo():
    silhuetas = {1: _faixa(0), 2: _faixa(4), 3: _faixa(110)}
    medoide, grupo = escolher_medoide(silhuetas, limiar=0.45)
    assert grupo == [1, 2] and medoide in grupo


def test_sem_par_acima_do_limiar_fica_a_primeira_semente():
    silhuetas = {7: _faixa(0), 8: _faixa(130)}
    assert escolher_medoide(silhuetas, limiar=0.45) == (7, [7])


def test_teethdreamer_gera_uma_saida_por_semente(config, layout, runner):
    os.makedirs(os.path.join(layout.segmentation_dir, "p_upper"))
    cfg = dataclasses.replace(config, sementes=(2, 6033))
    lay = PathLayout(cfg)
    TeethDreamerStep(cfg, lay, runner).run()
    pares = [(c[0][c[0].index("-s") + 1], c[0][c[0].index("--output") + 1]) for c in runner.calls]
    assert pares == [("2", lay.td_seed_dir(2)), ("6033", lay.td_seed_dir(6033))]


def test_etapa_copia_a_medoide_e_registra_a_escolha(config):
    cfg = dataclasses.replace(config, sementes=(1, 2, 3))
    layout = PathLayout(cfg)
    for s, d in zip(cfg.sementes, (0, 10, 20)):
        _salva(os.path.join(layout.td_seed_dir(s), "p_lower_cond_0_nobg.png"), _faixa(d))
    EscolhaMedoideStep(cfg, layout).run()
    copiada = np.array(Image.open(os.path.join(layout.td_output_dir, "p_lower_cond_0_nobg.png")))[..., 3] > 127
    assert np.array_equal(copiada, _faixa(10))
    registro = json.load(open(os.path.join(layout.td_output_dir, "medoide.json")))
    assert registro["escolhas"]["p_lower_cond_0_nobg.png"] == {"medoide": 2, "grupo": [1, 2, 3]}


def test_etapa_sem_saida_de_uma_semente_e_erro(config):
    cfg = dataclasses.replace(config, sementes=(1, 2))
    layout = PathLayout(cfg)
    _salva(os.path.join(layout.td_seed_dir(1), "p_lower_cond_0_nobg.png"), _faixa(0))
    with pytest.raises(PipelineError, match="semente 2"):
        EscolhaMedoideStep(cfg, layout).run()


def test_cli_leva_sementes_e_limiar_a_configuracao():
    from cli import build_parser
    from pipeline_config import PipelineConfig
    config = PipelineConfig.from_args(build_parser().parse_args(["--sementes", "5", "6", "--limiar-medoide", "0.6"]))
    assert config.sementes == (5, 6) and config.limiar_medoide == 0.6
    padrao = PipelineConfig.from_args(build_parser().parse_args([]))
    assert padrao.sementes == (2, 6033, 1, 3, 4, 5) and padrao.limiar_medoide == 0.45
