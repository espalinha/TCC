"""Testes da fase 3: coleta das malhas e pós-processamento por fotografias (sem GPU e sem os programas reais)."""
import dataclasses
import json
import os
from pathlib import Path
from typing import List

import pytest

from errors import PipelineError
from fase3_posprocessamento.coleta import CollectOutputsStep
from fase3_posprocessamento.fotografias.entradas import Evidence, load_evidence
from fase3_posprocessamento.fotografias.estrategias import MeshJob, PhotoCutProcessor
from fase3_posprocessamento.fotografias.step import PhotoPostprocessStep
from pipeline_config import PathLayout

FERRAMENTAS = ("detectar_dentes_foto.py", "esculpir_por_dente.py", "fechar_bordas.py")


def _malha_neus(layout: PathLayout, arcada: str, conteudo: str = "v 0 0 0\n") -> Path:
    """Cria a saída do NeuS no lugar em que a fase 2 a deixa."""
    pasta = Path(layout.recon_dir) / arcada / "exec" / "neus" / "save"
    pasta.mkdir(parents=True)
    malha = pasta / "it20000-mc512.obj"
    malha.write_text(conteudo)
    return malha


def _manifesto(tmp_path: Path, arcadas: List[str]) -> Path:
    """Manifesto válido com arquivos falsos para as arcadas pedidas."""
    meta = tmp_path / "meta"
    meta.mkdir(exist_ok=True)
    (meta / "cond.pkl").write_bytes(b"x")
    dados = {}
    for arcada in arcadas:
        for nome in ("foto", "condicao", "pesos"):
            (tmp_path / f"{arcada}_{nome}").write_bytes(b"x")
        dados[arcada] = {"foto": f"{arcada}_foto", "condicao": f"{arcada}_condicao",
                         "pesos": f"{arcada}_pesos", "metadados": "meta"}
    caminho = tmp_path / "manifesto.json"
    caminho.write_text(json.dumps(dados))
    return caminho


# --- coleta ---------------------------------------------------------------------------------------

def test_coleta_usa_a_reconstrucao_sem_etapas_de_refino(config, layout):
    _malha_neus(layout, "upper")
    os.makedirs(layout.final_dir, exist_ok=True)
    CollectOutputsStep(config, layout).run()
    assert os.path.isfile(os.path.join(layout.final_dir, "p_upper.obj"))
    assert not os.path.exists(os.path.join(layout.final_dir, "p_lower.obj"))


def test_coleta_prefere_a_etapa_de_refino_que_rodou(config, layout, tmp_path):
    _malha_neus(layout, "upper", "reconstrucao\n")
    refinada = tmp_path / "refinada"
    refinada.mkdir()
    (refinada / "p_upper.obj").write_text("refinada\n")
    os.makedirs(layout.final_dir, exist_ok=True)
    CollectOutputsStep(config, layout, refined_dirs=[str(refinada)]).run()
    assert Path(layout.final_dir, "p_upper.obj").read_text() == "refinada\n"


# --- manifesto ------------------------------------------------------------------------------------

def test_manifesto_valido_resolve_os_caminhos(tmp_path):
    evidencias = load_evidence(str(_manifesto(tmp_path, ["lower"])))
    assert set(evidencias) == {"lower"}
    assert evidencias["lower"].photo == (tmp_path / "lower_foto").resolve()


@pytest.mark.parametrize("dados", [{}, {"meio": {}}, {"lower": {"foto": "a"}}])
def test_manifesto_malformado_e_erro(tmp_path, dados):
    caminho = tmp_path / "m.json"
    caminho.write_text(json.dumps(dados))
    with pytest.raises(PipelineError):
        load_evidence(str(caminho))


def test_manifesto_sem_cond_pkl_e_erro(tmp_path):
    caminho = _manifesto(tmp_path, ["upper"])
    (tmp_path / "meta" / "cond.pkl").unlink()
    with pytest.raises(PipelineError, match="cond.pkl"):
        load_evidence(str(caminho))


# --- estratégia de corte --------------------------------------------------------------------------

def _tarefa(tmp_path: Path) -> MeshJob:
    ev = Evidence(tmp_path / "f.jpg", tmp_path / "c.png", tmp_path / "w.pt", tmp_path / "meta")
    return MeshJob("lower", tmp_path / "malha.obj", tmp_path / "saida.obj", tmp_path / "trabalho", ev)


def test_corte_chama_os_tres_programas_em_ordem(tmp_path, runner):
    for nome in FERRAMENTAS:
        (tmp_path / nome).write_text("")
    PhotoCutProcessor(str(tmp_path), "python", runner).process(_tarefa(tmp_path))
    programas = [Path(cmd[1]).name for cmd, _, _ in runner.calls]
    assert programas == list(FERRAMENTAS)
    corte = runner.calls[1][0]
    assert corte[corte.index("--folga") + 1] == "0.012" and "--vaos" in corte
    assert all(env["PYTHONNOUSERSITE"] == "1" for _, _, env in runner.calls)


def test_corte_sem_programa_e_erro(tmp_path, runner):
    with pytest.raises(PipelineError, match="não encontrado"):
        PhotoCutProcessor(str(tmp_path), "python", runner).process(_tarefa(tmp_path))
    assert runner.calls == []


# --- etapa ----------------------------------------------------------------------------------------

class ProcessadorFalso:
    """Grava uma malha qualquer na saída, como faria o corte."""

    def __init__(self, escreve: bool = True) -> None:
        self.tarefas: List[MeshJob] = []
        self._escreve = escreve

    def process(self, job: MeshJob) -> None:
        self.tarefas.append(job)
        if self._escreve:
            job.output.write_text("cortada\n")


def _etapa(config, tmp_path, arcadas, processador):
    config = dataclasses.replace(config, photo_manifest=str(_manifesto(tmp_path, arcadas)))
    layout = PathLayout(config)
    return PhotoPostprocessStep(config, layout, processador), layout


def test_etapa_processa_cada_arcada_e_registra_a_execucao(config, tmp_path):
    processador = ProcessadorFalso()
    etapa, layout = _etapa(config, tmp_path, ["upper", "lower"], processador)
    _malha_neus(layout, "upper")
    _malha_neus(layout, "lower")
    etapa.run()
    assert [t.arch for t in processador.tarefas] == ["upper", "lower"]
    registro = json.loads(Path(layout.photo_post_dir, "execucao.json").read_text())
    assert registro["arcadas"] == ["upper", "lower"]


def test_etapa_exige_evidencia_para_toda_arcada_reconstruida(config, tmp_path):
    etapa, layout = _etapa(config, tmp_path, ["upper"], ProcessadorFalso())
    _malha_neus(layout, "upper")
    _malha_neus(layout, "lower")
    with pytest.raises(PipelineError, match="Faltam evidências"):
        etapa.run()


def test_etapa_exige_pasta_nova(config, tmp_path):
    etapa, layout = _etapa(config, tmp_path, ["upper"], ProcessadorFalso())
    _malha_neus(layout, "upper")
    os.makedirs(layout.photo_post_dir)
    with pytest.raises(PipelineError, match="pasta nova"):
        etapa.run()


def test_etapa_falha_se_o_processador_nao_produz_malha(config, tmp_path):
    etapa, layout = _etapa(config, tmp_path, ["upper"], ProcessadorFalso(escreve=False))
    _malha_neus(layout, "upper")
    with pytest.raises(PipelineError, match="não produziu"):
        etapa.run()
