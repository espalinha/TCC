"""Contrato de refinamento e adaptador para os scripts científicos existentes."""
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from commands import CommandRunner
from errors import PipelineError
from .entradas import Evidence


@dataclass(frozen=True)
class MeshJob:
    arch: str
    source: Path
    output: Path
    work: Path
    evidence: Evidence


class MeshProcessor(Protocol):
    def process(self, job: MeshJob) -> None:
        """Produz output sem modificar source; falhas devem interromper a etapa."""
        ...


class PhotoCutProcessor:
    """Detecção -> corte guiado pela foto -> fechamento de bordas, em subprocessos."""

    def __init__(self, tools: str, python: str, runner: CommandRunner) -> None:
        if not tools:
            raise PipelineError("Informe --photo-tools-dir")
        self._tools = Path(tools).resolve()
        self._python, self._runner = python, runner

    def process(self, job: MeshJob) -> None:
        scripts = [self._tools / name for name in (
            "detectar_dentes_foto.py", "esculpir_por_dente.py", "fechar_bordas.py")]
        for script in scripts:
            if not script.is_file():
                raise PipelineError("Script de pós-processamento não encontrado: " + str(script))
        job.work.mkdir(parents=True, exist_ok=False)
        detections = job.work / "deteccoes.npz"
        cut = job.work / "corte"
        evidence = job.evidence
        commands = [
            [scripts[0], evidence.photo, evidence.weights, detections],
            [scripts[1], job.source, evidence.condition, detections, evidence.metadata, cut,
             "--arcada", job.arch, "--folga", "0.012", "--vaos", "--vaos-modo", "corredor"],
            [scripts[2], cut / ("esculpida" + job.source.suffix.lower()), job.output],
        ]
        env = dict(os.environ, PYTHONNOUSERSITE="1")
        try:
            for command in commands:
                self._runner.run([self._python] + [str(x) for x in command],
                                 cwd=str(self._tools), env=env)
        except (OSError, subprocess.CalledProcessError) as exc:
            raise PipelineError("Pós-processamento falhou em {}: {}".format(job.arch, exc)) from exc
