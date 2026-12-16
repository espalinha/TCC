"""Adapta uma estratégia de refinamento à interface Step do pipeline."""
import json
from pathlib import Path

from errors import PipelineError
from fase2_geracao3d.malhas import ARCHES, find_final_obj
from .entradas import load_evidence
from .estrategias import MeshJob, MeshProcessor


class PhotoPostprocessStep:
    name = "Pós-processamento orientado por fotografia"

    def __init__(self, config, layout, processor: MeshProcessor) -> None:
        self._config, self._layout, self._processor = config, layout, processor

    def run(self) -> None:
        evidence = load_evidence(self._config.photo_manifest)
        output = Path(self._layout.photo_post_dir)
        if output.exists():
            raise PipelineError("Pós-processamento requer pasta nova: " + str(output))
        jobs = []
        for arch in ARCHES:
            source = find_final_obj(str(Path(self._layout.recon_dir) / arch))
            if not source:
                if arch in evidence:
                    raise PipelineError("Sem reconstrução para a evidência de " + arch)
                continue
            if arch not in evidence:
                raise PipelineError("Faltam evidências para " + arch)
            jobs.append(MeshJob(arch, Path(source).resolve(),
                                output / (self._config.uid + "_" + arch + ".obj"),
                                output / (arch + "_trabalho"), evidence[arch]))
        if not jobs:
            raise PipelineError("Nenhuma reconstrução para pós-processar")
        output.mkdir(parents=True)
        for job in jobs:
            self._processor.process(job)
            if not job.output.is_file() or job.output.stat().st_size == 0:
                raise PipelineError("Pós-processamento não produziu a malha: " + str(job.output))
        (output / "execucao.json").write_text(json.dumps({
            "manifesto": str(Path(self._config.photo_manifest).resolve()),
            "estado": "experimental; requer revisão independente",
            "arcadas": [j.arch for j in jobs],
            "panoramica_no_ajuste": False,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
