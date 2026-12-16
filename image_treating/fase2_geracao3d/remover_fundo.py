import os
import sys
from typing import List, Tuple

from commands import CommandRunner
from errors import PipelineError
from pipeline_config import HERE, PathLayout, PipelineConfig


class RemoveBackgroundStep:
    name = "Remocao de fundo branco (remove_bg)"

    def __init__(self, config: PipelineConfig, layout: PathLayout, runner: CommandRunner) -> None:
        self._layout, self._runner = layout, runner

    def run(self) -> None:
        for folder, fn in self._pending_strips():
            name, ext = os.path.splitext(fn)
            dst = os.path.join(folder, f"{name}_nobg{ext}")
            cmd = [sys.executable, "-m", "fase2_geracao3d.fundo_branco", os.path.join(folder, fn), dst]
            self._runner.run(cmd, cwd=HERE)

    def _pending_strips(self) -> List[Tuple[str, str]]:
        """(pasta, PNG) ainda sem versao _nobg, na saida de cada semente (ou em td_output_dir, sem sementes)."""
        td = self._layout.td_output_dir
        if not os.path.isdir(td):
            raise PipelineError(f"teethdreamer_output nao encontrado: {td}")
        seeds = self._layout.seeds_dir
        folders = [os.path.join(seeds, d) for d in sorted(os.listdir(seeds))] if os.path.isdir(seeds) else [td]
        return [(folder, f) for folder in folders for f in sorted(os.listdir(folder))
                if f.endswith(".png") and not f.endswith("_nobg.png")]
