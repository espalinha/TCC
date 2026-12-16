import os
import sys
from typing import List

from commands import CommandRunner
from errors import PipelineError
from pipeline_config import PathLayout, PipelineConfig
from fase2_geracao3d.malhas import arch_of

# receita do NeuS da monografia (Cap. 5): pesos que substituem os da configuração dos autores
NEUS_CONFIG = "configs/neus-blender-normal.yaml"
NEUS_PASSOS = 20000
NEUS_SEMENTE = 42
NEUS_PESOS = ("system.loss.lambda_eikonal=0.1", "system.loss.lambda_normal=0.5", "system.loss.lambda_mask=10")


class ReconstructionStep:
    name = "Reconstrucao 3D (instant-nsr-pl)"

    def __init__(
        self, config: PipelineConfig, layout: PathLayout, runner: CommandRunner
    ) -> None:
        self._config, self._layout, self._runner = config, layout, runner

    def run(self) -> None:
        c, l = self._config, self._layout
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=c.gpu_id)
        for fn in self._find_strips():
            arch = arch_of(fn)
            out = os.path.join(l.recon_dir, arch, fn.split(".")[0])
            os.makedirs(out, exist_ok=True)
            # câmeras das 8 vistas a partir da amostra (mesma chamada do run.py do instant-nsr-pl)
            self._runner.run([sys.executable, "tools.py", "--input", os.path.join(l.td_output_dir, fn),
                              "--output", out, "--pose", f"../meta_info/{arch}.pkl", "--normal"], cwd=l.nsr_dir, env=env)
            self._runner.run([sys.executable, "launch.py", "--config", c.neus_config or NEUS_CONFIG,
                              "--gpu", c.gpu_id, "--train", f"--runs_dir={os.path.join(out, 'log')}",
                              f"dataset.scene={os.path.basename(out)}", f"dataset.root_dir={out}", "trial_name=neus",
                              f"exp_dir={out}", f"trainer.max_steps={NEUS_PASSOS}", f"dataset.num_workers={c.cpu}",
                              f"seed={NEUS_SEMENTE}", *NEUS_PESOS], cwd=l.nsr_dir, env=env)

    def _find_strips(self) -> List[str]:
        """Prefere *_nobg.png; senao PNGs com '_cond_'."""
        names = sorted(os.listdir(self._layout.td_output_dir))
        strips = [f for f in names if f.endswith("_nobg.png")] or [
            f for f in names if f.endswith(".png") and "_cond_" in f
        ]
        if not strips:
            raise PipelineError("nenhum strip encontrado em teethdreamer_output")
        return strips
