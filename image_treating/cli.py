import argparse
import os
import sys
from typing import List

from commands import CommandRunner, SubprocessRunner
from errors import PipelineError
from pipeline import Pipeline
from pipeline_config import SEMENTES_PADRAO, PathLayout, PipelineConfig
from fase0_organizacao.step import OrganizeAcervoStep
from fase1_entrada.step import SegmentationStep
from fase2_geracao3d.medoide import EscolhaMedoideStep
from fase2_geracao3d.reconstrucao import ReconstructionStep
from fase2_geracao3d.remover_fundo import RemoveBackgroundStep
from fase2_geracao3d.teethdreamer import TeethDreamerStep
from fase3_posprocessamento.coleta import CollectOutputsStep
from fase3_posprocessamento.fotografias.step import PhotoPostprocessStep
from fase3_posprocessamento.fotografias.estrategias import PhotoCutProcessor
from step import Step


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Pipeline: [0) organizacao do acervo] -> 1) tratamento das imagens -> 2) geracao do modelo 3D -> 3) pos-processamento opcional e coleta"
    )
    p.add_argument("--input-dir", default="test_images")
    p.add_argument("--output-dir", default="teethdreamer_out")
    p.add_argument("--uid", default=None)
    p.add_argument(
        "--teethdreamer-dir", default=os.environ.get("TEETHDREAMER_DIR", "TeethDreamer"),
        help="Pasta do repositorio TeethDreamer (Xu et al., MICCAI 2024; ver CREDITOS.md). Padrao: $TEETHDREAMER_DIR",
    )
    p.add_argument("--model", default=os.environ.get("YOLO_PESOS"), help="Fase 1: pesos do YOLO (best.pt). Padrao: $YOLO_PESOS")
    p.add_argument(
        "--td-ckpt",
        default=None,
        help="Fase 2: checkpoint do TeethDreamer (ex.: v10f_s0-step=002999.ckpt). Padrao: <teethdreamer-dir>/ckpt/TeethDreamer.ckpt (original)",
    )
    p.add_argument("--sementes", type=int, nargs="+", default=list(SEMENTES_PADRAO),
                   help="Fase 2: sementes do TeethDreamer; a amostra medoide vai para o NeuS (padrao: as 6 da monografia)")
    p.add_argument("--limiar-medoide", type=float, default=0.45,
                   help="Fase 2: IoU minimo entre silhuetas para o grupo concordante (padrao: 0.45)")
    p.add_argument("--imgsz", type=int, default=1920)
    p.add_argument("--conf", type=float, default=0.18)
    p.add_argument("--debug", action="store_true")
    p.add_argument("--gpu-id", default="0")
    p.add_argument("--seg-device", default="cpu", help="Device da segmentacao YOLO")
    p.add_argument("--cpu", type=int, default=4, help="CPUs para reconstrucao 3D")
    p.add_argument(
        "--neus-config",
        default=None,
        help="Config NeuS (relativo a instant-nsr-pl/ ou absoluto)",
    )
    p.add_argument("--skip-teethdreamer", action="store_true")
    p.add_argument("--skip-remove-bg", action="store_true")
    p.add_argument("--skip-recon", action="store_true")
    p.add_argument("--photo-postprocess", default=None, metavar="MANIFESTO.json",
                   help="Ativa corte e fechamento orientados pela foto; manifesto por arcada")
    p.add_argument("--photo-tools-dir", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "posprocessamento")),
                   help="Pasta dos scripts de pós-processamento por fotografia")
    p.add_argument(
        "--refiner-python",
        default="python",
        help="Python do ambiente dos programas do corte (ex.: teeth_refiner)",
    )
    p.add_argument(
        "--phases",
        type=int,
        nargs="+",
        choices=PHASES,
        default=list(DEFAULT_PHASES),
        help="Fases a executar (padrao: 1 2 3; a 0 e opcional). Ex.: --phases 2 3 continua de uma fase 1 ja pronta",
    )
    p.add_argument("--raw-dir", default=None, help="Fase 0: acervo bruto (somente leitura)")
    p.add_argument("--organize-overwrite", action="store_true", help="Fase 0: sobrescreve arquivos ja organizados")
    p.add_argument("--organized-dir", default=None, help="Fase 0 (saida): treated/ e with_stl/. Padrao: <output-dir>/fase0_organizacao")
    p.add_argument(
        "--segmentation-dir",
        default=None,
        help="Fase 1 (saida) e fase 2 (entrada): <uid>_upper/ e <uid>_lower/. Padrao: <output-dir>/fase1_entrada",
    )
    p.add_argument(
        "--generation-dir",
        default=None,
        help="Fase 2 (saida) e fase 3 (entrada): teethdreamer_output/ e reconstructions/. Padrao: <output-dir>/fase2_geracao3d",
    )
    p.add_argument(
        "--results-dir",
        default=None,
        help="Fase 3 (saida): photo_postprocessed/ e final/. Padrao: <output-dir>/fase3_posprocessamento",
    )
    return p


PHASES = (0, 1, 2, 3)
DEFAULT_PHASES = (1, 2, 3)


def phase0_steps(config, layout) -> List[Step]:
    """Fase 0 (opcional) - organizacao do acervo bruto."""
    return [OrganizeAcervoStep(config, layout)]


def phase1_steps(config, layout, runner) -> List[Step]:
    """Fase 1 - tratamento das imagens de entrada."""
    return [SegmentationStep(config, layout, runner)]


def phase2_steps(args, config, layout, runner) -> List[Step]:
    """Fase 2 - geracao do modelo 3D. Os skips sao encadeados (comportamento original)."""
    if args.skip_teethdreamer:
        return []
    steps: List[Step] = [TeethDreamerStep(config, layout, runner)]
    if not args.skip_remove_bg:
        steps.append(RemoveBackgroundStep(config, layout, runner))
        steps.append(EscolhaMedoideStep(config, layout))
        if not args.skip_recon:
            steps.append(ReconstructionStep(config, layout, runner))
    return steps


def phase3_steps(args, config, layout, runner) -> List[Step]:
    """Fase 3 - pos-processamento por fotografias (opcional) e coleta."""
    steps: List[Step] = []
    refined_dirs = []
    if config.photo_manifest:
        processor = PhotoCutProcessor(config.photo_tools_dir, config.refiner_python, runner)
        steps.append(PhotoPostprocessStep(config, layout, processor))
        refined_dirs.append(layout.photo_post_dir)
    steps.append(CollectOutputsStep(config, layout, refined_dirs))
    return steps


def select_steps(
    args: argparse.Namespace,
    config: PipelineConfig,
    layout: PathLayout,
    runner: CommandRunner,
) -> List[Step]:
    """As fases escolhidas em --phases, sempre na ordem 0, 1, 2, 3."""
    phases = set(args.phases)
    check_phase_inputs(phases, layout)
    steps: List[Step] = []
    if 0 in phases:
        steps += phase0_steps(config, layout)
    if 1 in phases:
        steps += phase1_steps(config, layout, runner)
    if 2 in phases:
        steps += phase2_steps(args, config, layout, runner)
    if 3 in phases:
        steps += phase3_steps(args, config, layout, runner)
    return steps


def phase_outputs(phases, layout) -> List[str]:
    """Uma linha por fase executada: onde ficou a saida dela."""
    where = {
        0: ("fase 0 (organizacao)", layout.organized_dir),
        1: ("fase 1 (imagens)", layout.segmentation_dir),
        2: ("fase 2 (geracao 3D)", layout.generation_dir),
        3: ("fase 3 (pos-processamento)", layout.final_dir),
    }
    return [f"{label}: {path}" for phase, (label, path) in sorted(where.items()) if phase in phases]


def check_phase_inputs(phases, layout) -> None:
    """Uma fase sem a anterior precisa que a saida dela ja exista na pasta indicada."""
    needs = [
        (2, 1, layout.segmentation_dir, "--segmentation-dir", "saida da fase 1"),
        (3, 2, layout.generation_dir, "--generation-dir", "saida da fase 2"),
    ]
    for phase, previous, path, flag, what in needs:
        if phase in phases and previous not in phases and not os.path.isdir(path):
            raise PipelineError(f"fase {phase} sem a fase {previous}: {what} nao encontrada em {path} (use {flag})")


def main() -> None:
    args = build_parser().parse_args()
    config = PipelineConfig.from_args(args)
    layout = PathLayout(config)
    os.makedirs(config.output_dir, exist_ok=True)
    try:
        Pipeline(select_steps(args, config, layout, SubprocessRunner())).run()
    except PipelineError as e:
        sys.exit(f"[ERRO] {e}")
    print("\nConcluido. Saida de cada fase executada:")
    for line in phase_outputs(set(args.phases), layout):
        print(f"  {line}")
