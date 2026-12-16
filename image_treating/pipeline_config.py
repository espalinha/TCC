import argparse
import os
from dataclasses import dataclass
from typing import Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))

# sementes da avaliação da monografia; a ordem desempata a escolha da medoide
SEMENTES_PADRAO = (2, 6033, 1, 3, 4, 5)


def _abspath_or_none(path: Optional[str]) -> Optional[str]:
    return os.path.abspath(path) if path else None


@dataclass(frozen=True)
class PipelineConfig:
    """Parametros imutaveis do pipeline. Nenhum caminho depende da posicao deste arquivo."""

    input_dir: str
    output_dir: str
    uid: str
    teethdreamer_dir: str  # injetado: antes era THIS_DIR/../TeethDreamer
    model_path: Optional[
        str
    ]  # pesos do YOLO; fora do repositorio (ex.: /scratch/.../checkpoints/yolo/best.pt)
    imgsz: int = 1920
    conf: float = 0.18
    seg_device: str = "cpu"
    debug: bool = False
    gpu_id: str = "0"
    cpu: int = 4
    neus_config: Optional[str] = None
    sementes: Tuple[int, ...] = SEMENTES_PADRAO  # amostras do TeethDreamer; a medoide vai para o NeuS
    limiar_medoide: float = 0.45  # IoU mínimo entre as silhuetas do grupo concordante
    td_ckpt: Optional[str] = None  # checkpoint do TeethDreamer; None = <teethdreamer_dir>/ckpt/TeethDreamer.ckpt
    refiner_python: str = (
        "python"  # python do ambiente dos programas do corte (ex.: conda env teeth_refiner)
    )
    photo_manifest: Optional[str] = None  # manifesto JSON do pós-processamento por fotografias
    photo_tools_dir: Optional[str] = None  # pasta dos programas do corte guiado pela fotografia
    raw_dir: Optional[str] = None  # fase 0: acervo bruto (somente leitura)
    organize_overwrite: bool = False
    # pastas de cada fase (a saida de uma e a entrada da seguinte); None = subpasta de output_dir
    organized_dir: Optional[str] = None  # fase 0 -> treated/ e with_stl/
    segmentation_dir: Optional[str] = (
        None  # fase 1 -> <uid>_upper/ e <uid>_lower/ (entrada da fase 2)
    )
    generation_dir: Optional[str] = (
        None  # fase 2 -> teethdreamer_output/ e reconstructions/ (entrada da fase 3)
    )
    results_dir: Optional[str] = (
        None  # fase 3 -> photo_postprocessed/ e final/
    )

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "PipelineConfig":
        input_dir = os.path.abspath(args.input_dir)
        return cls(
            input_dir=input_dir,
            output_dir=os.path.abspath(args.output_dir),
            uid=args.uid or os.path.basename(input_dir.rstrip(os.sep)),
            teethdreamer_dir=os.path.abspath(args.teethdreamer_dir),
            model_path=_abspath_or_none(args.model),
            imgsz=args.imgsz,
            conf=args.conf,
            seg_device=args.seg_device,
            debug=args.debug,
            gpu_id=args.gpu_id,
            cpu=args.cpu,
            neus_config=args.neus_config,
            td_ckpt=_abspath_or_none(args.td_ckpt),
            sementes=tuple(args.sementes),
            limiar_medoide=args.limiar_medoide,
            refiner_python=args.refiner_python,
            photo_manifest=_abspath_or_none(args.photo_postprocess),
            photo_tools_dir=_abspath_or_none(args.photo_tools_dir),
            raw_dir=_abspath_or_none(args.raw_dir),
            organize_overwrite=args.organize_overwrite,
            organized_dir=_abspath_or_none(args.organized_dir),
            segmentation_dir=_abspath_or_none(args.segmentation_dir),
            generation_dir=_abspath_or_none(args.generation_dir),
            results_dir=_abspath_or_none(args.results_dir),
        )


class PathLayout:
    """Caminhos derivados de um PipelineConfig (entrada, saidas e ferramentas externas)."""

    def __init__(self, config: PipelineConfig) -> None:
        out, td = config.output_dir, config.teethdreamer_dir
        self.organized_dir = config.organized_dir or os.path.join(
            out, "fase0_organizacao"
        )
        self.treated_dir = os.path.join(self.organized_dir, "treated")
        self.with_stl_dir = os.path.join(self.organized_dir, "with_stl")
        self.segmentation_dir = config.segmentation_dir or os.path.join(
            out, "fase1_entrada"
        )
        gen = config.generation_dir or os.path.join(out, "fase2_geracao3d")
        self.generation_dir = gen
        self.staging_dir = os.path.join(gen, ".td_staging")
        self.td_output_dir = os.path.join(gen, "teethdreamer_output")
        self.seeds_dir = os.path.join(self.td_output_dir, "sementes")
        self.recon_dir = os.path.join(gen, "reconstructions")
        res = config.results_dir or os.path.join(out, "fase3_posprocessamento")
        self.results_dir = res
        self.photo_post_dir = os.path.join(res, "photo_postprocessed")
        self.final_dir = os.path.join(res, "final")
        self.final_images_dir = os.path.join(self.final_dir, "imagens")
        self.nsr_dir = os.path.join(td, "instant-nsr-pl")
        self.td_script = os.path.join(td, "TeethDreamer.py")
        self.td_config = os.path.join(td, "configs", "TeethDreamer.yaml")
        self.td_ckpt = config.td_ckpt or os.path.join(td, "ckpt", "TeethDreamer.ckpt")

    def td_seed_dir(self, seed: int) -> str:
        """Saída do TeethDreamer para uma semente."""
        return os.path.join(self.seeds_dir, f"seed{seed}")
