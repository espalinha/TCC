import os
import shutil
from typing import Optional, Sequence

from pipeline_config import PathLayout, PipelineConfig
from fase2_geracao3d.malhas import ARCHES, find_final_obj


class CollectOutputsStep:
    name = "Coleta de saidas finais"

    def __init__(
        self, config: PipelineConfig, layout: PathLayout, refined_dirs: Sequence[str] = ()
    ) -> None:
        """`refined_dirs`: pastas das etapas de polimento que rodaram, da mais para a menos refinada."""
        self._config, self._layout, self._refined_dirs = config, layout, refined_dirs

    def run(self) -> None:
        os.makedirs(self._layout.final_images_dir, exist_ok=True)
        n = self._copy_images()
        for arch in ARCHES:
            self._collect_arch(arch)
        print(f"  imagens: {self._layout.final_images_dir} ({n} arquivos)")

    def _copy_images(self) -> int:
        td = self._layout.td_output_dir
        pngs = [f for f in sorted(os.listdir(td)) if f.lower().endswith(".png")] if os.path.isdir(td) else []
        for fn in pngs:
            shutil.copy2(os.path.join(td, fn), os.path.join(self._layout.final_images_dir, fn))
        return len(pngs)

    def _collect_arch(self, arch: str) -> Optional[str]:
        src = self._source_mesh(arch)
        if not src:
            print(f"  [aviso] nenhum .obj para '{arch}'")
            return None
        dst = os.path.join(self._layout.final_dir, f"{self._config.uid}_{arch}.obj")
        shutil.copy2(src, dst)
        self._export_stl(dst)
        print(f"  {arch}: {dst}")
        return dst

    def _source_mesh(self, arch: str) -> Optional[str]:
        """Malha da última etapa que rodou (escultor > pós-processamento > reconstrução)."""
        for folder in self._refined_dirs:
            path = os.path.join(folder, f"{self._config.uid}_{arch}.obj")
            if os.path.isfile(path):
                return path
        return find_final_obj(os.path.join(self._layout.recon_dir, arch))

    @staticmethod
    def _export_stl(obj_path: str) -> None:
        try:
            import trimesh
            trimesh.load(obj_path).export(obj_path[:-4] + ".stl")
        except Exception as e:
            print(f"  [aviso] STL nao gerado: {e}")
