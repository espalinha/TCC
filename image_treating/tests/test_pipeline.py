import os

import pytest

from cli import select_steps
from errors import PipelineError
from pipeline import Pipeline
from pipeline_config import HERE
from fase3_posprocessamento.coleta import CollectOutputsStep  # noqa: F401
from fase2_geracao3d.malhas import find_final_obj
from fase2_geracao3d.reconstrucao import ReconstructionStep
from fase2_geracao3d.remover_fundo import RemoveBackgroundStep
from fase1_entrada.step import SegmentationStep


def touch(*parts):
    path = os.path.join(*parts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").close()
    return path


@pytest.mark.parametrize("flags, expected", [
    ({}, ["Segmentation", "TeethDreamer", "RemoveBackground", "EscolhaMedoide", "Reconstruction", "CollectOutputs"]),
    ({"skip_recon": True}, ["Segmentation", "TeethDreamer", "RemoveBackground", "EscolhaMedoide", "CollectOutputs"]),
    ({"skip_remove_bg": True}, ["Segmentation", "TeethDreamer", "CollectOutputs"]),
    ({"skip_teethdreamer": True}, ["Segmentation", "CollectOutputs"]),
])
def test_select_steps_respects_chained_skips(config, layout, runner, skip_args, flags, expected):
    steps = select_steps(skip_args(**flags), config, layout, runner)
    assert [type(s).__name__.replace("Step", "") for s in steps] == expected


def test_pipeline_runs_steps_in_order():
    order = []

    class Fake:
        def __init__(self, name):
            self.name = name

        def run(self):
            order.append(self.name)

    Pipeline([Fake("a"), Fake("b")]).run()
    assert order == ["a", "b"]


def test_segmentation_without_model_weights_raises(config, layout, runner):
    with pytest.raises(PipelineError, match="--model"):
        SegmentationStep(config, layout, runner).run()
    assert runner.calls == []


def test_segmentation_command_uses_injected_paths(config, layout, runner):
    touch(config.model_path)
    SegmentationStep(config, layout, runner).run()
    cmd, cwd, _ = runner.calls[0]
    assert cmd[1:3] == ["-m", "fase1_entrada.segmentacao"]
    assert cwd == HERE
    assert cmd[cmd.index("--model") + 1] == config.model_path


def test_reconstruction_prefers_nobg_and_splits_by_arch(config, layout, runner):
    for name in ("p_lower_cond_0_nobg.png", "p_upper_cond_0_nobg.png", "p_upper_cond_0.png"):
        touch(layout.td_output_dir, name)
    ReconstructionStep(config, layout, runner).run()
    assert len(runner.calls) == 4  # tools.py e launch.py para cada arcada
    outs = sorted(c[0][c[0].index("--output") + 1] for c in runner.calls if c[0][1] == "tools.py")
    assert [os.path.basename(os.path.dirname(o)) for o in outs] == ["lower", "upper"]
    assert all(c[1] == layout.nsr_dir for c in runner.calls)


def test_reconstruction_uses_the_monograph_recipe(config, layout, runner):
    touch(layout.td_output_dir, "p_lower_cond_0_nobg.png")
    ReconstructionStep(config, layout, runner).run()
    tools, launch = (c[0] for c in runner.calls)
    assert tools[tools.index("--pose") + 1] == "../meta_info/lower.pkl"
    for arg in ("trainer.max_steps=20000", "seed=42", "system.loss.lambda_eikonal=0.1",
                "system.loss.lambda_normal=0.5", "system.loss.lambda_mask=10"):
        assert arg in launch
    assert launch[launch.index("--config") + 1] == "configs/neus-blender-normal.yaml"


def test_reconstruction_without_strips_raises(config, layout, runner):
    os.makedirs(layout.td_output_dir)
    with pytest.raises(PipelineError):
        ReconstructionStep(config, layout, runner).run()


def test_remove_bg_runs_module_once_per_pending_strip(config, layout, runner):
    for name in ("a.png", "b.png", "b_nobg.png"):
        touch(layout.td_output_dir, name)
    RemoveBackgroundStep(config, layout, runner).run()
    assert len(runner.calls) == 2  # a.png e b.png; os "_nobg" ja gerados nao entram
    assert all(c[0][1:3] == ["-m", "fase2_geracao3d.fundo_branco"] and c[1] == HERE for c in runner.calls)


def test_remove_bg_runs_in_each_seed_folder(config, layout, runner):
    for seed in (1, 2):
        touch(layout.td_seed_dir(seed), "p_lower_cond_0.png")
    RemoveBackgroundStep(config, layout, runner).run()
    srcs = sorted(c[0][3] for c in runner.calls)
    assert srcs == [os.path.join(layout.td_seed_dir(s), "p_lower_cond_0.png") for s in (1, 2)]


def test_remove_bg_without_output_dir_raises(config, layout, runner):
    with pytest.raises(PipelineError):
        RemoveBackgroundStep(config, layout, runner).run()


def test_collect_picks_highest_iteration(config, layout):
    low = touch(layout.recon_dir, "upper", "x", "neus", "save", "it100-mc.obj")
    high = touch(layout.recon_dir, "upper", "x", "neus", "save", "it2000-mc.obj")
    assert find_final_obj(os.path.join(layout.recon_dir, "upper")) == high
    assert find_final_obj(os.path.join(layout.recon_dir, "lower")) is None
    assert low != high
