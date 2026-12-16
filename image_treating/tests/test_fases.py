import argparse
import dataclasses
import os

import pytest

from cli import build_parser, phase3_steps, select_steps
from errors import PipelineError
from fase0_organizacao.step import OrganizeAcervoStep
from fase3_posprocessamento.coleta import CollectOutputsStep
from fase3_posprocessamento.fotografias.step import PhotoPostprocessStep
from pipeline_config import PathLayout, PipelineConfig
from test_pipeline import touch


def names(steps):
    return [type(s).__name__.replace("Step", "") for s in steps]


# ---------- escolha das fases ----------

def test_phase0_is_optional_and_runs_first(config, layout, runner, skip_args):
    steps = select_steps(skip_args(phases=(0, 1)), config, layout, runner)
    assert names(steps) == ["OrganizeAcervo", "Segmentation"]


def test_default_phases_do_not_include_phase0():
    args = build_parser().parse_args(["--teethdreamer-dir", "td"])
    assert args.phases == [1, 2, 3]


def test_phases_can_be_given_in_any_order(config, layout, runner, skip_args):
    os.makedirs(layout.generation_dir)  # fase 3 sem a 2 usa uma saida ja existente
    steps = select_steps(skip_args(phases=(3, 1)), config, layout, runner)
    assert names(steps) == ["Segmentation", "CollectOutputs"]


def test_phase2_alone_needs_phase1_output(config, layout, runner, skip_args):
    with pytest.raises(PipelineError, match="--segmentation-dir"):
        select_steps(skip_args(phases=(2,)), config, layout, runner)


def test_phase2_alone_accepts_existing_phase1_output(config, layout, runner, skip_args):
    os.makedirs(layout.segmentation_dir)
    steps = select_steps(skip_args(phases=(2,)), config, layout, runner)
    assert names(steps) == ["TeethDreamer", "RemoveBackground", "EscolhaMedoide", "Reconstruction"]


def test_phase3_alone_needs_phase2_output(config, layout, runner, skip_args):
    with pytest.raises(PipelineError, match="--generation-dir"):
        select_steps(skip_args(phases=(3,)), config, layout, runner)


def test_phase3_alone_accepts_existing_phase2_output(config, layout, runner, skip_args):
    os.makedirs(layout.generation_dir)
    assert names(select_steps(skip_args(phases=(3,)), config, layout, runner)) == ["CollectOutputs"]


def test_consecutive_phases_do_not_require_existing_dirs(config, layout, runner, skip_args):
    # 1 -> 2 -> 3 na mesma execucao: as pastas ainda nao existem ao planejar
    assert select_steps(skip_args(phases=(1, 2, 3)), config, layout, runner)


# ---------- pastas escolhidas pelo usuario ----------

def test_default_dirs_are_phase_folders_under_output(config):
    l = PathLayout(config)
    out = config.output_dir
    assert l.organized_dir == os.path.join(out, "fase0_organizacao")
    assert l.segmentation_dir == os.path.join(out, "fase1_entrada")
    assert l.generation_dir == os.path.join(out, "fase2_geracao3d")
    assert l.results_dir == os.path.join(out, "fase3_posprocessamento")


def test_each_phase_output_is_the_next_phase_input(config, tmp_path):
    config = dataclasses.replace(config, segmentation_dir=str(tmp_path / "A"), generation_dir=str(tmp_path / "B"),
                                 results_dir=str(tmp_path / "C"), organized_dir=str(tmp_path / "O"))
    l = PathLayout(config)
    assert l.segmentation_dir == str(tmp_path / "A")
    assert l.td_output_dir.startswith(str(tmp_path / "B")) and l.recon_dir.startswith(str(tmp_path / "B"))
    assert all(p.startswith(str(tmp_path / "C")) for p in (l.photo_post_dir, l.final_dir))
    assert l.treated_dir == os.path.join(str(tmp_path / "O"), "treated")


def test_cli_dirs_reach_the_config(tmp_path):
    args = build_parser().parse_args([
        "--teethdreamer-dir", "td", "--segmentation-dir", str(tmp_path / "s"), "--generation-dir", str(tmp_path / "g"),
        "--results-dir", str(tmp_path / "r"), "--organized-dir", str(tmp_path / "o"), "--raw-dir", str(tmp_path / "raw"),
        "--phases", "0", "1",
    ])
    c = PipelineConfig.from_args(args)
    assert (c.segmentation_dir, c.generation_dir, c.results_dir, c.organized_dir, c.raw_dir) == tuple(
        str(tmp_path / n) for n in ("s", "g", "r", "o", "raw"))
    assert args.phases == [0, 1]


def test_segmentation_writes_to_segmentation_dir(config, layout, runner):
    from fase1_entrada.step import SegmentationStep
    touch(config.model_path)
    SegmentationStep(config, layout, runner).run()
    cmd = runner.calls[0][0]
    assert cmd[cmd.index("--output-dir") + 1] == layout.segmentation_dir


def test_teethdreamer_reads_arch_folders_from_segmentation_dir(config, layout, runner):
    from fase2_geracao3d.teethdreamer import TeethDreamerStep
    touch(layout.segmentation_dir, "p_upper", "000.png")
    touch(layout.segmentation_dir, "p_lower", "000.png")
    TeethDreamerStep(config, layout, runner).run()
    assert sorted(os.listdir(layout.staging_dir)) == ["p_lower", "p_upper"]
    assert os.path.commonpath([layout.staging_dir, layout.generation_dir]) == layout.generation_dir


def test_teethdreamer_without_phase1_output_raises(config, layout, runner):
    from fase2_geracao3d.teethdreamer import TeethDreamerStep
    with pytest.raises(PipelineError, match="--segmentation-dir"):
        TeethDreamerStep(config, layout, runner).run()


# ---------- fase 0 ----------

def test_organize_requires_raw_dir(config, layout):
    with pytest.raises(PipelineError, match="--raw-dir"):
        OrganizeAcervoStep(config, layout).run()


def test_organize_writes_treated_with_stl_and_reports(config, tmp_path):
    raw = tmp_path / "raw" / "Paciente A"
    raw.mkdir(parents=True)
    (raw / "Foto Frente.JPG").write_text("x")
    (raw / "Superior.STL").write_text("x")
    config = dataclasses.replace(config, raw_dir=str(tmp_path / "raw"), organized_dir=str(tmp_path / "org"))
    layout = PathLayout(config)
    OrganizeAcervoStep(config, layout).run()
    assert os.path.isfile(os.path.join(layout.treated_dir, "paciente_a", "foto_frente.jpg"))
    assert os.path.isfile(os.path.join(layout.with_stl_dir, "paciente_a", "superior.stl"))
    assert os.path.isfile(os.path.join(layout.treated_dir, "report_treated.json"))
    assert os.path.isfile(os.path.join(layout.with_stl_dir, "report_with_stl.json"))
    assert (raw / "Superior.STL").exists()  # a origem so e lida


def test_phase_outputs_lists_only_executed_phases(layout):
    from cli import phase_outputs
    lines = phase_outputs({1, 2}, layout)
    assert [l.split(":")[0] for l in lines] == ["fase 1 (imagens)", "fase 2 (geracao 3D)"]
    assert layout.segmentation_dir in lines[0] and layout.generation_dir in lines[1]


def test_td_ckpt_argument_reaches_the_layout(tmp_path):
    ckpt = str(tmp_path / "v10.ckpt")
    args = build_parser().parse_args(["--teethdreamer-dir", "td", "--td-ckpt", ckpt])
    config = PipelineConfig.from_args(args)
    assert PathLayout(config).td_ckpt == ckpt


def test_td_ckpt_defaults_to_original_checkpoint_in_teethdreamer_dir(tmp_path):
    args = build_parser().parse_args(["--teethdreamer-dir", str(tmp_path / "td")])
    config = PipelineConfig.from_args(args)
    assert PathLayout(config).td_ckpt == str(tmp_path / "td" / "ckpt" / "TeethDreamer.ckpt")


def test_photo_postprocess_is_off_by_default(config, layout, runner, skip_args):
    steps = phase3_steps(skip_args(), config, layout, runner)
    assert [type(s) for s in steps] == [CollectOutputsStep]


def test_photo_postprocess_comes_before_collect(config, runner, skip_args, tmp_path):
    cfg = dataclasses.replace(config, photo_manifest=str(tmp_path / "m.json"), photo_tools_dir=str(tmp_path))
    steps = phase3_steps(skip_args(), cfg, PathLayout(cfg), runner)
    assert [type(s) for s in steps] == [PhotoPostprocessStep, CollectOutputsStep]


def test_photo_tools_dir_defaults_to_the_repository_programs():
    config = PipelineConfig.from_args(build_parser().parse_args(["--photo-postprocess", "m.json"]))
    assert os.path.isabs(config.photo_manifest)
    assert os.path.isfile(os.path.join(config.photo_tools_dir, "esculpir_por_dente.py"))


def test_photo_options_reach_the_config(tmp_path):
    args = build_parser().parse_args(["--photo-postprocess", str(tmp_path / "m.json"),
                                      "--photo-tools-dir", str(tmp_path / "ferr")])
    config = PipelineConfig.from_args(args)
    assert config.photo_manifest == str(tmp_path / "m.json")
    assert config.photo_tools_dir == str(tmp_path / "ferr")


def test_removed_options_are_rejected():
    for flag in ("--postprocess", "--sculpt", "--gt"):
        with pytest.raises(SystemExit):
            build_parser().parse_args([flag])
