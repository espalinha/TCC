"""Ajuste fino do TeethDreamer com entrada por fotografias (Cap. 5).

Parte do checkpoint TeethDreamer.ckpt dos autores e treina com as imagens-alvo renderizadas das malhas do acervo.
Com probabilidade 0,5, um caso de treino usa as 4 fotografias segmentadas do paciente no lugar das renderizações
(os casos sem as 4 fotografias usam só renderizações). Taxa de aprendizado 5e-5, 3000 passos, um checkpoint a cada
500 passos (só os pesos). Precisa do TeethDreamer com terceiros/teethdreamer.patch aplicado, que acrescenta ao
conjunto de dados as opções photo_input_dir e photo_prob e corrige a matriz K para o volume de 256 px.

Grava em LOGS/<experimento>: a configuração usada (effective_config.yaml) e o comando exato (launch_cmd.txt).

Uso: python treino/ajuste_fino.py --teethdreamer-dir ~/TeethDreamer --dados DADOS --fotos FOTOS [--passos 3000]
  DADOS tem target/ (alvos renderizados), input/ (entradas renderizadas) e mv-splits.pkl (divisão por paciente);
  FOTOS tem <uid>/000..003.png (frente, esquerda, direita, oclusal), saída da fase 1 do pipeline.
"""
import argparse
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Sequence

TAXA = 5.0e-5
PASSOS = 3000
PROB_FOTO = 0.5
CADA = 500


def comando(td: Path, dados: Path, fotos: Path, logs: Path, passos: int, taxa: float, prob_foto: float, gpus: str) -> List[str]:
    return [
        sys.executable, str(td / "TeethDreamer.py"),
        "-b", str((td / "configs" / "TeethDreamer.yaml").resolve()),
        "--gpus", gpus,
        "--finetune_from", str((td / "ckpt" / "TeethDreamer.ckpt").resolve()),
        f"data.params.target_dir={(dados / 'target').resolve()}",
        f"data.params.input_dir={(dados / 'input').resolve()}",
        f"data.params.uid_set_pkl={(dados / 'mv-splits.pkl').resolve()}",
        f"data.params.validation_dir={(dados / 'input').resolve()}",
        "-l", str(logs), "-c", str(logs),
        f"model.base_learning_rate={taxa}", f"lightning.trainer.max_steps={passos}",
        f"data.params.photo_input_dir={fotos.resolve()}", f"data.params.photo_prob={prob_foto}",
        f"lightning.modelcheckpoint.params.every_n_train_steps={CADA}",
        "lightning.modelcheckpoint.params.filename=ajuste-{step:06}",
        "lightning.modelcheckpoint.params.save_top_k=-1", "lightning.modelcheckpoint.params.save_weights_only=true",
        "lightning.modelcheckpoint.params.save_last=false",
    ]


def main(argv: Sequence[str] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--teethdreamer-dir", required=True, type=Path)
    p.add_argument("--dados", required=True, type=Path)
    p.add_argument("--fotos", required=True, type=Path)
    p.add_argument("--logs", type=Path, default=None, help="padrão: <teethdreamer-dir>/logs")
    p.add_argument("--passos", type=int, default=PASSOS)
    p.add_argument("--taxa", type=float, default=TAXA)
    p.add_argument("--prob-foto", type=float, default=PROB_FOTO)
    p.add_argument("--gpus", default="0")
    p.add_argument("--so-validar", action="store_true", help="confere os caminhos e grava o comando, sem treinar")
    a = p.parse_args(argv)
    td = a.teethdreamer_dir
    for c in (td / "TeethDreamer.py", td / "ckpt" / "TeethDreamer.ckpt", td / "configs" / "TeethDreamer.yaml",
              a.dados / "target", a.dados / "input", a.dados / "mv-splits.pkl", a.fotos):
        if not c.exists():
            sys.exit(f"não encontrado: {c}")
    logs = (a.logs or td / "logs").resolve()
    exp = logs / f"ajuste_{datetime.now():%Y-%m-%d_%H%M%S}"
    exp.mkdir(parents=True, exist_ok=True)
    shutil.copy2(td / "configs" / "TeethDreamer.yaml", exp / "effective_config.yaml")
    cmd = comando(td, a.dados, a.fotos, exp, a.passos, a.taxa, a.prob_foto, a.gpus)
    (exp / "launch_cmd.txt").write_text(" ".join(cmd) + "\n")
    print(" ".join(cmd))
    if not a.so_validar:
        sys.exit(subprocess.run(cmd, cwd=td).returncode)


if __name__ == "__main__":
    main()
