"""Detecta dentes individuais numa foto com o segmentador do projeto e salva as máscaras.

Recebe o caminho de UM arquivo de foto (nunca a pasta do paciente, que também guarda o GT).
Saída NPZ: `mascaras` (n, 600, 900) na miniatura, `confiancas`, `tamanho_foto` (largura, altura).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from ultralytics import YOLO

from apoio_corte import descricao


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("foto", type=Path)
    p.add_argument("pesos", type=Path)
    p.add_argument("saida", type=Path)
    p.add_argument("--confianca", type=float, default=0.18)
    args = p.parse_args()
    if args.saida.exists():
        p.error("Escolha uma saída nova")
    with Image.open(args.foto) as foto:
        tamanho = foto.size
        img = np.asarray(foto.convert("RGB").resize((900, 600), Image.Resampling.LANCZOS))
    pred = YOLO(str(args.pesos)).predict(img[:, :, ::-1].copy(), imgsz=960, conf=args.confianca, classes=[3],
                                         retina_masks=True, device="cpu", verbose=False)[0]
    if pred.masks is None:
        mascaras, conf = np.zeros((0, 600, 900), bool), np.zeros(0)
    else:
        mascaras, conf = pred.masks.data.cpu().numpy() > 0.5, pred.boxes.conf.cpu().numpy()
    np.savez_compressed(args.saida, mascaras=mascaras, confiancas=conf, tamanho_foto=np.asarray(tamanho),
                        origem=json.dumps(dict(foto=descricao(args.foto), pesos=descricao(args.pesos),
                                               confianca_minima=args.confianca)))
    print(len(mascaras), "deteccoes", np.round(np.sort(conf)[::-1], 2).tolist())


if __name__ == "__main__":
    main()
