"""Treino do YOLOv8m-seg que segmenta os dentes nas fotografias (Cap. 5, Seção do modelo de segmentação).

Parte dos pesos pré-treinados da Ultralytics e treina no conjunto público do Roboflow Universe (licença CC BY 4.0);
as fotografias do acervo não entram no treino. Os parâmetros são os do treino que gerou os pesos usados no pipeline
(args.yaml da execução): 300 épocas, entrada de 640 px, AdamW, semente 0.

Uso: python treino/yolo_segmentacao.py CAMINHO/data.yaml [--saida runs_odonto]
"""
import argparse
from typing import Sequence

PARAMETROS = dict(
    epochs=300,
    imgsz=640,
    batch=16,
    device=0,
    workers=8,
    optimizer="AdamW",
    lr0=0.01,
    cos_lr=True,       # decaimento cosseno da taxa de aprendizado
    degrees=15.0,      # rotação leve, como a inclinação da câmera
    hsv_h=0.015,       # pequenas variações de tonalidade
    hsv_v=0.4,         # variações de brilho, como o flash de câmeras diferentes
    scale=0.5,         # variações de zoom
    seed=0,
)


def treinar(data_yaml: str, saida: str, nome: str = "yolov8m_odonto_alta_qualidade") -> None:
    from ultralytics import YOLO

    YOLO("yolov8m-seg.pt").train(data=data_yaml, project=saida, name=nome, **PARAMETROS)


def main(argv: Sequence[str] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data_yaml")
    p.add_argument("--saida", default="runs_odonto")
    a = p.parse_args(argv)
    treinar(a.data_yaml, a.saida)


if __name__ == "__main__":
    main()
