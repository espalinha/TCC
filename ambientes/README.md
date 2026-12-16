# Ambientes

Dois ambientes conda, com as versões usadas na monografia (Python 3.8 e 3.10):

- `TeethDreamer` (Python 3.8): TeethDreamer, NeuS, remoção de fundo e `avaliacao.comparar_gt`.
  numpy 1.24.4, scipy 1.10.1, pandas 2.0.3, **trimesh 4.12.2**, opencv-python 4.9.0.80, pytorch-lightning 1.9.0,
  omegaconf 2.2.3, rembg 2.0.53, ultralytics 8.4.96, matplotlib 3.7.5, Pillow 10.0.0.
- `teeth_refiner` (Python 3.10): pipeline, segmentação, pós-processamento, `avaliacao/` e `analise/`.
  numpy 2.2.6, scipy 1.15.3, pandas 2.3.3, trimesh 5.0.0, opencv-python 5.0.0.93, open3d 0.19.0, torch 2.7.1,
  ultralytics 8.4.124, scikit-learn 1.7.2, matplotlib 3.10.9, Pillow 12.3.0, pytest 9.1.1.

O `comparar_gt` precisa do trimesh 4 para reproduzir os números (no 5 o sorteio ignora `np.random.seed`).
Os p do Wilcoxon dependem da versão do scipy (a 1.11 escolhe outro método que a 1.15 em amostras pequenas).
