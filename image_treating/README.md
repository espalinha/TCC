# image_treating

Fotos intraorais de um paciente → malhas 3D das arcadas superior e inferior.

```
[FASE 0  organização do acervo]  │
FASE 1  tratamento das imagens   │ FASE 2  geração do modelo 3D                    │ FASE 3  pós-processamento
segmentação YOLOv8-seg           │ TeethDreamer (6 sementes) ─► remove_bg ─► medoide ─► NeuS (instant-nsr) │ [corte guiado pela foto] ─► coleta
```
Cada fase é um pacote: `fase0_organizacao/` (opcional), `fase1_entrada/`, `fase2_geracao3d/`, `fase3_posprocessamento/`.

> O TeethDreamer e o instant-nsr-pl são de terceiros e ficam fora deste repositório; ver [`../CREDITOS.md`](../CREDITOS.md). Os padrões de `--teethdreamer-dir` e `--model` vêm das variáveis `TEETHDREAMER_DIR` e `YOLO_PESOS`.

### Fases e pastas escolhidas por você
`--phases` escolhe quais fases rodam (padrão `1 2 3`; a 0 é opt-in). A saída de uma fase é a entrada da seguinte, e cada pasta é um argumento:

| Fase | Entrada | Saída (padrão: subpasta de `--output-dir`) |
|---|---|---|
| 0 organização | `--raw-dir` (acervo bruto, só leitura) | `--organized-dir` → `treated/`, `with_stl/` (`fase0_organizacao`) |
| 1 imagens | `--input-dir` (fotos de UM paciente) | `--segmentation-dir` → `<uid>_upper/`, `<uid>_lower/` (`fase1_entrada`) |
| 2 geração 3D | `--segmentation-dir` | `--generation-dir` → `teethdreamer_output/`, `reconstructions/` (`fase2_geracao3d`) |
| 3 pós-proc. | `--generation-dir` (+ `--photo-postprocess`, opcional) | `--results-dir` → `photo_postprocessed/`, `final/` (`fase3_posprocessamento`) |

Rodando uma fase sem a anterior, a pasta com a saída dela tem que existir, senão o pipeline para antes de começar e diz qual argumento usar.
```
# só a organização do acervo
python run_pipeline.py --teethdreamer-dir ~/TeethDreamer --phases 0 --raw-dir /dados/bruto --organized-dir /dados/organizado
# fase 1 agora, fases 2 e 3 depois, em outras pastas
python run_pipeline.py --teethdreamer-dir ~/TeethDreamer --phases 1 --model pesos/best.pt --input-dir /dados/organizado/treated/paciente1 --segmentation-dir /dados/seg
python run_pipeline.py --teethdreamer-dir ~/TeethDreamer --phases 2 3 --uid paciente1 --segmentation-dir /dados/seg --generation-dir /dados/3d --results-dir /dados/final
```
(o `--uid` precisa ser o mesmo nas execuções, porque dá nome a `<uid>_upper/`).
A etapa entre colchetes é opcional (`--photo-postprocess`). Só roda no servidor com GPU;
os testes rodam em qualquer máquina (`python -m pytest tests -q`).

## Uso

```
python run_pipeline.py --teethdreamer-dir ~/TeethDreamer --input-dir fotos/paciente1 --output-dir saida \
    --model pesos/best.pt     # pesos do YOLO: fora do repositório, obrigatório na fase 1
# com o corte guiado pela fotografia oclusal (ver fase3_posprocessamento/fotografias/README.md):
  --photo-postprocess evidencias.json --refiner-python <ambiente teeth_refiner>/bin/python
# fase 2: --sementes 2 6033 1 3 4 5 (padrao, as da monografia) e --limiar-medoide 0.45; a amostra medoide
#   (maior IoU de silhueta com as outras, sem usar a referencia) vai para o NeuS (20 000 passos, receita do Cap. 5)
# pular etapas (encadeado): --skip-teethdreamer | --skip-remove-bg | --skip-recon
```
Saída final em `<results-dir>/final/<uid>_{upper,lower}.obj` (+ `.stl`). Com o corte, entrega a malha cortada; sem ele, a malha do NeuS.

## Arquitetura

**Pipeline** (`cli.py`, `pipeline.py`, `step.py`): `cli.select_steps` junta `phase1_steps + phase2_steps + phase3_steps`, uma lista de `Step`
(`name` + `run()`); `Pipeline` executa em ordem e para no primeiro `PipelineError`.
Um arquivo por etapa, dentro da pasta da sua fase. Comandos externos passam pelo `CommandRunner` (`commands.py`), por isso os testes
usam um `FakeRunner` e não precisam de GPU. Nenhum caminho depende da posição do repositório: tudo vem de
`PipelineConfig` (imutável) e `PathLayout` (caminhos derivados).

**Segmentação** (`fase1_entrada/segmentacao/`): workflow funcional. Cada etapa é uma função `ViewState -> ViewState`;
a ordem fica em `workflow.py`:

```
lateral  = detect, filter_by_base_confidence, clean_masks, drop_red_tissue, drop_outliers,
           absorb_defect_masks, complete_teeth, split_arches, resolve_shared, separate_fused
oclusal  = detect, filter_by_confidence, clean_masks, drop_red_tissue, drop_outliers,
           drop_tissue_shapes, drop_border_blobs, drop_opposite_arch, drop_off_arch,
           absorb_defect_masks, complete_teeth, whole_arch
saídas   = write_teethdreamer, write_debug  (+ write_report, uma vez por caso)
```
Nova etapa = uma função em `stages.py` + uma linha em `workflow.py`.

| Módulo | Responsabilidade |
|---|---|
| `views.py` | reconhece a vista (frente/esquerda/direita/oclusais) pelo nome do arquivo |
| `detector.py` | `Detector` (Protocol) e `YoloDetector`; único lugar que conhece o ultralytics |
| `masks.py` | limpeza de máscaras, outliers, casco convexo, absorção de defeitos |
| `color.py` | filtro de tecido por cor (lábio/gengiva/língua) |
| `occlusal.py` | filtros das oclusais: forma de tecido, lábio na borda, arcada oposta, fora da curva |
| `arch_split.py` | divisão superior/inferior (PCA + k-means), dentes duplicados ou fundidos |
| `confidence.py` | limiar adaptativo de confiança (oclusais) |
| `render.py` / `outputs.py` | imagens quadradas, overlays de debug, relatório |
| `state.py`, `config.py`, `stages.py`, `workflow.py`, `cli.py` | estado, parâmetros, etapas, ordem, linha de comando |

## SOLID, onde aparece
- **S**: uma função/etapa e um arquivo por responsabilidade.
- **O**: novas etapas entram sem alterar as existentes (lista de steps / lista de stages).
- **L**: toda etapa de segmentação tem a mesma assinatura; todo `Step` tem `name` e `run()`.
- **I**: etapas leem só os campos de que precisam; funções de domínio recebem arrays.
- **D**: `Detector` e `CommandRunner` são injetados; o ultralytics e o subprocess ficam nas pontas.

## Comportamentos conhecidos
- Oclusais numeradas (`3.jpg`/`4.jpg`) são reconhecidas mas ignoradas; só nomes que começam com `ocl` são processados.

## Pós-processamento por fotografias

Módulo opcional, ativado por `--photo-postprocess MANIFESTO.json`. Consulte [entradas, execução e extensão](fase3_posprocessamento/fotografias/README.md).
