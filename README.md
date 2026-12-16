# Reconstrução 3D de arcadas dentárias a partir de fotografias intraorais

Código do Trabalho de Conclusão de Curso de Matheus Rodrigues da Silva Espalaor (Bacharelado em Ciência da
Computação, IME-USP, 2026). Aqui estão o pipeline, a avaliação e a estatística da versão final da monografia (ver abaixo o que ficou de fora).

| Pasta | O que tem | Capítulo |
|---|---|---|
| [`image_treating/`](image_treating/README.md) | pipeline: fotos de um paciente → segmentação (YOLOv8-seg) → TeethDreamer (6 sementes) → medoide → NeuS → pós-processamento | 5 e 6 (Arquitetura do código) |
| `posprocessamento/` | corte guiado pela fotografia oclusal e fechamento de bordas | 5 (pós-processamento por fotografias) |
| `avaliacao/` | alinhamento à referência, Chamfer, precisão, cobertura, F@1%, IoU de voxels, métrica por dente | 5 (Avaliação) |
| `analise/` | estatística e figuras: bootstrap por paciente, t pareado, Wilcoxon, Holm | 5 e 6 |
| `treino/` | treino do YOLOv8m-seg e ajuste fino do TeethDreamer | 5 |
| `terceiros/` | `teethdreamer.patch`: as mudanças feitas no TeethDreamer e no instant-nsr-pl | 5 |
| `dados/` | valores por arcada da comparação com renderizações (a tabela por arcada não está no texto) | 6 |

O TeethDreamer, o instant-nsr-pl e a ToothGroupNetwork são de terceiros e não estão neste repositório; ver
[`CREDITOS.md`](CREDITOS.md). Os escaneamentos e as fotografias dos pacientes não são públicos: os programas recebem
as pastas por argumento.

## De onde sai cada resultado

| Na monografia | Programa | Entrada |
|---|---|---|
| Tabela `tab:todos-resumo` e números do texto (comparação com renderizações) | `python -m analise.renderizacoes dados/renderizacoes_por_arcada.csv --excluir 63_74_anos_f_63920` | o CSV do repositório |
| `tab:escolha-passo`, `tab:ajuste-fotos-render`, `tab:ajuste-fotos-custo` | `python -m analise.tabelas_render por_arcada.csv SAIDA --tempos tempos_por_arcada.csv` | medidas por arcada (abaixo) |
| `tab:ajuste-fotos-medias`, `tab:ajuste-fotos-dente`, `tab:ajuste-fotos-pareado`, `tab:ajuste-fotos-s1s2`, `tab:ajuste-fotos-variacao` | `python -m analise.tabelas_validacao metricas_por_arcada.csv SAIDA` | medidas por arcada (abaixo) |
| p por paciente dessas tabelas | `python -m analise.por_paciente validacao PASTA_TABELAS SAIDA` | saída do anterior |
| `tab:ajuste-fotos-fusao` | `python -m analise.fusao metricas_fusao.csv metricas_por_arcada.csv SAIDA` | medidas da fusão |
| `tab:controles-coroa` | `python -m analise.controles t1 ...` e `... t2t3 ...` | métrica por dente nos escaneamentos alterados |
| `tab:corte-reserva`, `tab:fot-medias`, `tab:fot-pareado`, `tab:fot-dente`, `tab:fot-arcadas` | `python -m analise.fotografias PASTA DESENVOLVIMENTO.txt RESERVA.json --excluir 63_74_anos_f_63920` e `python -m analise.por_paciente fotografias PASTA/csv` | `relatorio.json` de cada arcada (`python -m avaliacao.condicoes`) |
| Figuras `fig_ajuste_fotos_1..3` | `python -m analise.figuras validacao PASTA_TABELAS SAIDA --sem-titulo` | tabelas da validação |
| Variação do Chamfer após corte e fechamento | `python -m analise.figuras fotografias metricas_por_arcada.csv SAIDA.pdf` | tabelas das fotografias |

Medidas por arcada: `python -m avaliacao.comparar_gt MALHA REFERENCIA NAO_COBERTOS.npy` (Chamfer, precisão e
cobertura; grava o `med.txt`), `avaliacao.arcada.medir` (Chamfer em mm e IoU de voxels), `avaliacao.arcada.f1`
(F@1%) e `avaliacao.por_dente.avaliar` (métrica por dente).

## Conferência

Cada programa foi conferido contra a saída do código usado na monografia, nos mesmos dados. Saíram idênticos byte a
byte: as tabelas do Cap. 6 (validação por fotografias e por renderização, escolha do passo, custo, fusão,
controles da métrica por dente, checagem por paciente), as medidas por arcada (Chamfer, cobertura, precisão, Chamfer
em mm, IoU de voxels, métrica por dente) e as tabelas do pós-processamento. As figuras são idênticas pixel a pixel, e
a escolha da medoide coincide nas 33 arcadas.

Diferenças conhecidas:
- **F@1%.** Na monografia, os pontos do F@1% eram sorteados pelo trimesh 5, que ignora `np.random.seed`; o mesmo
  código, rodado duas vezes na mesma arcada, deu 0,280 e 0,267. Aqui o sorteio usa um gerador com semente fixa
  (`avaliacao/arcada.py`), então o valor se repete, mas não coincide com o do texto. A diferença por arcada é da ordem
  de 0,01; as conclusões sobre o F@1% não dependem dela.
- **p do Wilcoxon.** Em amostras pequenas, versões diferentes do scipy escolhem métodos diferentes (exato ou
  aproximado). Na tabela do pós-processamento, um p do grupo de desenvolvimento, que não aparece no texto, muda
  com a versão. As versões usadas estão em [`ambientes/`](ambientes/README.md).

## O que não está neste repositório

- **Preparação dos dados de treino**: remoção da gengiva com a ToothGroupNetwork, correção de orientação das malhas e
  renderização das vistas. Esse código depende da ToothGroupNetwork (terceiros) e de scripts que não foram
  reorganizados; sem ele não se reconstrói o conjunto de treino do ajuste fino, só se usa o checkpoint.
- **Tabelas do Cap. 4** (contagens do acervo, feitas por inspeção das pastas) e as do **Cap. 6, validação
  preliminar** (`tab:canon`, `tab:ckpts`, `tab:9casos`, `tab:comparacao_3d`), que vêm de avaliações anteriores ao
  protocolo final.
- Os escaneamentos, as fotografias e os pesos treinados, que não são públicos.

## Testes

```
cd image_treating && python -m pytest tests -q      # pipeline (sem GPU: comandos externos são simulados)
python -m pytest avaliacao/tests analise/tests -q   # medidas e estatística
```

## Licença

MIT ([`LICENSE`](LICENSE)). O patch em `terceiros/` modifica código do TeethDreamer (MIT, IMPACT Lab).
