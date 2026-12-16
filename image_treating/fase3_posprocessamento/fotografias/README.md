# Pós-processamento opcional por fotografias

Ativado somente por `--photo-postprocess MANIFESTO.json`. Executa detecção dos dentes na foto oclusal, corte com `esculpir_por_dente.py` (folga 0.012 e corredores de vão) e fechamento com `fechar_bordas.py`. Reutiliza os algoritmos existentes; não usa scan, rótulos TGN ou estatísticas de avaliação na inferência. É um método experimental, que exige revisão da saída; dentes não detectados podem ser cortados. O script de corte mantém seu movimento padrão `mistura`; não se trata de uma ablação apenas de corte.

Exemplo de manifesto para uma reconstrução inferior (adicione `upper` quando existir reconstrução superior):

```json
{
  "lower": {
    "foto": "fotos/oclusal_inferior.jpg",
    "condicao": "segmentadas/paciente_lower/000.png",
    "pesos": "pesos/best.pt",
    "metadados": "TeethDreamer/meta_info"
  }
}
```

Os caminhos são relativos ao manifesto ou absolutos. A foto deve ser a oclusal original; `condicao` deve ser a imagem oclusal segmentada efetivamente usada na reconstrução daquela arcada. O nome `000.png` é ilustrativo: confira a vista e a proveniência. `metadados` deve conter a câmera canônica em `cond.pkl`. Todas as arcadas reconstruídas precisam de evidências; entradas ausentes são erros, não descartes silenciosos.

Na raiz do repositório, para continuar de uma reconstrução pronta:

```bash
python image_treating/run_pipeline.py --phases 3 \
  --generation-dir /dados/saida/fase2_geracao3d \
  --output-dir /dados/nova_execucao --uid paciente \
  --photo-postprocess /dados/evidencias.json \
  --refiner-python /ambientes/refinador/bin/python
```

O Python indicado deve ter as dependências dos três scripts (incluindo Ultralytics para detecção). O padrão de `--photo-tools-dir` aponta para `posprocessamento/` na raiz do repositório; pode ser substituído. A fase 3 grava `photo_postprocessed/<uid>_<arcada>.obj`, diretórios de trabalho por arcada, relatórios dos algoritmos e `execucao.json`. A coleta copia essa malha para `final/` e tenta exportar STL. A pasta `photo_postprocessed/` precisa ser nova, para impedir reaproveitamento de arquivos antigos após falha. A reconstrução de entrada é preservada.

Sem a opção, a fase 3 só coleta a malha do NeuS.

## Organização e extensão

- `entradas.py`: valida somente o manifesto e os arquivos de evidência.
- `estrategias.py`: contrato `MeshProcessor.process(MeshJob)` e adaptador `PhotoCutProcessor`; concentra comandos e parâmetros do método.
- `step.py`: encontra as reconstruções, chama a estratégia e exige saída antes de liberar a coleta.
- `cli.py`: compõe a estratégia com o `CommandRunner` injetado e inclui a etapa apenas quando solicitada.

Para modificar o método existente, altere seus comandos em `PhotoCutProcessor`. Para substituí-lo, implemente `MeshProcessor`, produzindo `job.output` sem modificar `job.source`, e injete a implementação na composição em `phase3_steps`. Não é necessário alterar `Pipeline` nem a coleta. Falhas devem sinalizar `PipelineError`. As interfaces pequenas e a composição separam orquestração, leitura e algoritmo; a compatibilidade da assinatura sozinha não garante equivalência científica dos métodos.

## Panorâmica

O piloto de associação de regiões com auxílio da panorâmica permanece nos scripts experimentais em `posprocessamento/`. Não é executado por este módulo: exige correspondências e revisão manual, não há remontagem completa automática nem ajuste geométrico validado pela panorâmica. Uma futura estratégia pode implementar o mesmo contrato, com entradas e critérios de aceitação próprios, sem apresentar o piloto atual como solução automatizada.
