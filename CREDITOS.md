# Créditos e código de terceiros

Não estão neste repositório e precisam ser obtidos à parte:

| Projeto | Uso aqui | Licença |
|---|---|---|
| [TeethDreamer](https://github.com/ShanghaiTech-IMPACT/TeethDreamer) (IMPACT Lab) | geração das vistas e checkpoint base do ajuste fino; `terceiros/teethdreamer.patch` modifica 5 arquivos dele | MIT |
| [instant-nsr-pl](https://github.com/bennyguo/instant-nsr-pl) (incluído no TeethDreamer) | reconstrução NeuS | ver o repositório |
| [ToothGroupNetwork](https://github.com/limhoyeon/ToothGroupNetwork) | rótulos dos dentes nos escaneamentos (só avaliação e preparação dos dados) | ver o repositório |
| [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) | segmentação dos dentes nas fotografias | AGPL-3.0 |
| Conjunto de segmentação do Roboflow Universe (citado na monografia) | treino do YOLO | CC BY 4.0 |

Aplicar o patch: `cd TeethDreamer && git checkout a400733 && git apply ../TCC/terceiros/teethdreamer.patch`.
