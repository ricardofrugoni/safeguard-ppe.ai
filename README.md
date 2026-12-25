# SafeGuard PPE AI

**Detecção de capacetes, cabeças e pessoas com visão computacional.**

Projeto experimental de aprendizado de máquina para apoiar a análise visual do uso de equipamentos de proteção individual. O fluxo atual reúne preparação de dados, treinamento de um detector YOLOv8n, avaliação e uma interface Gradio para analisar imagens.

[Modelo e dados](#modelo-e-dados) · [Galeria](#galeria-de-treinamento-e-resultados) · [Resultados](#resultados-registrados) · [Instalação](#instalação) · [Execução](#execução-local) · [Roadmap](#roadmap)

## Estado do projeto

O repositório está na fase de protótipo. Os recursos abaixo estão presentes no código:

| Recurso | Implementação atual |
| --- | --- |
| Preparação do dataset | Download pelo Roboflow e criação de uma divisão de validação quando ela está vazia. |
| Treinamento | Ajuste de pesos pré-treinados do YOLOv8n para as classes do dataset. |
| Avaliação | mAP50, mAP50–95, precisão e recall no conjunto de validação. |
| Inferência em imagens | Caixas delimitadoras, classes, confiança e contagem de detecções por classe. |
| Demonstração | Upload de imagem no Gradio, ajuste de confiança e visualização das predições. |

Integração com câmeras, rastreamento de pessoas, zonas de risco, notificações e aplicativo móvel são possibilidades de evolução. O fluxo atual trabalha com imagens individuais e ainda não constitui um sistema de monitoramento em produção.

## Modelo e dados

### Qual modelo usamos?

O projeto utiliza **YOLOv8n**, a variante nano da família YOLOv8 da Ultralytics, com **PyTorch**. Trata-se de aprendizado profundo supervisionado para detecção de objetos: o modelo aprende com imagens anotadas a localizar objetos e atribuir uma classe a cada caixa.

O treinamento parte de `yolov8n.pt`, com pesos pré-treinados no COCO, e os ajusta ao dataset do projeto por transferência de aprendizado. O arquivo `best.pt` gerado pelo treinamento contém os pesos ajustados. As classes do detector dependem dos pesos carregados; o `yolov8n.pt` original não equivale ao modelo treinado para este projeto. Consulte a [documentação oficial do YOLOv8](https://docs.ultralytics.com/models/yolov8/).

### Dataset e classes

O código utiliza o [Hard Hat Workers, versão 2, no Roboflow Universe](https://universe.roboflow.com/joseph-nelson/hard-hat-workers/dataset/2), exportado no formato YOLOv8.

| Classe | Interpretação no dataset |
| --- | --- |
| `head` | Cabeça. |
| `helmet` | Capacete. |
| `person` | Pessoa. |

O experimento registrado em [Visao_segura.ipynb](Visao_segura.ipynb) usou **4.216 imagens de treino** e **1.053 de validação**, após separar parte das imagens de treino. Aquela separação usou os primeiros arquivos da listagem, sem embaralhamento. Os novos experimentos usam a divisão descrita abaixo.

### Divisão dos dados para os novos experimentos

[scripts/preparar_dados.py](scripts/preparar_dados.py) reúne o Hard Hat Workers e o [Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe) (Ultralytics, CC BY 4.0), que combina fotos reais e imagens geradas. São usadas apenas as classes `head` e `helmet`.

| Conjunto | Imagens | `head` | `helmet` |
| --- | ---: | ---: | ---: |
| Treino: Hard Hat Workers | 4.424 | 4.120 | 12.473 |
| Treino: Construction-PPE | 679 | 543 | 1.097 |
| Validação: Hard Hat Workers | 781 | 719 | 2.255 |
| Validação: Construction-PPE | 121 | 91 | 185 |
| **Teste interno** | 1.766 | 1.803 | 4.863 |
| **Teste externo** | 200 | 179 | 294 |

- **Sem vazamento conhecido:** 64 imagens de treino quase iguais às de teste foram retiradas, e imagens parecidas ficam sempre no mesmo lado da divisão.
- **Reprodutível:** o sorteio tem semente fixa, e a lista completa está em [docs/divisao_dados.csv](docs/divisao_dados.csv).
- **Caixas padronizadas:** o Construction-PPE marca só o casco. As caixas de capacete foram estendidas para incluir o rosto, como no Hard Hat Workers. É uma aproximação geométrica, não uma nova anotação.
- **Sem `person`:** só 3% das imagens de treino têm esse rótulo, embora quase todas mostrem pessoas.

O treino é feito em [notebooks/treinar_colab.ipynb](notebooks/treinar_colab.ipynb), e a avaliação, em [scripts/avaliar.py](scripts/avaliar.py): precisão e recall por classe em uma confiança fixa, com intervalo de 95%.

A detecção de uma cabeça ou de um capacete, isoladamente, não determina o uso correto do EPI. Essa conclusão requer regras de associação entre objetos e validação no contexto de aplicação. Máscaras, coletes e outros EPIs não fazem parte das três classes deste treinamento.

## Galeria de treinamento e resultados

Espaço reservado para documentar visualmente os experimentos. **Os quadros abaixo são marcadores de posição; nenhuma amostra real foi adicionada ainda.**

| Imagem do dataset | Anotações de referência |
| :---: | :---: |
| ![Espaço reservado para uma imagem original do dataset](docs/images/dataset-original.svg) | ![Espaço reservado para uma imagem com as anotações de referência](docs/images/dataset-anotado.svg) |
| Exemplo de cena usada no treinamento. | A mesma cena com as caixas e classes anotadas. |

| Lote de treinamento | Predição em validação |
| :---: | :---: |
| ![Espaço reservado para um lote de imagens de treinamento](docs/images/lote-treinamento.svg) | ![Espaço reservado para o resultado do modelo em uma imagem de validação](docs/images/resultado-inferencia.svg) |
| Visualização de um lote e das transformações aplicadas. | Imagem de validação com as predições do modelo. |

Para preencher a galeria, adicione os arquivos em [`docs/images/`](docs/images/README.md) e substitua os caminhos `.svg` acima pelos arquivos correspondentes. O diretório aceita imagens JPG, JPEG, PNG e WebP no Git. Registre na legenda a origem, o conjunto (treino ou validação), o experimento e, para predições, o limiar de confiança. As instruções e os nomes sugeridos estão no [guia da galeria](docs/images/README.md).

## Resultados registrados

Os valores abaixo vêm da **validação de uma execução no Google Colab em outubro de 2025**, cuja saída está na [versão do notebook daquele commit](https://github.com/ricardofrugoni/safeguard-ppe.ai/blob/033c7bd/Visao_segura.ipynb). Os pesos desse treino não foram preservados. O notebook atual registra outro experimento: 2 épocas em CPU, com mAP50 de 63,1%.

São números de validação, a mesma usada para escolher os pesos, e não do conjunto de teste. Uma nova avaliação, em teste separado e em imagens externas, está em andamento.

| Condição do experimento | Valor registrado |
| --- | --- |
| Modelo | YOLOv8n ajustado para 3 classes |
| Treinamento | 20 épocas, `imgsz=640`, lote de 64 |
| Hardware | NVIDIA A100-SXM4 com 40 GB |
| Ambiente | Python 3.12.12, PyTorch 2.8.0+cu126, Ultralytics 8.3.213 |
| Validação | 1.053 imagens e 4.136 instâncias anotadas |

| Métrica de validação | Resultado |
| --- | ---: |
| mAP50 | 65,2% |
| mAP50–95 | 45,5% |
| Precisão média | 96,1% |
| Recall médio | 61,5% |

**Resultados por classe:**

| Classe | Instâncias | Precisão | Recall | mAP50 |
| --- | ---: | ---: | ---: | ---: |
| `head` | 995 | 93,2% | 91,5% | 95,3% |
| `helmet` | 3.048 | 95,3% | 93,0% | 97,7% |
| `person` | 93 | 100,0% | 0,0% | 2,75% |

A classe `person` apresentou recall zero nessa avaliação. O valor de precisão exibido para ela deve ser interpretado junto desse resultado e do mAP muito baixo; ele não demonstra boa capacidade de detectar pessoas. Melhorar a avaliação dessa classe é uma prioridade. Também não há um benchmark reproduzível de FPS da aplicação completa documentado no repositório.

## Instalação

Use **Python 3.12** como referência para o ambiente local. As dependências estão em [requirements.txt](requirements.txt); as versões são fixas para que o ambiente possa ser reproduzido.

```bash
git clone https://github.com/ricardofrugoni/safeguard-ppe.ai.git
cd safeguard-ppe.ai
python -m venv .venv
```

Ative o ambiente no Windows / PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Ou no Linux / macOS:

```bash
source .venv/bin/activate
```

Instale as dependências:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Para executar o notebook, instale também `ipykernel` e selecione o Python da `.venv` como kernel no editor:

```bash
python -m pip install ipykernel
```

O treinamento pode ser executado em CPU. Para usar uma GPU NVIDIA, siga o [seletor oficial de instalação do PyTorch](https://pytorch.org/get-started/locally/) e verifique a disponibilidade de CUDA no mesmo ambiente usado pelo notebook:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

## Execução local

### Configuração e treinamento

Os padrões de [src/config.py](src/config.py) usam pastas dentro do projeto: `datasets/ppe` para os dados e `runs/` para os pesos. A GPU é usada quando CUDA está disponível; em CPU, o lote é limitado a 8 e o cache em RAM é desativado.

Se o dataset ainda não estiver em `datasets/ppe`, copie `.env.example` para `.env` e preencha `ROBOFLOW_API_KEY`. O `.env` é ignorado pelo Git: **nunca grave a chave no código ou no notebook**.

```bash
cp .env.example .env
python train.py
```

Os pesos são salvos em `runs/ppe_model/weights/best.pt`. O arquivo inicial `yolov8n.pt` pode ser baixado automaticamente pela Ultralytics; os pesos ajustados e o dataset não são distribuídos pelo Git.

### Demonstração com pesos treinados

Depois do treinamento, execute o trecho abaixo na raiz do projeto, em um script ou notebook. Ele carrega o `best.pt` produzido pelo treinamento e abre o Gradio sem solicitar um link público:

```python
from src.app import PPEDetectionApp

app = PPEDetectionApp()
app.load_trained_model()
app.launch_interface(share=False)
```

Acesse `http://localhost:7860`, carregue uma imagem e ajuste o limiar de confiança. A interface retorna a imagem anotada e as estatísticas por classe. Por padrão, a interface só é acessível no próprio computador.

### Scripts existentes e notebook

| Entrada | Comportamento |
| --- | --- |
| `python train.py` | Prepara o dataset, treina e valida usando os padrões de `AppConfig`. |
| `python demo.py` | Carrega o modelo no caminho padrão e abre o Gradio neste computador. |
| `python main.py --no-ui` | Executa preparação, treinamento, validação e uma inferência de exemplo. |
| `python main.py --skip-training --no-ui` | Prepara o dataset, carrega os pesos existentes e avalia. |
| `python main.py --validate-only --model-path CAMINHO/best.pt` | Avalia os pesos indicados usando o dataset configurado. |
| [Visao_segura.ipynb](Visao_segura.ipynb) | Fluxo interativo de instalação, preparação, treinamento, avaliação e demonstração. |

Os scripts funcionam com os padrões de `AppConfig`. Abra o notebook a partir da raiz do projeto, pois os caminhos dele são relativos a ela. As saídas antigas do Colab não indicam que o treinamento foi executado na sessão atual.

Em `main.py`, `--model-path` vale com `--skip-training` e `--validate-only`. Use `--share` para criar um link público temporário do Gradio: as imagens enviadas por ele passam pelo seu computador.

## Estrutura do repositório

```text
.
├── Visao_segura.ipynb       # Experimento e saídas registradas
├── main.py                 # Entrada do fluxo completo
├── train.py                # Treinamento e validação
├── demo.py                 # Demonstração Gradio
├── requirements.txt        # Dependências
├── src/
│   ├── app.py              # Orquestração do fluxo
│   ├── config.py           # Configurações
│   ├── dataset_manager.py  # Download e divisão do dataset
│   ├── detector.py         # Treinamento, inferência e avaliação
│   ├── gradio_interface.py # Interface de imagens
│   └── visualizer.py       # Anotações e resumos visuais
├── scripts/                # Preparação dos dados e avaliação
├── notebooks/              # Treino no Google Colab
├── tests/                  # Testes de configuração e resultados
└── docs/images/            # Galeria e instruções para incluir imagens
```

## Desenvolvimento

Os testes existentes cobrem configurações e estruturas de resultados. Eles não substituem a avaliação do detector em imagens reais.

```bash
python -m pytest tests/
```

Para contribuir, descreva o problema, mantenha as alterações focadas e registre a validação realizada no pull request. Novos resultados de treinamento devem incluir a versão do dataset, a divisão dos dados, os parâmetros, o ambiente e as métricas por classe. Inclua exemplos de falhas junto dos acertos na galeria.

## Roadmap

- [x] Padronizar a configuração entre notebook e scripts e concluir as opções da CLI.
- [x] Remover credenciais fixas do código e centralizar a configuração de download.
- [x] Tornar a divisão de dados reproduzível.
- [ ] Publicar a avaliação nos conjuntos de teste interno e externo.
- [ ] Investigar o baixo desempenho de `person` e ampliar a análise de erros.
- [ ] Publicar amostras anotadas, predições e curvas dos experimentos na galeria.
- [ ] Medir latência e uso de memória no hardware de destino.
- [ ] Avaliar a inclusão de novos EPIs, processamento de vídeo e câmeras.
- [ ] Projetar regras de associação, zonas de risco e alertas após validar o detector.

## Licença e autoria

O projeto é distribuído sob a [AGPL-3.0](LICENSE), a mesma licença do [Ultralytics YOLO](https://www.ultralytics.com/license), do qual depende. Versões anteriores a esta mudança foram publicadas sob MIT. Os datasets têm termos próprios; consulte a página de cada um.

Desenvolvido por **Ricardo Frugoni**. Sugestões e relatos de problemas podem ser registrados nas [issues do repositório](https://github.com/ricardofrugoni/safeguard-ppe.ai/issues).
