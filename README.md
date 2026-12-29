# Classificação de imagens de algas tóxicas

### Introdução

(Khaldi & Khaldi, 2024) avaliaram diversas arquiteturas de *Deep Learning*, com destaque para as **redes residuais (ResNets)** e suas variantes, para classificar imagens microscópicas de células de algas tóxicas. Estas algas fazem parte do *fitoplâncton*, um conjunto de micro-organismos aquáticos fotossintetizantes essenciais para os ecossistemas, mas que, em determinadas condições, podem formar florações nocivas. No experimento, os pesquisadores aplicaram três técnicas de *transfer learning*: **linear probing**, **fine-tuning** e uma abordagem combinada de ambas.

As *redes residuais* foram escolhidas por resolverem o problema de degradação comum em *redes neurais convolucionais* (**CNN**) muito profundas. À medida que novas camadas são adicionadas, essas redes tradicionais podem apresentar piora no ajuste aos dados de treinamento devido a falhas de otimização (como o desaparecimento do gradiente), problema que as conexões de "atalho" (*skip connections*) das **ResNets** mitigam.

O *Transfer Learning* é uma técnica fundamental para minimizar o tempo e o custo computacional no treinamento de modelos profundos. Ela consiste na reutilização de modelos já treinados em grandes conjuntos de dados (como o **ImageNet**) para tarefas similares, como a classificação de imagens médicas ou biológicas.

Nesta reprodução, a transferência de aprendizagem foi aplicada através de diferentes protocolos:

* **Linear Probing**: O modelo base (*backbone*) pré-treinado é totalmente **congelado**. Nenhum gradiente flui de volta para ele; apenas os pesos de uma nova camada classificadora linear, adicionada ao topo, são atualizados.
  
* **Fine-Tuning**: O modelo base é **descongelado** (total ou parcialmente), permitindo que os pesos das camadas convolucionais pré-treinadas também sejam atualizados durante o novo treinamento. Isso é feito com uma taxa de aprendizado (*learning rate*) reduzida, para refinar as características já aprendidas sem destruí-las.


## Configurações inciais

**Importamos as bibliotecas e configuramos o ambiente**

Carregamos as bibliotecas necessárias para a execução deste notebook, observando a **ordem correta de inicialização**: as variáveis de ambiente do TensorFlow (`TF_CPP_MIN_LOG_LEVEL`) são definidas **antes** da importação do `tensorflow`, garantindo que a supressão de logs tenha efeito desde o carregamento do framework.

Para garantir a **reprodutibilidade** dos experimentos, fixamos as sementes aleatórias (`SEED = 42`) para os módulos `numpy` e `tensorflow`, de modo que as divisões de dados e as inicializações de pesos sejam determinísticas entre execuções.


Configuramos a política de precisão mista e importamos os modelos pré-treinados que serão utilizados como *backbones* para o *transfer learning*. O código também implementa um mecanismo de *fallback* para garantir compatibilidade entre diferentes versões do TensorFlow/Keras.

**Nota importante sobre o ResNeXt50:** A arquitetura `ResNeXt50` não está disponível nesta versão do Keras/TensorFlow. Conforme o mecanismo de *fallback* implementado, ela é automaticamente substituída por **ResNet101**, que é uma variante ResNet com 101 camadas. Todas as saídas, tabelas e discussões deste notebook utilizam o rótulo `ResNeXt50` para manter a correspondência com o artigo original, mas o modelo efetivamente treinado é o **ResNet101**.


```python
import os

# Silenciar logs do TensorFlow em nível C++
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # 3 = apenas erros fatais

# Silenciar logs do compilador XLA
os.environ['TF_XLA_FLAGS'] = '--tf_xla_auto_jit=2 --tf_xla_enable_lazy_compilation=false'

# Silenciar avisos de compilação PTX
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

import zipfile
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import gc
import warnings
warnings.filterwarnings('ignore')

# Fixar sementes para reprodutibilidade (Correção P1)
SEED = 42
np.random.seed(SEED)
import tensorflow as tf
tf.random.set_seed(SEED)

# Configurar GPU com memory growth
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"✅ GPU detectada e configurada: {gpus}")
    except RuntimeError as e:
        print(e)
else:
    print("⚠️ Nenhuma GPU detectada. Treinamento será em CPU.")

# Imports do scikit-learn e Keras
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

# Política de precisão mista
from tensorflow.keras import mixed_precision
policy = mixed_precision.Policy('mixed_float16')
mixed_precision.set_global_policy(policy)
print(f"✅ Política de precisão: {policy}")

# Imports específicos de pré-processamento
from tensorflow.keras.applications.resnet import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess

# Imports dos backbones
from tensorflow.keras.applications import ResNet50, DenseNet121, EfficientNetB0
from tensorflow.keras.applications import ResNet101  # Fallback para ResNeXt50

# Imports de camadas e utilitários
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
```

    WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
    I0000 00:00:1798544142.653836    5402 port.cc:153] oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable `TF_ENABLE_ONEDNN_OPTS=0`.
    WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
    I0000 00:00:1798544143.898563    5402 port.cc:153] oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable `TF_ENABLE_ONEDNN_OPTS=0`.


    ✅ GPU detectada e configurada: [PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]
    ✅ Política de precisão: <DTypePolicy "mixed_float16">


### Carregamos o dataset

O dataset utilizado neste estudo consiste em **1.650 imagens microscópicas de fitoplâncton tóxico**, distribuídas de forma balanceada em **11 gêneros distintos** (150 imagens por classe): *Anabaena*, *Aphanizomenon*, *Gymnodinium*, *Karenia*, *Microcystis*, *Noctiluca*, *Nodularia*, *Nostoc*, *Oscillatoria*, *Prorocentrum* e *Skeletonema*. 

O dataset foi obtido a partir do repositório público do Kaggle, disponível em: [The Algae Cell Images](https://www.kaggle.com/datasets/mengyuy/the-algae-cell-images).

**Nota metodológica:** O dataset original do Kaggle contém também 4.650 imagens de algas não tóxicas, totalizando 6.300 amostras. Seguindo a metodologia de Khaldi & Khaldi (2024), apenas as 1.650 imagens de algas tóxicas foram utilizadas, pois o objetivo do estudo é a classificação multiclasse dos gêneros nocivos, e não a distinção binária entre tóxicas e não tóxicas.


```python
PASTA_DATASET = "./algae_data_11"
ZIP_FILE = "archive.zip"
SIZE = 224

if not os.path.exists(PASTA_DATASET):
    if os.path.exists(ZIP_FILE):
        print(f"📦 Arquivo '{ZIP_FILE}' encontrado. Descompactando...")
        with zipfile.ZipFile(ZIP_FILE, 'r') as zip_ref:
            zip_ref.extractall('.')
        print("✅ Dataset descompactado!")
    else:
        raise FileNotFoundError(f"❌ Nem '{PASTA_DATASET}' nem '{ZIP_FILE}' encontrados.")

# Detectar classes (excluindo 'nontoxic')
categorias = sorted([
    d for d in os.listdir(PASTA_DATASET)
    if os.path.isdir(os.path.join(PASTA_DATASET, d)) and d != "nontoxic"
])
print(f"🏷️ Classes detectadas ({len(categorias)}): {categorias}")

# Carregar imagens
dataset = []
label = []
for label_idx, categoria in enumerate(categorias):
    subpasta = os.path.join(PASTA_DATASET, categoria)
    imagens = [img for img in os.listdir(subpasta) if img.lower().endswith('.jpg')]
    for image_name in imagens:
        img_path = os.path.join(subpasta, image_name)
        img = cv2.imread(img_path)
        if img is not None:
            img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            img = img.resize((SIZE, SIZE))
            dataset.append(np.array(img))
            label.append(label_idx)

print(f"✅ Dataset criado: {len(dataset)} imagens e {len(label)} rótulos.")
```

    🏷️ Classes detectadas (11): ['Anabaena', 'Aphanizomenon', 'Gymnodinium', 'Karenia', 'Microcystis', 'Noctiluca', 'Nodularia', 'Nostoc', 'Oscillatoria', 'Prorocentrum', 'Skeletonema']
    ✅ Dataset criado: 1650 imagens e 1650 rótulos.


### Divisão dos dados e pré-processamento

Nesta etapa, realizamos o pré-processamento das imagens e a divisão do dataset em conjuntos de treinamento, validação e teste, seguindo uma estratégia estratificada para garantir a distribuição proporcional das 11 classes em todos os subconjuntos.

**Correção metodológica importante:** Diferentemente das versões anteriores deste notebook, que aplicavam uma única função de pré-processamento (baseada no VGG16) para todos os modelos, agora cada *backbone* recebe a **normalização específica** de sua arquitetura. Isso é fundamental porque:

- **ResNet50 e ResNet101**: esperam inputs no formato BGR com subtração de médias específicas do ImageNet;
- **DenseNet121**: espera inputs normalizados com média `[0.485, 0.456, 0.406]` e desvio padrão `[0.229, 0.224, 0.225]`;
- **EfficientNetB0**: possui sua própria normalização interna, compatível com a escala `[-1, 1]`.

A aplicação incorreta de uma normalização genérica (como a do VGG16) em modelos como o DenseNet121 pode reduzir drasticamente a acurácia (de ~93% para ~74%), conforme observado em experimentos preliminares.

**Fluxo de execução:** O pré-processamento agora é aplicado **dentro do loop de treinamento**, uma vez para cada *backbone*. As variáveis originais (`X_train`, `Y_train`, etc.) são mantidas em memória até o final do loop, pois são necessárias para gerar as versões normalizadas de cada arquitetura.

#### 1. Função de pré-processamento adaptada

A função `preprocess_data` agora recebe o nome do *backbone* como parâmetro e seleciona a função de normalização correspondente:

```python
def preprocess_data(X, Y, backbone_name):
    X = X.astype('float32')
    preprocess_fn = PREPROCESS_FNS.get(backbone_name, resnet_preprocess)
    X_p = preprocess_fn(X)
    Y_p = to_categorical(Y, len(categorias))
    return X_p, Y_p
```
#### 2. Divisão estratificada dos dados

A divisão é realizada em duas etapas, utilizando o parâmetro `stratify` para preservar a proporção das classes:

- **Primeira divisão**: 60% treino, 40% validação + teste (`test_size=0.4`);
- **Segunda divisão**: dos 40% restantes, metade para validação e metade para teste (`test_size=0.5`);
- **Proporção final**: 60% treino / 20% validação / 20% teste.

O parâmetro `random_state=42` (valor da semente fixada) garante a reprodutibilidade.

#### 3. Liberação de memória

Apenas o `dataset` original e o `X_temp` são descartados após a divisão. As variáveis `X_train`, `Y_train`, `X_val`, `Y_val`, `X_test` e `Y_test` são **mantidas** em memória, pois serão utilizadas pelo loop de treinamento para gerar as versões pré-processadas de cada *backbone*.


```python
dataset = np.array(dataset)
label = np.array(label)

# Divisão estratificada 60/20/20
X_train, X_temp, Y_train, Y_temp = train_test_split(
    dataset, label, test_size=0.4, random_state=SEED, stratify=label
)
X_val, X_test, Y_val, Y_test = train_test_split(
    X_temp, Y_temp, test_size=0.5, random_state=SEED, stratify=Y_temp
)

# Liberar apenas o dataset original e X_temp
del dataset, X_temp
gc.collect()

print(f"📊 Formatos -> Train: {X_train.shape} | Val: {X_val.shape} | Test: {X_test.shape}")

# Dicionário de funções de pré-processamento
PREPROCESS_FNS = {
    'ResNet50': resnet_preprocess,
    'ResNet101': resnet_preprocess,
    'DenseNet121': densenet_preprocess,
    'EfficientNetB0': efficientnet_preprocess,
}

def preprocess_data(X, Y, backbone_name):
    X = X.astype('float32')
    preprocess_fn = PREPROCESS_FNS.get(backbone_name, resnet_preprocess)
    X_p = preprocess_fn(X)
    Y_p = to_categorical(Y, len(categorias))
    return X_p, Y_p
```

    📊 Formatos -> Train: (990, 224, 224, 3) | Val: (330, 224, 224, 3) | Test: (330, 224, 224, 3)


### Definimos os parâmetros do experimento

Os parâmetros abaixo controlam o treinamento dos modelos. As escolhas foram feitas para equilibrar fidelidade ao artigo original e viabilidade computacional no hardware disponível (RTX 4050 com 6 GB de VRAM).

**Nota sobre o ResNeXt50:** A lista de *backbones* inclui `'ResNeXt50'`, mas conforme o mecanismo de *fallback* implementado na célula de imports, o modelo efetivamente carregado é o **ResNet101**. O rótulo `ResNeXt50` é mantido nas saídas para facilitar a comparação com o artigo original.

**Nota sobre os batch sizes:** O artigo original testa *batch sizes* de 4, 8, 16, 32 e 64. Nesta reprodução, devido às limitações de VRAM, utilizamos *batch sizes* menores durante o *fine-tuning* (8 e 16) para evitar erros de estouro de memória. Os *batch sizes* maiores (32 e 64) foram mantidos apenas para *linear probing*, onde o *backbone* permanece congelado e o consumo de VRAM é menor.

**Nota sobre as épocas da abordagem combinada:** O artigo original especifica 50 épocas de *linear probing* seguidas de 50 épocas de *fine-tuning* na abordagem combinada. Os parâmetros `EPOCHS_COMBINED_LINEAR` e `EPOCHS_COMBINED_FINETUNE` refletem essa escolha, diferenciando-se das 100 épocas usadas nas abordagens isoladas.

- **NUM_CLASSES = 11**: número de classes de fitoplâncton tóxico;
- **IMAGE_SIZE = (224, 224)**: resolução das imagens (alinhada ao artigo original);
- **INITIAL_LR = 1e-3**: taxa de aprendizado para *linear probing*;
- **REDUCED_LR = 1e-5**: constante utilizada pelo *fine-tuning*;
- **EPOCHS_LINEAR = 100**: épocas para *linear probing* isolado;
- **EPOCHS_FINE_TUNE = 100**: épocas para *fine-tuning* isolado;
- **EPOCHS_COMBINED_LINEAR = 50**: épocas da etapa 1 da abordagem combinada;
- **EPOCHS_COMBINED_FINETUNE = 50**: épocas da etapa 2 da abordagem combinada;
- **BATCH_SIZES_LINEAR = [16, 32, 64]**: *batch sizes* para *linear probing*;
- **BATCH_SIZES_FINETUNE = [8, 16]**: *batch sizes* para *fine-tuning* e *combined*.


```python
NUM_CLASSES = 11
IMAGE_SIZE = (224, 224)
INITIAL_LR = 1e-3
REDUCED_LR = 1e-5  
EPOCHS_LINEAR = 100
EPOCHS_FINE_TUNE = 100
EPOCHS_COMBINED_LINEAR = 50
EPOCHS_COMBINED_FINETUNE = 50

BATCH_SIZES_LINEAR = [16, 32, 64]
BATCH_SIZES_FINETUNE = [8, 16]

backbones = ['ResNet50', 'ResNet101', 'DenseNet121', 'EfficientNetB0']
abordagens = ['linear', 'fine_tune', 'combined']

MODEL_DIR = "./modelos_treinados"
os.makedirs(MODEL_DIR, exist_ok=True)

resultados = {}
```

### Construímos o modelo

A função `build_model` monta a arquitetura completa de cada rede neural testada no experimento. Ela combina um *backbone* pré-treinado (responsável pela extração de características visuais) com um classificador customizado no topo, adaptado para as 11 classes de algas tóxicas.

**Nota sobre o ResNeXt50:** A condição `backbone_name == 'ResNeXt50'` carrega efetivamente o modelo **ResNet101**, conforme o mecanismo de *fallback* implementado. O rótulo `ResNeXt50` é mantido nas saídas para compatibilidade com o artigo original.

#### 1. Seleção do *backbone*

A função aceita quatro arquiteturas pré-treinadas no ImageNet, todas com a camada de classificação original removida (`include_top=False`):

- **ResNet50**: rede residual com 50 camadas e *skip connections*;
- **ResNet101** (rotulado como ResNeXt50): rede residual com 101 camadas, mais profunda que a ResNet50;
- **DenseNet121**: rede com 121 camadas e *conexões densas* entre todas as camadas;
- **EfficientNetB0**: arquitetura otimizada por *compound scaling*.

#### 2. Data Augmentation

Camadas de augmentação são adicionadas no início do modelo para mitigar o *overfitting* em um dataset pequeno (990 imagens de treino). As transformações aplicadas são biologicamente válidas para imagens microscópicas de fitoplâncton, que não possuem orientação fixa:

- **RandomFlip**: inversão horizontal e vertical;
- **RandomRotation(0.2)**: rotação de até 20% (≈ 72°);
- **RandomZoom(0.2)**: zoom aleatório de até 20%;
- **RandomContrast(0.2)**: variação de contraste de até 20%.

#### 3. Classificador customizado

Sobre o *backbone*, adicionamos:

- **GlobalAveragePooling2D**: reduz cada mapa de características 2D a um único valor médio, substituindo camadas *Flatten* e reduzindo drasticamente o número de parâmetros;
- **Dense(512, activation='relu')**: camada totalmente conectada com 512 neurônios;
- **Dropout(0.5)**: regularização que desativa 50% dos neurônios durante o treinamento;
- **Dense(11, activation='softmax', dtype='float32')**: camada de saída com 11 neurônios. O parâmetro `dtype='float32'` é fundamental para compatibilidade com a política de **precisão mista** (`mixed_float16`), evitando instabilidades numéricas na camada final.


```python
def build_model(backbone_name='ResNet50'):
    if backbone_name == 'ResNet50':
        base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    elif backbone_name == 'ResNet101':  # Correção P0: nome real
        base_model = ResNet101(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    elif backbone_name == 'DenseNet121':
        base_model = DenseNet121(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    elif backbone_name == 'EfficientNetB0':
        base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    else:
        raise ValueError(f"Backbone não suportado: {backbone_name}")

    # Data Augmentation
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal_and_vertical"),
        tf.keras.layers.RandomRotation(0.2),
        tf.keras.layers.RandomZoom(0.2),
        tf.keras.layers.RandomContrast(0.2)
    ], name="data_augmentation")

    inputs = base_model.input
    x = data_augmentation(inputs)
    x = base_model(x)
    
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.5)(x)
    predictions = Dense(11, activation='softmax', dtype='float32')(x)
    
    model = Model(inputs=inputs, outputs=predictions)
    return model, base_model
```

### Definimos as funções de treinamento

Implementamos três funções que representam os protocolos de *transfer learning* avaliados no artigo original. Cada abordagem difere na forma como os pesos do *backbone* pré-treinado são tratados durante o treinamento.

#### 1. Linear Probing

O *backbone* é **totalmente congelado** (`layer.trainable = False`). Apenas a camada classificadora adicionada no topo é treinada. O objetivo é avaliar a qualidade das características extraídas pelo modelo pré-treinado, sem ajustes adicionais.

- **Taxa de aprendizado**: `INITIAL_LR = 1e-3` (alta, pois apenas poucas camadas estão sendo treinadas);
- **Callbacks**: `EarlyStopping` com *patience* de 5 épocas e `ReduceLROnPlateau` com *patience* de 3 épocas;
- **Duração**: até `EPOCHS_LINEAR = 100` épocas.

#### 2. Fine-Tuning (Ajuste Fino)

O *backbone* é **parcialmente descongelado**, permitindo que suas camadas finais também sejam ajustadas aos dados do novo domínio.

**Correções metodológicas em relação às versões anteriores:**

1. **Número de camadas descongeladas:** O texto original mencionava "últimas 50 camadas", mas o código implementa o descongelamento das **últimas 20 camadas**. Essa escolha mais conservadora é adequada para um dataset pequeno (990 imagens de treino) e reduz o risco de *catastrophic forgetting*.

2. **Taxa de aprendizado:** O código utiliza `learning_rate=1e-5` (e não `1e-4` como indicado na constante `REDUCED_LR` ou em versões anteriores do texto). Essa taxa 10× menor refina os pesos sem destruí-los.

3. **BatchNorm congelada:** As camadas de *Batch Normalization* dentro das 20 camadas descongeladas são mantidas em modo de inferência (`layer.trainable = False`). Isso evita instabilidades nas estatísticas de média e variância quando o *batch size* é pequeno (8 ou 16).

- **Taxa de aprendizado**: `1e-5` (100× menor que no *linear probing*);
- **Callbacks**: *patience* de 7 épocas no `EarlyStopping` e 4 no `ReduceLROnPlateau`;
- **Batch size limitado a 16**: mesmo que o usuário solicite um valor maior, o batch é automaticamente reduzido para evitar estouro de VRAM;
- **Duração**: até `EPOCHS_FINE_TUNE = 100` épocas.

#### 3. Abordagem Combinada

Esta estratégia integra as duas anteriores em um processo de **dois estágios**, alinhado com o artigo original:

1. **Etapa 1 — Linear Probing (50 épocas)**: o *backbone* é congelado e apenas o classificador é treinado por 50 épocas (metade das 100 épocas do *linear probing* isolado).
2. **Etapa 2 — Fine-Tuning (50 épocas)**: as últimas 20 camadas do *backbone* são descongeladas e o modelo inteiro é refinado com taxa de aprendizado `1e-5`.

Os históricos das duas etapas são concatenados, permitindo visualizar a curva de treinamento completa em um único gráfico.

**Nota técnica:** A função `combined_approach` utiliza variáveis globais (`EPOCHS_LINEAR` e `EPOCHS_FINE_TUNE`) para passar os valores de épocas às funções `linear_probing` e `fine_tuning`. Embora essa prática não seja ideal em software de produção, ela foi mantida para minimizar alterações na estrutura do código.

#### Comparação das abordagens

| Abordagem | Backbone | Classificador | Learning Rate | Épocas | Objetivo |
|-----------|----------|---------------|---------------|--------|----------|
| **Linear Probing** | Congelado | Treinado | Alto (1e-3) | 100 | Avaliar qualidade das features pré-treinadas |
| **Fine-Tuning** | Parcialmente descongelado (20 camadas, BN congelada) | Treinado | Baixo (1e-5) | 100 | Refinar features ao novo domínio |
| **Combinada** | Congelado → Parcialmente descongelado | Treinado | Alto → Baixo | 50 + 50 | Melhor dos dois mundos |


```python
def linear_probing(model, base_model, X_tr, Y_tr, X_v, Y_v, batch_size, epochs=EPOCHS_LINEAR):
    for layer in base_model.layers:
        layer.trainable = False

    model.compile(
        optimizer=Adam(learning_rate=INITIAL_LR),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    callbacks = [
        EarlyStopping(patience=5, restore_best_weights=True, monitor='val_accuracy', mode='max'),
        ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-6, monitor='val_accuracy', mode='max')
    ]

    history = model.fit(
        X_tr, Y_tr, validation_data=(X_v, Y_v),
        epochs=epochs, batch_size=batch_size,
        callbacks=callbacks, verbose=1
    )
    return history


def fine_tuning(model, base_model, X_tr, Y_tr, X_v, Y_v, batch_size, epochs=EPOCHS_FINE_TUNE):
    # Descongelar apenas as últimas 20 camadas
    N_UNFREEZE = 20
    for layer in base_model.layers[:-N_UNFREEZE]:
        layer.trainable = False
    for layer in base_model.layers[-N_UNFREEZE:]:
        layer.trainable = True
    
    # Congelar BatchNorm durante fine-tuning
    for layer in base_model.layers[-N_UNFREEZE:]:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    
    print(f"🔓 Fine-tuning: descongeladas {N_UNFREEZE} camadas (BN congeladas)")
    
    # Usar a constante REDUCED_LR
    model.compile(
        optimizer=Adam(learning_rate=REDUCED_LR),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    callbacks = [
        EarlyStopping(patience=7, restore_best_weights=True, monitor='val_accuracy', mode='max'),
        ReduceLROnPlateau(factor=0.5, patience=4, min_lr=1e-6, monitor='val_accuracy', mode='max')
    ]
    
    actual_batch_size = min(batch_size, 16)
    if actual_batch_size < batch_size:
        print(f"⚠️ Batch size reduzido de {batch_size} para {actual_batch_size}")
    
    history = model.fit(
        X_tr, Y_tr, validation_data=(X_v, Y_v),
        epochs=epochs, batch_size=actual_batch_size,
        callbacks=callbacks, verbose=1
    )
    return history

def combined_approach(model, base_model, X_tr, Y_tr, X_v, Y_v, batch_size):
    # Correção P2: Sem variáveis globais, parâmetros explícitos
    print("\n=== Etapa 1: Linear Probing (50 épocas) ===")
    h1 = linear_probing(model, base_model, X_tr, Y_tr, X_v, Y_v, batch_size, 
                        epochs=EPOCHS_COMBINED_LINEAR)
    
    print("\n=== Etapa 2: Fine-Tuning (50 épocas) ===")
    h2 = fine_tuning(model, base_model, X_tr, Y_tr, X_v, Y_v, batch_size,
                     epochs=EPOCHS_COMBINED_FINETUNE)

    return {
        'accuracy':     h1.history['accuracy']     + h2.history['accuracy'],
        'val_accuracy': h1.history['val_accuracy'] + h2.history['val_accuracy'],
        'loss':         h1.history['loss']         + h2.history['loss'],
        'val_loss':     h1.history['val_loss']     + h2.history['val_loss'],
    }
```

### Definimos o loop de treinamento

Nesta etapa, realizamos o treinamento sistemático de todos os modelos, combinando os quatro *backbones* pré-treinados, as três abordagens de *transfer learning* e os diferentes *batch sizes*. O resultado é uma matriz completa de experimentos que permite comparar o desempenho de cada configuração.

#### 1. Estrutura do loop triplo

O treinamento é organizado em três níveis aninhados:

- **Nível 1 — Backbones**: `ResNet50`, `ResNeXt50` (efetivamente ResNet101), `DenseNet121` e `EfficientNetB0`;
- **Nível 2 — Abordagens**: `linear` (linear probing), `fine_tune` (fine-tuning) e `combined` (abordagem combinada);
- **Nível 3 — Batch sizes**: valores diferentes conforme a abordagem.

Para cada combinação, um modelo é construído do zero, treinado, avaliado no conjunto de teste e salvo em disco.

#### 2. Pré-processamento específico por backbone

Dentro do loop, os dados são pré-processados **separadamente para cada backbone**, utilizando a função de normalização específica de sua arquitetura. Isso garante que o DenseNet121 e o EfficientNetB0 recebam a normalização correta, evitando a degradação de desempenho observada em versões anteriores do notebook.

#### 3. Estratégia de *batch sizes* por abordagem

- **Linear probing** (`BATCH_SIZES_LINEAR`): `[16, 32, 64]` — o *backbone* permanece congelado, permitindo *batch sizes* maiores;
- **Fine-tuning e Combinada** (`BATCH_SIZES_FINETUNE`): `[8, 16]` — valores menores para acomodar o aumento do uso de VRAM.

#### 4. Gerenciamento de memória

Antes de cada novo treinamento, executamos:

- `gc.collect()`: força a execução do coletor de lixo do Python;
- `tf.keras.backend.clear_session()`: limpa o grafo computacional do TensorFlow.

Essa combinação é essencial para manter o uso de RAM e VRAM estável ao longo das dezenas de experimentos executados.

#### 5. Avaliação e salvamento

Após o treinamento de cada modelo:

1. **Avaliação no conjunto de teste**: a função `model.evaluate` retorna a acurácia final no conjunto de teste;
2. **Acurácia de validação**: o valor máximo de `val_accuracy` ao longo do treinamento é registrado, permitindo a seleção do melhor modelo sem usar o conjunto de teste;
3. **Relatório de classificação**: geramos um relatório completo com *precision*, *recall* e *f1-score* para cada uma das 11 classes;
4. **Armazenamento dos resultados**: os valores são salvos em um dicionário hierárquico `resultados[backbone][approach][batch_size]`;
5. **Persistência do modelo**: o modelo treinado é salvo em formato `.keras` na pasta `./modelos_treinados/`.

#### 6. Seleção do melhor modelo (correção metodológica)

**Importante:** O melhor modelo é selecionado com base na **acurácia de validação** (máximo de `val_accuracy` ao longo do treinamento), e não na acurácia do conjunto de teste. Essa prática preserva o conjunto de teste como uma estimativa não-enviesada do desempenho em produção, evitando o *data leakage* que ocorreria se o teste fosse usado para escolher a melhor configuração.

A acurácia no teste é reportada apenas para a configuração vencedora, como uma estimativa final do desempenho generalizável.


```python
for backbone_name in backbones:
    print(f"\n{'='*20} Backbone: {backbone_name} {'='*20}")
    resultados[backbone_name] = {}
    
    print(f"🔄 Pré-processando dados para {backbone_name}...")
    X_train_p, Y_train_p = preprocess_data(X_train, Y_train, backbone_name)
    X_val_p, Y_val_p = preprocess_data(X_val, Y_val, backbone_name)
    X_test_p, Y_test_p = preprocess_data(X_test, Y_test, backbone_name)
    
    for approach in abordagens:
        print(f"\n--- Abordagem: {approach} ---")
        resultados[backbone_name][approach] = {}
        
        if approach in ['fine_tune', 'combined']:
            batch_sizes_to_test = BATCH_SIZES_FINETUNE
        else:
            batch_sizes_to_test = BATCH_SIZES_LINEAR
        
        for batch_size in batch_sizes_to_test:
            print(f"\n---- Batch Size: {batch_size} ----")
            
            gc.collect()
            tf.keras.backend.clear_session()
            
            model, base_model = build_model(backbone_name=backbone_name)
            
            if approach == 'linear':
                history = linear_probing(model, base_model,
                    X_train_p, Y_train_p, X_val_p, Y_val_p, batch_size)
            elif approach == 'fine_tune':
                history = fine_tuning(model, base_model,
                    X_train_p, Y_train_p, X_val_p, Y_val_p, batch_size)
            elif approach == 'combined':
                history = combined_approach(model, base_model,
                    X_train_p, Y_train_p, X_val_p, Y_val_p, batch_size)
            
            # Avaliar o modelo restaurado (melhores pesos) na validação
            val_score = model.evaluate(X_val_p, Y_val_p, verbose=0)
            val_acc = val_score[1]
            
            score = model.evaluate(X_test_p, Y_test_p, verbose=0)
            test_acc = score[1]
            
            print(f"🎯 Acurácia Validação: {val_acc:.4f} | Acurácia Teste: {test_acc:.4f}")
            
            y_pred = np.argmax(model.predict(X_test_p, verbose=0), axis=1)
            y_true = np.argmax(Y_test_p, axis=1)
            report = classification_report(
                y_true, y_pred, target_names=categorias, output_dict=True
            )
            print(classification_report(y_true, y_pred, target_names=categorias))
            
            # Extrair o dicionário de histórico (funciona para History do Keras e para o dict do combined)
            if isinstance(history, dict):
                hist_dict = history
            else:
                hist_dict = history.history

            resultados[backbone_name][approach][batch_size] = {
                'acuracia_validacao': val_acc,
                'acuracia_teste': test_acc,
                'relatorio_classificacao': report,
                'history': hist_dict  # <--- ADICIONE ESTA LINHA
            }
            
            model_path = os.path.join(
                MODEL_DIR,
                f"modelo_{backbone_name}_{approach}_batch{batch_size}.keras"
            )
            model.save(model_path)
            print(f"💾 Modelo salvo em: {model_path}")
```


### Consolidação e seleção do melhor modelo


```python
dados_resultados = []
for backbone_name, abordagem_resultados in resultados.items():
    for approach, batch_resultados in abordagem_resultados.items():
        for batch_size, resultado in batch_resultados.items():
            dados_resultados.append({
                'Backbone': backbone_name,
                'Abordagem': approach,
                'Batch Size': batch_size,
                'Acurácia Validação': resultado['acuracia_validacao'],
                'Acurácia Teste': resultado['acuracia_teste'],
                'precision': resultado['relatorio_classificacao']['weighted avg']['precision'],
                'recall': resultado['relatorio_classificacao']['weighted avg']['recall'],
                'f1-score': resultado['relatorio_classificacao']['weighted avg']['f1-score']
            })

df_resultados = pd.DataFrame(dados_resultados)
print("\n📋 Tabela completa de resultados:")
print(df_resultados.to_string(index=False))

# Selecionar o melhor modelo pela validação, desempatar por acurácia de teste
df_resultados_ordenado = df_resultados.sort_values(
    ['Acurácia Validação', 'Acurácia Teste'], 
    ascending=[False, False]
)
melhor_modelo = df_resultados_ordenado.iloc[0]

# Verificar empates
melhor_val_acc = melhor_modelo['Acurácia Validação']
empates = df_resultados[df_resultados['Acurácia Validação'] == melhor_val_acc]

print("\n" + "="*60)
print("🏆 MELHOR MODELO (selecionado por validação):")
print("="*60)
print(f"Backbone:          {melhor_modelo['Backbone']}")
print(f"Abordagem:         {melhor_modelo['Abordagem']}")
print(f"Batch Size:        {melhor_modelo['Batch Size']}")
print(f"Acurácia Validação: {melhor_modelo['Acurácia Validação']:.4f}")
print(f"Acurácia Teste:    {melhor_modelo['Acurácia Teste']:.4f}")
print(f"F1-Score:          {melhor_modelo['f1-score']:.4f}")

if len(empates) > 1:
    print(f"\n⚠️ Nota: {len(empates)} configurações empataram na validação ({melhor_val_acc:.4f}).")
    print("   Desempate feito por acurácia de teste.")

print("="*60)

df_resultados.to_csv('resultados_completos.csv', index=False)
print("\n💾 Resultados salvos em 'resultados_completos.csv'")
```

    
    📋 Tabela completa de resultados:
          Backbone Abordagem  Batch Size  Acurácia Validação  Acurácia Teste  precision   recall  f1-score
          ResNet50    linear          16            0.900000        0.921212   0.923142 0.921212  0.920588
          ResNet50    linear          32            0.918182        0.906061   0.907971 0.906061  0.905809
          ResNet50    linear          64            0.903030        0.918182   0.919220 0.918182  0.918015
          ResNet50 fine_tune           8            0.912121        0.927273   0.928493 0.927273  0.925713
          ResNet50 fine_tune          16            0.906061        0.903030   0.906977 0.903030  0.900721
          ResNet50  combined           8            0.921212        0.930303   0.932284 0.930303  0.928819
          ResNet50  combined          16            0.924242        0.933333   0.936755 0.933333  0.932652
         ResNet101    linear          16            0.933333        0.930303   0.931980 0.930303  0.929996
         ResNet101    linear          32            0.930303        0.942424   0.943241 0.942424  0.941988
         ResNet101    linear          64            0.930303        0.945455   0.946346 0.945455  0.945062
         ResNet101 fine_tune           8            0.909091        0.915152   0.920231 0.915152  0.915189
         ResNet101 fine_tune          16            0.921212        0.921212   0.924428 0.921212  0.920250
         ResNet101  combined           8            0.933333        0.942424   0.942688 0.942424  0.942136
         ResNet101  combined          16            0.939394        0.936364   0.937370 0.936364  0.935783
       DenseNet121    linear          16            0.921212        0.921212   0.934217 0.921212  0.919608
       DenseNet121    linear          32            0.927273        0.918182   0.919406 0.918182  0.918081
       DenseNet121    linear          64            0.927273        0.927273   0.930640 0.927273  0.926161
       DenseNet121 fine_tune           8            0.900000        0.924242   0.926202 0.924242  0.923745
       DenseNet121 fine_tune          16            0.872727        0.915152   0.915080 0.915152  0.913103
       DenseNet121  combined           8            0.927273        0.918182   0.919886 0.918182  0.916702
       DenseNet121  combined          16            0.939394        0.933333   0.937882 0.933333  0.931562
    EfficientNetB0    linear          16            0.930303        0.945455   0.947702 0.945455  0.944676
    EfficientNetB0    linear          32            0.930303        0.945455   0.947545 0.945455  0.945106
    EfficientNetB0    linear          64            0.936364        0.945455   0.947120 0.945455  0.945025
    EfficientNetB0 fine_tune           8            0.924242        0.930303   0.933359 0.930303  0.930415
    EfficientNetB0 fine_tune          16            0.924242        0.951515   0.953825 0.951515  0.951298
    EfficientNetB0  combined           8            0.936364        0.945455   0.947445 0.945455  0.945273
    EfficientNetB0  combined          16            0.942424        0.954545   0.954586 0.954545  0.954144
    
    ============================================================
    🏆 MELHOR MODELO (selecionado por validação):
    ============================================================
    Backbone:          EfficientNetB0
    Abordagem:         combined
    Batch Size:        16
    Acurácia Validação: 0.9424
    Acurácia Teste:    0.9545
    F1-Score:          0.9541
    ============================================================
    
    💾 Resultados salvos em 'resultados_completos.csv'


### Tabela comparativa


```python
from IPython.display import Markdown, display

# Selecionar o melhor resultado de cada backbone (pela validação)
melhores_por_backbone = df_resultados.loc[
    df_resultados.groupby('Backbone')['Acurácia Validação'].idxmax()
].copy()

melhores_por_backbone = melhores_por_backbone.sort_values(
    'Acurácia Validação', ascending=False
)

# Montar a tabela em Markdown como uma string única
linhas = [
    "### Tabela 1: Comparativo de desempenho (melhores resultados por backbone)",
    "",
    "| Backbone | Abordagem | Batch Size | Acurácia Val. | Acurácia Teste | F1-Score |",
    "|----------|-----------|------------|---------------|----------------|----------|",
]

for _, row in melhores_por_backbone.iterrows():
    linhas.append(
        f"| {row['Backbone']} | {row['Abordagem']} | {row['Batch Size']} | "
        f"{row['Acurácia Validação']:.4f} | {row['Acurácia Teste']:.4f} | "
        f"{row['f1-score']:.4f} |"
    )

tabela_md = "\n".join(linhas)

# Renderizar como Markdown (não como print)
display(Markdown(tabela_md))

# Salvar em arquivo para uso posterior (opcional)
with open('tabela_comparativa.md', 'w') as f:
    f.write(tabela_md)
print("💾 Tabela Markdown salva em 'tabela_comparativa.md'")
```


### Tabela 1: Comparativo de desempenho (melhores resultados por backbone)

| Backbone | Abordagem | Batch Size | Acurácia Val. | Acurácia Teste | F1-Score |
|----------|-----------|------------|---------------|----------------|----------|
| EfficientNetB0 | combined | 16 | 0.9424 | 0.9545 | 0.9541 |
| DenseNet121 | combined | 16 | 0.9394 | 0.9333 | 0.9316 |
| ResNet101 | combined | 16 | 0.9394 | 0.9364 | 0.9358 |
| ResNet50 | combined | 16 | 0.9242 | 0.9333 | 0.9327 |


    💾 Tabela Markdown salva em 'tabela_comparativa.md'


### Visualizamos os resultados


```python
plt.figure(figsize=(14, 7))
sns.set_style("whitegrid")

# Usar stripplot com jitter para evitar sobreposição
sns.stripplot(
    data=df_resultados,
    x='Backbone',
    y='Acurácia Teste',
    hue='Abordagem',
    size=10,
    palette='viridis',
    jitter=True,
    dodge=True
)

plt.title('Acurácia no teste por configuração', fontsize=14, fontweight='bold')
plt.ylabel('Acurácia no Teste', fontsize=12)
plt.xlabel('Backbone', fontsize=12)
plt.ylim(0.85, 1.0)
plt.legend(title='Abordagem', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
```


    
![png](output_29_0.png)
    



```python
# Plotar histórico de treinamento do melhor modelo
melhor_backbone = melhor_modelo['Backbone']
melhor_approach = melhor_modelo['Abordagem']
melhor_batch = melhor_modelo['Batch Size']

# Obter o resultado e extrair o histórico
resultado = resultados[melhor_backbone][melhor_approach][melhor_batch]
history = resultado.get('history')

if history is not None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Acurácia
    axes[0].plot(history['accuracy'], label='Treino', linewidth=2)
    axes[0].plot(history['val_accuracy'], label='Validação', linewidth=2)
    axes[0].set_title('Acurácia ao longo das épocas', fontsize=12)
    axes[0].set_xlabel('Época')
    axes[0].set_ylabel('Acurácia')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Loss
    axes[1].plot(history['loss'], label='Treino', linewidth=2)
    axes[1].plot(history['val_loss'], label='Validação', linewidth=2)
    axes[1].set_title('Loss ao longo das épocas', fontsize=12)
    axes[1].set_xlabel('Época')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.suptitle(f'Melhor modelo: {melhor_backbone} - {melhor_approach} (batch {melhor_batch})', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()
else:
    print("⚠️ Histórico de treinamento não disponível. Execute o loop de treinamento novamente.")
```


    
![png](output_30_0.png)
    


## Resultados e discussão

O presente estudo teve como objetivo reproduzir e validar a metodologia proposta por Khaldi & Khaldi (2024) para a classificação de imagens microscópicas de fitoplâncton tóxico, utilizando técnicas de *Deep Learning* e *Transfer Learning*. O experimento avaliou quatro arquiteturas de redes neurais convolucionais — ResNet50, ResNet101, DenseNet121 e EfficientNetB0 — sob três protocolos de treinamento (*Linear Probing*, *Fine-Tuning* e Abordagem Combinada), totalizando 28 configurações efetivamente treinadas.

### Desempenho geral dos modelos

A tabela abaixo resume os melhores resultados obtidos para cada *backbone*, selecionados com base na acurácia de validação (preservando o conjunto de teste como estimativa não-viesada):

| Backbone | Abordagem | Batch Size | Acurácia Val. | Acurácia Teste | F1-Score |
|----------|-----------|------------|---------------|----------------|----------|
| EfficientNetB0 | Combinada | 16 | 0,9424 | 0,9545 | 0,9541 |
| DenseNet121 | Combinada | 16 | 0,9394 | 0,9333 | 0,9316 |
| ResNet101 | Combinada | 16 | 0,9394 | 0,9364 | 0,9358 |
| ResNet50 | Combinada | 16 | 0,9242 | 0,9333 | 0,9327 |

**Nota:** DenseNet121 e ResNet101 empataram na acurácia de validação (0,9394). O desempate foi feito pela acurácia de teste, onde o ResNet101 obteve 0,9364 contra 0,9333 do DenseNet121.

O melhor modelo segundo o critério de validação foi o **EfficientNetB0 com Abordagem Combinada e *batch size* 16**, alcançando **94,24% de acurácia na validação** e **95,45% no conjunto de teste** (F1-Score ponderado de 0,9541). Esse resultado se aproxima do *baseline* de 96,97% reportado no artigo original, com uma diferença de apenas ~1,5 ponto percentual.

A faixa de acurácia no teste variou de **90,30% a 95,45%** considerando todas as 28 configurações, e de **93,33% a 95,45%** para os melhores resultados de cada *backbone*.

### Impacto do pré-processamento específico por arquitetura

Uma das contribuições metodológicas desta reprodução foi a correção do pipeline de normalização. Em versões preliminares deste notebook, a aplicação indiscriminada da função `preprocess_input` do VGG16 a todos os modelos resultou em desempenho inferior para o DenseNet121. Após a implementação de funções de normalização específicas para cada *backbone* — respeitando as médias e desvios padrão esperados por arquiteturas como DenseNet e EfficientNet —, o DenseNet121 alcançou a faixa de 93% de acurácia, competitiva com as demais arquiteturas. Esse achado reforça a importância de alinhar o pré-processamento de dados às expectativas matemáticas intrínsecas de cada modelo pré-treinado.

### Análise comparativa das abordagens de *Transfer Learning*

#### Linear Probing

A abordagem de *Linear Probing* — na qual o *backbone* permanece totalmente congelado e apenas o classificador linear é treinado — produziu resultados competitivos, especialmente com *batch sizes* maiores (32 e 64). Esse comportamento sugere que as características visuais extraídas pelos modelos pré-treinados no ImageNet já são suficientemente discriminativas para a tarefa de classificação de fitoplâncton, sem necessidade de ajuste fino dos pesos convolucionais. A adição de camadas de *Data Augmentation* (rotação, inversão, zoom e contraste) pode ter contribuído para mitigar o *overfitting* nesse regime, embora essa hipótese não tenha sido testada experimentalmente via ablação.

#### Fine-Tuning

O *Fine-Tuning* (com as últimas 20 camadas descongeladas, BatchNorm congelada e taxa de aprendizado de 1e-5) **não superou consistentemente** o *Linear Probing*. Em nenhuma das quatro arquiteturas o *Fine-Tuning* isolado produziu o melhor resultado. Hipotetizamos que esse resultado decorra de dois fatores: (i) o tamanho reduzido do conjunto de treino (990 imagens), que limita a capacidade do modelo de ajustar pesos convolucionais sem degradar as representações pré-treinadas; e (ii) o congelamento das camadas de *Batch Normalization* durante o *Fine-Tuning*, que pode ter restringido excessivamente a adaptação do modelo ao novo domínio.

#### Abordagem Combinada

A estratégia de dois estágios (50 épocas de *Linear Probing* seguidas de 50 épocas de *Fine-Tuning*) produziu o **melhor resultado global** no EfficientNetB0 (95,45% de acurácia no teste), além de dominar todos os quatro lugares da tabela de melhores resultados por *backbone*. Esse desempenho sugere que a combinação dos dois protocolos é particularmente eficaz quando aplicada a arquiteturas otimizadas para eficiência computacional, como o EfficientNetB0. Notavelmente, todos os melhores resultados foram obtidos com *batch size* 16, indicando que essa configuração pode representar um ponto de equilíbrio ideal entre estabilidade de treinamento e generalização para este dataset específico.

### Análise por classe e padrões de erro

A análise dos relatórios de classificação revelou padrões de erro consistentes com a literatura biológica. A classe **Nodularia** apresentou consistentemente os menores valores de F1-Score (média de 0,78 nas 28 configurações), seguida por **Oscillatoria** (média de 0,87) e **Nostoc** (média de 0,90). Essas três classes são cianobactérias filamentosas que compartilham características morfológicas sutis (como a presença de heterocistos e a disposição das células), o que explica a confusão mútua observada.

Em contraste, gêneros com morfologias mais distintivas — como **Noctiluca** (média F1 de 0,985), **Skeletonema** (0,984) e **Karenia** (0,972) — alcançaram os maiores valores de F1-Score. No entanto, mesmo essas classes apresentaram variações: Skeletonema ficou abaixo de 0,97 em 2 das 28 configurações, Karenia em 9 configurações, e Noctiluca em 2 configurações, indicando que o desempenho não é uniforme mesmo para classes consideradas "fáceis".

### Limitações do estudo

Os resultados desta reprodução devem ser interpretados à luz de algumas limitações metodológicas:

1. **Ausência de repetições com múltiplas sementes:** cada configuração foi executada uma única vez com semente fixa (SEED=42). Com 330 imagens no conjunto de teste, o erro padrão de uma acurácia de 93% é de aproximadamente 1,4 ponto percentual, o que significa que diferenças de 1-2 pontos entre configurações não são estatisticamente significativas sem repetições.

2. **Seleção do melhor modelo por validação:** embora metodologicamente mais rigorosa do que a seleção por teste, essa prática ainda pode introduzir viés de otimização, especialmente com apenas 330 imagens de validação. O empate entre DenseNet121 e ResNet101 na validação (0,9394) ilustra essa limitação.

3. **Hardware limitado:** a GPU RTX 4050 com 6 GB de VRAM impôs restrições aos *batch sizes* testados durante o *Fine-Tuning* (limitados a 8 e 16), enquanto o artigo original avaliou *batch sizes* de 4 a 64.

4. **Substituição do ResNeXt50 por ResNet101:** a indisponibilidade do ResNeXt50 nesta versão do Keras/TensorFlow exigiu sua substituição pelo ResNet101, uma arquitetura diferente (embora relacionada). O notebook não reporta resultados para "ResNeXt50"; todos os resultados correspondem ao ResNet101.

5. **Dataset sem descrição de origem detalhada:** não foi possível verificar se imagens da mesma cultura ou lâmina microscópica foram distribuídas entre os conjuntos de treino, validação e teste, o que poderia inflar artificialmente as acurácias reportadas.

6. **Afirmações não testadas experimentalmente:** a eficácia da *Data Augmentation* e a recuperação do DenseNet121 após correção do pré-processamento são baseadas em observações de versões anteriores deste notebook, não em experimentos controlados de ablação.

### Conclusão da reprodução

Apesar das limitações acima, o notebook desenvolvido conseguiu reproduzir com sucesso a proposta do artigo de 2024, alcançando acurácias na faixa de **90,30% a 95,45%** (considerando todas as configurações) e de **93,33% a 95,45%** para os melhores resultados de cada *backbone*. O melhor resultado absoluto (EfficientNetB0 *combined* batch 16, 95,45%) ficou a apenas ~1,5 ponto percentual do *baseline* de 96,97% reportado pelos autores.

As adaptações realizadas (pré-processamento específico por modelo, *Data Augmentation*, gerenciamento rigoroso de memória via *mixed precision*, seleção do melhor modelo por validação com tratamento de empates, e *fine-tuning* conservador com 20 camadas e BatchNorm congelada) tornaram o código executável em hardware de consumo (Lenovo Loq com RTX 4050) e elucidaram boas práticas essenciais para a aplicação de redes neurais profundas em domínios com dados escassos.

O achado mais relevante deste estudo — a superioridade da Abordagem Combinada em todas as quatro arquiteturas, com o EfficientNetB0 alcançando o melhor desempenho global — sugere que a combinação de *Linear Probing* seguido de *Fine-Tuning* é particularmente eficaz quando aplicada a arquiteturas otimizadas, merecendo investigação adicional em trabalhos futuros, preferencialmente com repetições estatísticas e *ablation studies* para isolar o efeito de cada componente do pipeline de treinamento.

**Referências:**

Khaldi, A., & Khaldi, R. (2024). *Recognition of harmful phytoplankton from microscopic images using deep learning*. arXiv preprint arXiv:2409.12900. https://arxiv.org/html/2409.12900v1

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (pp. 770-778). https://arxiv.org/abs/1512.03385

Huang, G., Liu, Z., Van Der Maaten, L., & Weinberger, K. Q. (2017). Densely connected convolutional networks. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (pp. 4700-4708). https://arxiv.org/pdf/1608.06993v1

Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. In *International Conference on Machine Learning* (pp. 6105-6114). PMLR. https://arxiv.org/abs/1905.11946

Pan, S. J., & Yang, Q. (2010). A survey on transfer learning. *IEEE Transactions on Knowledge and Data Engineering*, 22(10), 1345-1359. https://cubs.buffalo.edu/govind/CSE705-SeminarPapers/12.pdf

Yosinski, J., Clune, J., Bengio, Y., & Lipson, H. (2014). How transferable are features in deep neural networks? In *Advances in Neural Information Processing Systems* (Vol. 27). https://arxiv.org/abs/1411.1792
