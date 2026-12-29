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

    
    ==================== Backbone: ResNet50 ====================
    🔄 Pré-processando dados para ResNet50...
    
    --- Abordagem: linear ---
    
    ---- Batch Size: 16 ----
    Epoch 1/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m19s[0m 213ms/step - accuracy: 0.6434 - loss: 1.3271 - val_accuracy: 0.8152 - val_loss: 0.5385 - learning_rate: 0.0010
    Epoch 2/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 42ms/step - accuracy: 0.8788 - loss: 0.3766 - val_accuracy: 0.8879 - val_loss: 0.4226 - learning_rate: 0.0010
    Epoch 3/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 41ms/step - accuracy: 0.9313 - loss: 0.2271 - val_accuracy: 0.8727 - val_loss: 0.4365 - learning_rate: 0.0010
    Epoch 4/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 41ms/step - accuracy: 0.9566 - loss: 0.1467 - val_accuracy: 0.8879 - val_loss: 0.4263 - learning_rate: 0.0010
    Epoch 5/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 41ms/step - accuracy: 0.9768 - loss: 0.0805 - val_accuracy: 0.8758 - val_loss: 0.5056 - learning_rate: 0.0010
    Epoch 6/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 42ms/step - accuracy: 0.9798 - loss: 0.0685 - val_accuracy: 0.9000 - val_loss: 0.4119 - learning_rate: 5.0000e-04
    Epoch 7/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 41ms/step - accuracy: 0.9859 - loss: 0.0541 - val_accuracy: 0.8970 - val_loss: 0.4216 - learning_rate: 5.0000e-04
    Epoch 8/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 42ms/step - accuracy: 0.9879 - loss: 0.0447 - val_accuracy: 0.8970 - val_loss: 0.4507 - learning_rate: 5.0000e-04
    Epoch 9/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 41ms/step - accuracy: 0.9889 - loss: 0.0306 - val_accuracy: 0.8939 - val_loss: 0.4427 - learning_rate: 5.0000e-04
    Epoch 10/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 41ms/step - accuracy: 0.9990 - loss: 0.0176 - val_accuracy: 0.9000 - val_loss: 0.4286 - learning_rate: 2.5000e-04
    Epoch 11/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 41ms/step - accuracy: 0.9970 - loss: 0.0192 - val_accuracy: 0.8970 - val_loss: 0.4529 - learning_rate: 2.5000e-04
    🎯 Acurácia Validação: 0.9000 | Acurácia Teste: 0.9212
                   precision    recall  f1-score   support
    
         Anabaena       0.94      1.00      0.97        30
    Aphanizomenon       0.96      0.87      0.91        30
      Gymnodinium       0.93      0.90      0.92        30
          Karenia       1.00      0.93      0.97        30
      Microcystis       0.97      0.93      0.95        30
        Noctiluca       0.97      1.00      0.98        30
        Nodularia       0.79      0.77      0.78        30
           Nostoc       0.92      0.80      0.86        30
     Oscillatoria       0.82      0.93      0.88        30
     Prorocentrum       0.88      1.00      0.94        30
      Skeletonema       0.97      1.00      0.98        30
    
         accuracy                           0.92       330
        macro avg       0.92      0.92      0.92       330
     weighted avg       0.92      0.92      0.92       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_ResNet50_linear_batch16.keras
    
    ---- Batch Size: 32 ----
    Epoch 1/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m15s[0m 369ms/step - accuracy: 0.5980 - loss: 1.3650 - val_accuracy: 0.8303 - val_loss: 0.5605 - learning_rate: 0.0010
    Epoch 2/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 81ms/step - accuracy: 0.8869 - loss: 0.3636 - val_accuracy: 0.8879 - val_loss: 0.4085 - learning_rate: 0.0010
    Epoch 3/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 79ms/step - accuracy: 0.9343 - loss: 0.1910 - val_accuracy: 0.8727 - val_loss: 0.4050 - learning_rate: 0.0010
    Epoch 4/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 79ms/step - accuracy: 0.9586 - loss: 0.1340 - val_accuracy: 0.8848 - val_loss: 0.4035 - learning_rate: 0.0010
    Epoch 5/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 80ms/step - accuracy: 0.9737 - loss: 0.1010 - val_accuracy: 0.9000 - val_loss: 0.4020 - learning_rate: 0.0010
    Epoch 6/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 79ms/step - accuracy: 0.9808 - loss: 0.0689 - val_accuracy: 0.8970 - val_loss: 0.4255 - learning_rate: 0.0010
    Epoch 7/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 79ms/step - accuracy: 0.9848 - loss: 0.0645 - val_accuracy: 0.8970 - val_loss: 0.3945 - learning_rate: 0.0010
    Epoch 8/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 81ms/step - accuracy: 0.9879 - loss: 0.0521 - val_accuracy: 0.9182 - val_loss: 0.4702 - learning_rate: 0.0010
    Epoch 9/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 79ms/step - accuracy: 0.9859 - loss: 0.0449 - val_accuracy: 0.9061 - val_loss: 0.4820 - learning_rate: 0.0010
    Epoch 10/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 79ms/step - accuracy: 0.9960 - loss: 0.0325 - val_accuracy: 0.9000 - val_loss: 0.5398 - learning_rate: 0.0010
    Epoch 11/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 79ms/step - accuracy: 0.9970 - loss: 0.0201 - val_accuracy: 0.9061 - val_loss: 0.4679 - learning_rate: 0.0010
    Epoch 12/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 79ms/step - accuracy: 0.9970 - loss: 0.0145 - val_accuracy: 0.9000 - val_loss: 0.4659 - learning_rate: 5.0000e-04
    Epoch 13/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 79ms/step - accuracy: 0.9990 - loss: 0.0107 - val_accuracy: 0.9091 - val_loss: 0.4687 - learning_rate: 5.0000e-04
    🎯 Acurácia Validação: 0.9182 | Acurácia Teste: 0.9061
                   precision    recall  f1-score   support
    
         Anabaena       0.97      0.93      0.95        30
    Aphanizomenon       0.93      0.90      0.92        30
      Gymnodinium       0.82      0.93      0.88        30
          Karenia       1.00      0.90      0.95        30
      Microcystis       0.96      0.90      0.93        30
        Noctiluca       0.94      1.00      0.97        30
        Nodularia       0.81      0.73      0.77        30
           Nostoc       0.84      0.87      0.85        30
     Oscillatoria       0.84      0.90      0.87        30
     Prorocentrum       0.93      0.90      0.92        30
      Skeletonema       0.94      1.00      0.97        30
    
         accuracy                           0.91       330
        macro avg       0.91      0.91      0.91       330
     weighted avg       0.91      0.91      0.91       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_ResNet50_linear_batch32.keras
    
    ---- Batch Size: 64 ----
    Epoch 1/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m17s[0m 559ms/step - accuracy: 0.5374 - loss: 1.5524 - val_accuracy: 0.7818 - val_loss: 0.6517 - learning_rate: 0.0010
    Epoch 2/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 155ms/step - accuracy: 0.8717 - loss: 0.3905 - val_accuracy: 0.8515 - val_loss: 0.4658 - learning_rate: 0.0010
    Epoch 3/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 151ms/step - accuracy: 0.9242 - loss: 0.2360 - val_accuracy: 0.8455 - val_loss: 0.5260 - learning_rate: 0.0010
    Epoch 4/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 155ms/step - accuracy: 0.9525 - loss: 0.1433 - val_accuracy: 0.8939 - val_loss: 0.3879 - learning_rate: 0.0010
    Epoch 5/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 154ms/step - accuracy: 0.9737 - loss: 0.0865 - val_accuracy: 0.9030 - val_loss: 0.3998 - learning_rate: 0.0010
    Epoch 6/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 152ms/step - accuracy: 0.9778 - loss: 0.0702 - val_accuracy: 0.8939 - val_loss: 0.3984 - learning_rate: 0.0010
    Epoch 7/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 151ms/step - accuracy: 0.9869 - loss: 0.0525 - val_accuracy: 0.8970 - val_loss: 0.4306 - learning_rate: 0.0010
    Epoch 8/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 152ms/step - accuracy: 0.9859 - loss: 0.0473 - val_accuracy: 0.8848 - val_loss: 0.4221 - learning_rate: 0.0010
    Epoch 9/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 152ms/step - accuracy: 0.9980 - loss: 0.0281 - val_accuracy: 0.9000 - val_loss: 0.4071 - learning_rate: 5.0000e-04
    Epoch 10/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 152ms/step - accuracy: 0.9899 - loss: 0.0333 - val_accuracy: 0.8970 - val_loss: 0.4166 - learning_rate: 5.0000e-04
    🎯 Acurácia Validação: 0.9030 | Acurácia Teste: 0.9182
                   precision    recall  f1-score   support
    
         Anabaena       0.88      0.97      0.92        30
    Aphanizomenon       0.93      0.87      0.90        30
      Gymnodinium       0.90      0.93      0.92        30
          Karenia       1.00      0.97      0.98        30
      Microcystis       1.00      0.93      0.97        30
        Noctiluca       0.97      1.00      0.98        30
        Nodularia       0.76      0.73      0.75        30
           Nostoc       0.93      0.87      0.90        30
     Oscillatoria       0.84      0.90      0.87        30
     Prorocentrum       0.94      0.97      0.95        30
      Skeletonema       0.97      0.97      0.97        30
    
         accuracy                           0.92       330
        macro avg       0.92      0.92      0.92       330
     weighted avg       0.92      0.92      0.92       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_ResNet50_linear_batch64.keras
    
    --- Abordagem: fine_tune ---
    
    ---- Batch Size: 8 ----
    🔓 Fine-tuning: descongeladas 20 camadas (BN congeladas)
    Epoch 1/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m21s[0m 118ms/step - accuracy: 0.1747 - loss: 2.6103 - val_accuracy: 0.4061 - val_loss: 1.9025 - learning_rate: 1.0000e-05
    Epoch 2/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.4414 - loss: 1.6701 - val_accuracy: 0.7424 - val_loss: 0.8945 - learning_rate: 1.0000e-05
    Epoch 3/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.7212 - loss: 0.8067 - val_accuracy: 0.8424 - val_loss: 0.5298 - learning_rate: 1.0000e-05
    Epoch 4/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.8444 - loss: 0.4646 - val_accuracy: 0.8394 - val_loss: 0.4420 - learning_rate: 1.0000e-05
    Epoch 5/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9232 - loss: 0.2461 - val_accuracy: 0.8606 - val_loss: 0.4256 - learning_rate: 1.0000e-05
    Epoch 6/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9364 - loss: 0.1655 - val_accuracy: 0.8727 - val_loss: 0.3971 - learning_rate: 1.0000e-05
    Epoch 7/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9646 - loss: 0.1134 - val_accuracy: 0.8848 - val_loss: 0.3561 - learning_rate: 1.0000e-05
    Epoch 8/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9657 - loss: 0.0827 - val_accuracy: 0.9000 - val_loss: 0.3859 - learning_rate: 1.0000e-05
    Epoch 9/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9768 - loss: 0.0618 - val_accuracy: 0.9000 - val_loss: 0.4084 - learning_rate: 1.0000e-05
    Epoch 10/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9929 - loss: 0.0315 - val_accuracy: 0.9000 - val_loss: 0.4094 - learning_rate: 1.0000e-05
    Epoch 11/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9929 - loss: 0.0296 - val_accuracy: 0.9000 - val_loss: 0.4079 - learning_rate: 1.0000e-05
    Epoch 12/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9949 - loss: 0.0237 - val_accuracy: 0.9061 - val_loss: 0.4426 - learning_rate: 1.0000e-05
    Epoch 13/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9970 - loss: 0.0193 - val_accuracy: 0.9091 - val_loss: 0.4424 - learning_rate: 1.0000e-05
    Epoch 14/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9960 - loss: 0.0163 - val_accuracy: 0.9091 - val_loss: 0.4485 - learning_rate: 1.0000e-05
    Epoch 15/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9909 - loss: 0.0219 - val_accuracy: 0.9121 - val_loss: 0.4341 - learning_rate: 1.0000e-05
    Epoch 16/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9949 - loss: 0.0149 - val_accuracy: 0.9030 - val_loss: 0.4673 - learning_rate: 1.0000e-05
    Epoch 17/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9939 - loss: 0.0135 - val_accuracy: 0.9121 - val_loss: 0.4875 - learning_rate: 1.0000e-05
    Epoch 18/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9980 - loss: 0.0107 - val_accuracy: 0.9030 - val_loss: 0.4889 - learning_rate: 1.0000e-05
    Epoch 19/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9939 - loss: 0.0130 - val_accuracy: 0.9091 - val_loss: 0.5085 - learning_rate: 1.0000e-05
    Epoch 20/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9980 - loss: 0.0072 - val_accuracy: 0.9061 - val_loss: 0.4844 - learning_rate: 5.0000e-06
    Epoch 21/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 1.0000 - loss: 0.0038 - val_accuracy: 0.9030 - val_loss: 0.4889 - learning_rate: 5.0000e-06
    Epoch 22/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9990 - loss: 0.0048 - val_accuracy: 0.9061 - val_loss: 0.4804 - learning_rate: 5.0000e-06
    🎯 Acurácia Validação: 0.9121 | Acurácia Teste: 0.9273
                   precision    recall  f1-score   support
    
         Anabaena       0.97      1.00      0.98        30
    Aphanizomenon       0.93      0.93      0.93        30
      Gymnodinium       0.93      0.90      0.92        30
          Karenia       0.91      1.00      0.95        30
      Microcystis       0.97      0.93      0.95        30
        Noctiluca       1.00      1.00      1.00        30
        Nodularia       0.91      0.70      0.79        30
           Nostoc       0.90      0.87      0.88        30
     Oscillatoria       0.83      0.97      0.89        30
     Prorocentrum       0.93      0.90      0.92        30
      Skeletonema       0.94      1.00      0.97        30
    
         accuracy                           0.93       330
        macro avg       0.93      0.93      0.93       330
     weighted avg       0.93      0.93      0.93       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_ResNet50_fine_tune_batch8.keras
    
    ---- Batch Size: 16 ----
    🔓 Fine-tuning: descongeladas 20 camadas (BN congeladas)
    Epoch 1/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m15s[0m 162ms/step - accuracy: 0.1465 - loss: 2.8398 - val_accuracy: 0.2606 - val_loss: 2.1461 - learning_rate: 1.0000e-05
    Epoch 2/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.2727 - loss: 2.0792 - val_accuracy: 0.5909 - val_loss: 1.5249 - learning_rate: 1.0000e-05
    Epoch 3/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 0.5586 - loss: 1.3496 - val_accuracy: 0.7273 - val_loss: 0.8867 - learning_rate: 1.0000e-05
    Epoch 4/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.7293 - loss: 0.8181 - val_accuracy: 0.7727 - val_loss: 0.6218 - learning_rate: 1.0000e-05
    Epoch 5/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.8343 - loss: 0.4758 - val_accuracy: 0.8333 - val_loss: 0.4811 - learning_rate: 1.0000e-05
    Epoch 6/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.9091 - loss: 0.2849 - val_accuracy: 0.8485 - val_loss: 0.4310 - learning_rate: 1.0000e-05
    Epoch 7/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.9273 - loss: 0.2440 - val_accuracy: 0.8727 - val_loss: 0.3914 - learning_rate: 1.0000e-05
    Epoch 8/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 0.9545 - loss: 0.1469 - val_accuracy: 0.8606 - val_loss: 0.3848 - learning_rate: 1.0000e-05
    Epoch 9/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 0.9707 - loss: 0.0978 - val_accuracy: 0.8636 - val_loss: 0.4037 - learning_rate: 1.0000e-05
    Epoch 10/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.9677 - loss: 0.0928 - val_accuracy: 0.8788 - val_loss: 0.3764 - learning_rate: 1.0000e-05
    Epoch 11/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.9747 - loss: 0.0756 - val_accuracy: 0.8879 - val_loss: 0.4096 - learning_rate: 1.0000e-05
    Epoch 12/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 0.9848 - loss: 0.0468 - val_accuracy: 0.8818 - val_loss: 0.4417 - learning_rate: 1.0000e-05
    Epoch 13/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.9838 - loss: 0.0444 - val_accuracy: 0.8939 - val_loss: 0.3650 - learning_rate: 1.0000e-05
    Epoch 14/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 0.9909 - loss: 0.0389 - val_accuracy: 0.8939 - val_loss: 0.3672 - learning_rate: 1.0000e-05
    Epoch 15/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.9960 - loss: 0.0194 - val_accuracy: 0.8970 - val_loss: 0.3922 - learning_rate: 1.0000e-05
    Epoch 16/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 0.9949 - loss: 0.0213 - val_accuracy: 0.8879 - val_loss: 0.3942 - learning_rate: 1.0000e-05
    Epoch 17/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 0.9960 - loss: 0.0214 - val_accuracy: 0.8970 - val_loss: 0.3918 - learning_rate: 1.0000e-05
    Epoch 18/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.9970 - loss: 0.0153 - val_accuracy: 0.9000 - val_loss: 0.3674 - learning_rate: 1.0000e-05
    Epoch 19/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 0.9899 - loss: 0.0240 - val_accuracy: 0.8939 - val_loss: 0.4118 - learning_rate: 1.0000e-05
    Epoch 20/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 0.9970 - loss: 0.0145 - val_accuracy: 0.8970 - val_loss: 0.3986 - learning_rate: 1.0000e-05
    Epoch 21/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 0.9980 - loss: 0.0074 - val_accuracy: 0.9000 - val_loss: 0.3686 - learning_rate: 1.0000e-05
    Epoch 22/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 0.9980 - loss: 0.0104 - val_accuracy: 0.8879 - val_loss: 0.4367 - learning_rate: 1.0000e-05
    Epoch 23/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.9970 - loss: 0.0097 - val_accuracy: 0.9061 - val_loss: 0.4317 - learning_rate: 5.0000e-06
    Epoch 24/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 0.9960 - loss: 0.0132 - val_accuracy: 0.9061 - val_loss: 0.4100 - learning_rate: 5.0000e-06
    Epoch 25/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 0.9990 - loss: 0.0061 - val_accuracy: 0.9030 - val_loss: 0.4117 - learning_rate: 5.0000e-06
    Epoch 26/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 0.9980 - loss: 0.0074 - val_accuracy: 0.9000 - val_loss: 0.4351 - learning_rate: 5.0000e-06
    Epoch 27/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 0.9990 - loss: 0.0059 - val_accuracy: 0.8970 - val_loss: 0.4416 - learning_rate: 5.0000e-06
    Epoch 28/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 0.9960 - loss: 0.0096 - val_accuracy: 0.8970 - val_loss: 0.4455 - learning_rate: 2.5000e-06
    Epoch 29/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 1.0000 - loss: 0.0039 - val_accuracy: 0.9000 - val_loss: 0.4391 - learning_rate: 2.5000e-06
    Epoch 30/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 0.9990 - loss: 0.0035 - val_accuracy: 0.9061 - val_loss: 0.4387 - learning_rate: 2.5000e-06
    🎯 Acurácia Validação: 0.9061 | Acurácia Teste: 0.9030
                   precision    recall  f1-score   support
    
         Anabaena       0.93      0.93      0.93        30
    Aphanizomenon       0.93      0.87      0.90        30
      Gymnodinium       0.93      0.87      0.90        30
          Karenia       0.91      1.00      0.95        30
      Microcystis       0.96      0.90      0.93        30
        Noctiluca       0.97      1.00      0.98        30
        Nodularia       0.86      0.60      0.71        30
           Nostoc       0.90      0.87      0.88        30
     Oscillatoria       0.74      0.97      0.84        30
     Prorocentrum       0.97      0.93      0.95        30
      Skeletonema       0.88      1.00      0.94        30
    
         accuracy                           0.90       330
        macro avg       0.91      0.90      0.90       330
     weighted avg       0.91      0.90      0.90       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_ResNet50_fine_tune_batch16.keras
    
    --- Abordagem: combined ---
    
    ---- Batch Size: 8 ----
    
    === Etapa 1: Linear Probing (50 épocas) ===
    Epoch 1/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m12s[0m 70ms/step - accuracy: 0.6545 - loss: 1.2106 - val_accuracy: 0.8152 - val_loss: 0.5198 - learning_rate: 0.0010
    Epoch 2/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 24ms/step - accuracy: 0.8485 - loss: 0.4282 - val_accuracy: 0.8788 - val_loss: 0.4491 - learning_rate: 0.0010
    Epoch 3/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 24ms/step - accuracy: 0.9384 - loss: 0.1968 - val_accuracy: 0.9000 - val_loss: 0.4632 - learning_rate: 0.0010
    Epoch 4/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 24ms/step - accuracy: 0.9444 - loss: 0.1791 - val_accuracy: 0.8909 - val_loss: 0.4319 - learning_rate: 0.0010
    Epoch 5/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 24ms/step - accuracy: 0.9535 - loss: 0.1393 - val_accuracy: 0.9212 - val_loss: 0.4314 - learning_rate: 0.0010
    Epoch 6/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 24ms/step - accuracy: 0.9525 - loss: 0.1415 - val_accuracy: 0.8667 - val_loss: 0.4976 - learning_rate: 0.0010
    Epoch 7/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 24ms/step - accuracy: 0.9646 - loss: 0.1079 - val_accuracy: 0.8970 - val_loss: 0.6360 - learning_rate: 0.0010
    Epoch 8/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 24ms/step - accuracy: 0.9636 - loss: 0.0878 - val_accuracy: 0.8970 - val_loss: 0.6741 - learning_rate: 0.0010
    Epoch 9/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 24ms/step - accuracy: 0.9798 - loss: 0.0661 - val_accuracy: 0.8939 - val_loss: 0.5769 - learning_rate: 5.0000e-04
    Epoch 10/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 24ms/step - accuracy: 0.9909 - loss: 0.0371 - val_accuracy: 0.9091 - val_loss: 0.5403 - learning_rate: 5.0000e-04
    
    === Etapa 2: Fine-Tuning (50 épocas) ===
    🔓 Fine-tuning: descongeladas 20 camadas (BN congeladas)
    Epoch 1/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m14s[0m 79ms/step - accuracy: 0.9788 - loss: 0.0552 - val_accuracy: 0.9152 - val_loss: 0.4137 - learning_rate: 1.0000e-05
    Epoch 2/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9929 - loss: 0.0314 - val_accuracy: 0.9121 - val_loss: 0.4298 - learning_rate: 1.0000e-05
    Epoch 3/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9919 - loss: 0.0256 - val_accuracy: 0.9121 - val_loss: 0.4444 - learning_rate: 1.0000e-05
    Epoch 4/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9980 - loss: 0.0147 - val_accuracy: 0.9212 - val_loss: 0.4474 - learning_rate: 1.0000e-05
    Epoch 5/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9929 - loss: 0.0179 - val_accuracy: 0.9121 - val_loss: 0.4880 - learning_rate: 1.0000e-05
    Epoch 6/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9980 - loss: 0.0082 - val_accuracy: 0.9182 - val_loss: 0.5557 - learning_rate: 1.0000e-05
    Epoch 7/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9939 - loss: 0.0149 - val_accuracy: 0.9182 - val_loss: 0.4829 - learning_rate: 1.0000e-05
    Epoch 8/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9990 - loss: 0.0046 - val_accuracy: 0.9121 - val_loss: 0.4968 - learning_rate: 1.0000e-05
    Epoch 9/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9990 - loss: 0.0059 - val_accuracy: 0.9121 - val_loss: 0.5134 - learning_rate: 5.0000e-06
    Epoch 10/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9990 - loss: 0.0066 - val_accuracy: 0.9091 - val_loss: 0.5368 - learning_rate: 5.0000e-06
    Epoch 11/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9990 - loss: 0.0041 - val_accuracy: 0.9121 - val_loss: 0.5129 - learning_rate: 5.0000e-06
    🎯 Acurácia Validação: 0.9212 | Acurácia Teste: 0.9303
                   precision    recall  f1-score   support
    
         Anabaena       0.94      1.00      0.97        30
    Aphanizomenon       0.93      0.90      0.92        30
      Gymnodinium       0.93      0.90      0.92        30
          Karenia       1.00      0.97      0.98        30
      Microcystis       0.97      0.93      0.95        30
        Noctiluca       1.00      1.00      1.00        30
        Nodularia       0.91      0.70      0.79        30
           Nostoc       0.93      0.87      0.90        30
     Oscillatoria       0.83      0.97      0.89        30
     Prorocentrum       0.88      1.00      0.94        30
      Skeletonema       0.94      1.00      0.97        30
    
         accuracy                           0.93       330
        macro avg       0.93      0.93      0.93       330
     weighted avg       0.93      0.93      0.93       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_ResNet50_combined_batch8.keras
    
    ---- Batch Size: 16 ----
    
    === Etapa 1: Linear Probing (50 épocas) ===
    Epoch 1/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m12s[0m 134ms/step - accuracy: 0.6475 - loss: 1.2868 - val_accuracy: 0.8394 - val_loss: 0.5295 - learning_rate: 0.0010
    Epoch 2/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 43ms/step - accuracy: 0.8697 - loss: 0.3665 - val_accuracy: 0.8727 - val_loss: 0.4558 - learning_rate: 0.0010
    Epoch 3/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 43ms/step - accuracy: 0.9212 - loss: 0.2314 - val_accuracy: 0.8758 - val_loss: 0.4223 - learning_rate: 0.0010
    Epoch 4/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 43ms/step - accuracy: 0.9525 - loss: 0.1436 - val_accuracy: 0.9000 - val_loss: 0.4029 - learning_rate: 0.0010
    Epoch 5/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 43ms/step - accuracy: 0.9636 - loss: 0.1037 - val_accuracy: 0.9030 - val_loss: 0.4317 - learning_rate: 0.0010
    Epoch 6/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 42ms/step - accuracy: 0.9778 - loss: 0.0759 - val_accuracy: 0.9030 - val_loss: 0.4298 - learning_rate: 0.0010
    Epoch 7/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 42ms/step - accuracy: 0.9798 - loss: 0.0556 - val_accuracy: 0.8939 - val_loss: 0.4364 - learning_rate: 0.0010
    Epoch 8/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 43ms/step - accuracy: 0.9838 - loss: 0.0425 - val_accuracy: 0.9121 - val_loss: 0.4185 - learning_rate: 0.0010
    Epoch 9/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 43ms/step - accuracy: 0.9859 - loss: 0.0472 - val_accuracy: 0.9152 - val_loss: 0.4019 - learning_rate: 0.0010
    Epoch 10/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 42ms/step - accuracy: 0.9869 - loss: 0.0396 - val_accuracy: 0.9061 - val_loss: 0.4713 - learning_rate: 0.0010
    Epoch 11/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 42ms/step - accuracy: 0.9848 - loss: 0.0435 - val_accuracy: 0.9030 - val_loss: 0.4913 - learning_rate: 0.0010
    Epoch 12/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 43ms/step - accuracy: 0.9929 - loss: 0.0209 - val_accuracy: 0.9182 - val_loss: 0.4645 - learning_rate: 0.0010
    Epoch 13/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 42ms/step - accuracy: 0.9889 - loss: 0.0347 - val_accuracy: 0.8879 - val_loss: 0.5025 - learning_rate: 0.0010
    Epoch 14/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 42ms/step - accuracy: 0.9909 - loss: 0.0286 - val_accuracy: 0.9091 - val_loss: 0.5127 - learning_rate: 0.0010
    Epoch 15/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 42ms/step - accuracy: 0.9889 - loss: 0.0283 - val_accuracy: 0.8970 - val_loss: 0.5266 - learning_rate: 0.0010
    Epoch 16/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 42ms/step - accuracy: 0.9899 - loss: 0.0266 - val_accuracy: 0.9061 - val_loss: 0.5558 - learning_rate: 5.0000e-04
    Epoch 17/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 42ms/step - accuracy: 0.9949 - loss: 0.0141 - val_accuracy: 0.9030 - val_loss: 0.5683 - learning_rate: 5.0000e-04
    
    === Etapa 2: Fine-Tuning (50 épocas) ===
    🔓 Fine-tuning: descongeladas 20 camadas (BN congeladas)
    Epoch 1/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m14s[0m 148ms/step - accuracy: 0.9960 - loss: 0.0110 - val_accuracy: 0.9152 - val_loss: 0.5069 - learning_rate: 1.0000e-05
    Epoch 2/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 0.9960 - loss: 0.0106 - val_accuracy: 0.9091 - val_loss: 0.5216 - learning_rate: 1.0000e-05
    Epoch 3/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 0.9990 - loss: 0.0077 - val_accuracy: 0.9152 - val_loss: 0.5376 - learning_rate: 1.0000e-05
    Epoch 4/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 0.9990 - loss: 0.0088 - val_accuracy: 0.9121 - val_loss: 0.5194 - learning_rate: 1.0000e-05
    Epoch 5/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 1.0000 - loss: 0.0047 - val_accuracy: 0.9182 - val_loss: 0.5215 - learning_rate: 1.0000e-05
    Epoch 6/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 0.9990 - loss: 0.0050 - val_accuracy: 0.9182 - val_loss: 0.5190 - learning_rate: 1.0000e-05
    Epoch 7/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 0.9990 - loss: 0.0056 - val_accuracy: 0.9152 - val_loss: 0.5366 - learning_rate: 1.0000e-05
    Epoch 8/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 1.0000 - loss: 0.0024 - val_accuracy: 0.9182 - val_loss: 0.5316 - learning_rate: 1.0000e-05
    Epoch 9/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 0.9990 - loss: 0.0040 - val_accuracy: 0.9152 - val_loss: 0.5610 - learning_rate: 1.0000e-05
    Epoch 10/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 0.9990 - loss: 0.0027 - val_accuracy: 0.9152 - val_loss: 0.5528 - learning_rate: 5.0000e-06
    Epoch 11/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.9980 - loss: 0.0064 - val_accuracy: 0.9212 - val_loss: 0.5468 - learning_rate: 5.0000e-06
    Epoch 12/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 1.0000 - loss: 0.0023 - val_accuracy: 0.9242 - val_loss: 0.5430 - learning_rate: 5.0000e-06
    Epoch 13/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 1.0000 - loss: 0.0016 - val_accuracy: 0.9182 - val_loss: 0.5448 - learning_rate: 5.0000e-06
    Epoch 14/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 1.0000 - loss: 0.0011 - val_accuracy: 0.9091 - val_loss: 0.5608 - learning_rate: 5.0000e-06
    Epoch 15/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 0.9990 - loss: 0.0023 - val_accuracy: 0.9212 - val_loss: 0.5488 - learning_rate: 5.0000e-06
    Epoch 16/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 1.0000 - loss: 0.0015 - val_accuracy: 0.9152 - val_loss: 0.5453 - learning_rate: 5.0000e-06
    Epoch 17/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 1.0000 - loss: 0.0012 - val_accuracy: 0.9152 - val_loss: 0.5491 - learning_rate: 2.5000e-06
    Epoch 18/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 0.9990 - loss: 0.0019 - val_accuracy: 0.9121 - val_loss: 0.5449 - learning_rate: 2.5000e-06
    Epoch 19/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 1.0000 - loss: 7.6328e-04 - val_accuracy: 0.9121 - val_loss: 0.5536 - learning_rate: 2.5000e-06
    🎯 Acurácia Validação: 0.9242 | Acurácia Teste: 0.9333
                   precision    recall  f1-score   support
    
         Anabaena       0.91      1.00      0.95        30
    Aphanizomenon       0.93      0.87      0.90        30
      Gymnodinium       0.93      0.93      0.93        30
          Karenia       0.97      0.97      0.97        30
      Microcystis       1.00      0.97      0.98        30
        Noctiluca       0.97      1.00      0.98        30
        Nodularia       0.92      0.73      0.81        30
           Nostoc       0.96      0.87      0.91        30
     Oscillatoria       0.78      0.97      0.87        30
     Prorocentrum       0.94      0.97      0.95        30
      Skeletonema       1.00      1.00      1.00        30
    
         accuracy                           0.93       330
        macro avg       0.94      0.93      0.93       330
     weighted avg       0.94      0.93      0.93       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_ResNet50_combined_batch16.keras
    
    ==================== Backbone: ResNet101 ====================
    🔄 Pré-processando dados para ResNet101...
    
    --- Abordagem: linear ---
    
    ---- Batch Size: 16 ----
    Epoch 1/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m21s[0m 241ms/step - accuracy: 0.6515 - loss: 1.2977 - val_accuracy: 0.8394 - val_loss: 0.4647 - learning_rate: 0.0010
    Epoch 2/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 71ms/step - accuracy: 0.8909 - loss: 0.3199 - val_accuracy: 0.8667 - val_loss: 0.4758 - learning_rate: 0.0010
    Epoch 3/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 71ms/step - accuracy: 0.9354 - loss: 0.1883 - val_accuracy: 0.9061 - val_loss: 0.3861 - learning_rate: 0.0010
    Epoch 4/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 70ms/step - accuracy: 0.9414 - loss: 0.1600 - val_accuracy: 0.9000 - val_loss: 0.3696 - learning_rate: 0.0010
    Epoch 5/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 71ms/step - accuracy: 0.9636 - loss: 0.1011 - val_accuracy: 0.9121 - val_loss: 0.3782 - learning_rate: 0.0010
    Epoch 6/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 69ms/step - accuracy: 0.9727 - loss: 0.0865 - val_accuracy: 0.9091 - val_loss: 0.3955 - learning_rate: 0.0010
    Epoch 7/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 71ms/step - accuracy: 0.9788 - loss: 0.0611 - val_accuracy: 0.9212 - val_loss: 0.3518 - learning_rate: 0.0010
    Epoch 8/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 70ms/step - accuracy: 0.9838 - loss: 0.0548 - val_accuracy: 0.9182 - val_loss: 0.3753 - learning_rate: 0.0010
    Epoch 9/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 69ms/step - accuracy: 0.9848 - loss: 0.0410 - val_accuracy: 0.9030 - val_loss: 0.4764 - learning_rate: 0.0010
    Epoch 10/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 70ms/step - accuracy: 0.9838 - loss: 0.0589 - val_accuracy: 0.9212 - val_loss: 0.4065 - learning_rate: 0.0010
    Epoch 11/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 71ms/step - accuracy: 0.9909 - loss: 0.0268 - val_accuracy: 0.9242 - val_loss: 0.4188 - learning_rate: 5.0000e-04
    Epoch 12/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 70ms/step - accuracy: 0.9929 - loss: 0.0249 - val_accuracy: 0.9152 - val_loss: 0.3859 - learning_rate: 5.0000e-04
    Epoch 13/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 70ms/step - accuracy: 0.9990 - loss: 0.0099 - val_accuracy: 0.9242 - val_loss: 0.3738 - learning_rate: 5.0000e-04
    Epoch 14/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 70ms/step - accuracy: 0.9980 - loss: 0.0133 - val_accuracy: 0.9182 - val_loss: 0.3703 - learning_rate: 5.0000e-04
    Epoch 15/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 71ms/step - accuracy: 0.9980 - loss: 0.0094 - val_accuracy: 0.9333 - val_loss: 0.3579 - learning_rate: 2.5000e-04
    Epoch 16/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 70ms/step - accuracy: 0.9970 - loss: 0.0083 - val_accuracy: 0.9273 - val_loss: 0.3648 - learning_rate: 2.5000e-04
    Epoch 17/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 69ms/step - accuracy: 0.9980 - loss: 0.0084 - val_accuracy: 0.9273 - val_loss: 0.3813 - learning_rate: 2.5000e-04
    Epoch 18/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 70ms/step - accuracy: 1.0000 - loss: 0.0055 - val_accuracy: 0.9273 - val_loss: 0.3812 - learning_rate: 2.5000e-04
    Epoch 19/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 70ms/step - accuracy: 1.0000 - loss: 0.0040 - val_accuracy: 0.9242 - val_loss: 0.3795 - learning_rate: 1.2500e-04
    Epoch 20/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 70ms/step - accuracy: 1.0000 - loss: 0.0042 - val_accuracy: 0.9273 - val_loss: 0.3744 - learning_rate: 1.2500e-04
    🎯 Acurácia Validação: 0.9333 | Acurácia Teste: 0.9303
                   precision    recall  f1-score   support
    
         Anabaena       0.91      1.00      0.95        30
    Aphanizomenon       0.96      0.87      0.91        30
      Gymnodinium       0.97      0.93      0.95        30
          Karenia       1.00      1.00      1.00        30
      Microcystis       0.97      0.93      0.95        30
        Noctiluca       0.97      1.00      0.98        30
        Nodularia       0.82      0.77      0.79        30
           Nostoc       0.89      0.83      0.86        30
     Oscillatoria       0.80      0.93      0.86        30
     Prorocentrum       0.97      0.97      0.97        30
      Skeletonema       1.00      1.00      1.00        30
    
         accuracy                           0.93       330
        macro avg       0.93      0.93      0.93       330
     weighted avg       0.93      0.93      0.93       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_ResNet101_linear_batch16.keras
    
    ---- Batch Size: 32 ----
    Epoch 1/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m20s[0m 468ms/step - accuracy: 0.6253 - loss: 1.2885 - val_accuracy: 0.8485 - val_loss: 0.4753 - learning_rate: 0.0010
    Epoch 2/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 132ms/step - accuracy: 0.8859 - loss: 0.3176 - val_accuracy: 0.8939 - val_loss: 0.3637 - learning_rate: 0.0010
    Epoch 3/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 130ms/step - accuracy: 0.9414 - loss: 0.1650 - val_accuracy: 0.8879 - val_loss: 0.3815 - learning_rate: 0.0010
    Epoch 4/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 132ms/step - accuracy: 0.9566 - loss: 0.1301 - val_accuracy: 0.9091 - val_loss: 0.3031 - learning_rate: 0.0010
    Epoch 5/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 130ms/step - accuracy: 0.9707 - loss: 0.0860 - val_accuracy: 0.9091 - val_loss: 0.3352 - learning_rate: 0.0010
    Epoch 6/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 130ms/step - accuracy: 0.9778 - loss: 0.0730 - val_accuracy: 0.8909 - val_loss: 0.3947 - learning_rate: 0.0010
    Epoch 7/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 130ms/step - accuracy: 0.9798 - loss: 0.0591 - val_accuracy: 0.8970 - val_loss: 0.4305 - learning_rate: 0.0010
    Epoch 8/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 133ms/step - accuracy: 0.9899 - loss: 0.0364 - val_accuracy: 0.9242 - val_loss: 0.3399 - learning_rate: 5.0000e-04
    Epoch 9/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 130ms/step - accuracy: 0.9970 - loss: 0.0191 - val_accuracy: 0.9212 - val_loss: 0.3356 - learning_rate: 5.0000e-04
    Epoch 10/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 133ms/step - accuracy: 0.9960 - loss: 0.0182 - val_accuracy: 0.9273 - val_loss: 0.3401 - learning_rate: 5.0000e-04
    Epoch 11/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 130ms/step - accuracy: 0.9990 - loss: 0.0130 - val_accuracy: 0.9242 - val_loss: 0.3500 - learning_rate: 5.0000e-04
    Epoch 12/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 130ms/step - accuracy: 1.0000 - loss: 0.0112 - val_accuracy: 0.9273 - val_loss: 0.3296 - learning_rate: 5.0000e-04
    Epoch 13/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 130ms/step - accuracy: 1.0000 - loss: 0.0113 - val_accuracy: 0.9273 - val_loss: 0.3353 - learning_rate: 5.0000e-04
    Epoch 14/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 130ms/step - accuracy: 0.9990 - loss: 0.0085 - val_accuracy: 0.9242 - val_loss: 0.3365 - learning_rate: 2.5000e-04
    Epoch 15/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 133ms/step - accuracy: 0.9970 - loss: 0.0108 - val_accuracy: 0.9303 - val_loss: 0.3393 - learning_rate: 2.5000e-04
    Epoch 16/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 130ms/step - accuracy: 0.9980 - loss: 0.0098 - val_accuracy: 0.9273 - val_loss: 0.3378 - learning_rate: 2.5000e-04
    Epoch 17/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 130ms/step - accuracy: 1.0000 - loss: 0.0074 - val_accuracy: 0.9273 - val_loss: 0.3238 - learning_rate: 2.5000e-04
    Epoch 18/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 130ms/step - accuracy: 1.0000 - loss: 0.0043 - val_accuracy: 0.9242 - val_loss: 0.3257 - learning_rate: 2.5000e-04
    Epoch 19/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 130ms/step - accuracy: 1.0000 - loss: 0.0050 - val_accuracy: 0.9242 - val_loss: 0.3319 - learning_rate: 1.2500e-04
    Epoch 20/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 130ms/step - accuracy: 1.0000 - loss: 0.0052 - val_accuracy: 0.9273 - val_loss: 0.3351 - learning_rate: 1.2500e-04
    🎯 Acurácia Validação: 0.9303 | Acurácia Teste: 0.9424
                   precision    recall  f1-score   support
    
         Anabaena       0.91      1.00      0.95        30
    Aphanizomenon       0.96      0.87      0.91        30
      Gymnodinium       0.94      0.97      0.95        30
          Karenia       0.97      1.00      0.98        30
      Microcystis       0.97      0.93      0.95        30
        Noctiluca       1.00      1.00      1.00        30
        Nodularia       0.89      0.80      0.84        30
           Nostoc       0.87      0.90      0.89        30
     Oscillatoria       0.88      0.93      0.90        30
     Prorocentrum       1.00      0.97      0.98        30
      Skeletonema       1.00      1.00      1.00        30
    
         accuracy                           0.94       330
        macro avg       0.94      0.94      0.94       330
     weighted avg       0.94      0.94      0.94       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_ResNet101_linear_batch32.keras
    
    ---- Batch Size: 64 ----
    Epoch 1/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m20s[0m 921ms/step - accuracy: 0.5808 - loss: 1.4978 - val_accuracy: 0.8303 - val_loss: 0.5482 - learning_rate: 0.0010
    Epoch 2/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 256ms/step - accuracy: 0.8606 - loss: 0.4081 - val_accuracy: 0.8606 - val_loss: 0.4334 - learning_rate: 0.0010
    Epoch 3/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 257ms/step - accuracy: 0.9040 - loss: 0.2441 - val_accuracy: 0.8697 - val_loss: 0.4654 - learning_rate: 0.0010
    Epoch 4/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 257ms/step - accuracy: 0.9596 - loss: 0.1407 - val_accuracy: 0.8970 - val_loss: 0.3910 - learning_rate: 0.0010
    Epoch 5/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 257ms/step - accuracy: 0.9758 - loss: 0.0836 - val_accuracy: 0.9091 - val_loss: 0.3452 - learning_rate: 0.0010
    Epoch 6/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 252ms/step - accuracy: 0.9859 - loss: 0.0630 - val_accuracy: 0.9061 - val_loss: 0.3650 - learning_rate: 0.0010
    Epoch 7/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 258ms/step - accuracy: 0.9879 - loss: 0.0444 - val_accuracy: 0.9121 - val_loss: 0.3573 - learning_rate: 0.0010
    Epoch 8/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 257ms/step - accuracy: 0.9859 - loss: 0.0453 - val_accuracy: 0.9212 - val_loss: 0.3536 - learning_rate: 0.0010
    Epoch 9/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 252ms/step - accuracy: 0.9939 - loss: 0.0290 - val_accuracy: 0.9212 - val_loss: 0.3263 - learning_rate: 0.0010
    Epoch 10/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 252ms/step - accuracy: 0.9919 - loss: 0.0263 - val_accuracy: 0.9152 - val_loss: 0.3713 - learning_rate: 0.0010
    Epoch 11/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 258ms/step - accuracy: 0.9949 - loss: 0.0234 - val_accuracy: 0.9303 - val_loss: 0.3488 - learning_rate: 0.0010
    Epoch 12/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 252ms/step - accuracy: 0.9970 - loss: 0.0207 - val_accuracy: 0.9242 - val_loss: 0.3461 - learning_rate: 0.0010
    Epoch 13/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 252ms/step - accuracy: 0.9970 - loss: 0.0158 - val_accuracy: 0.9121 - val_loss: 0.3735 - learning_rate: 0.0010
    Epoch 14/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 252ms/step - accuracy: 0.9970 - loss: 0.0138 - val_accuracy: 0.9182 - val_loss: 0.3850 - learning_rate: 0.0010
    Epoch 15/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 252ms/step - accuracy: 1.0000 - loss: 0.0091 - val_accuracy: 0.9212 - val_loss: 0.3789 - learning_rate: 5.0000e-04
    Epoch 16/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 252ms/step - accuracy: 1.0000 - loss: 0.0079 - val_accuracy: 0.9303 - val_loss: 0.3681 - learning_rate: 5.0000e-04
    🎯 Acurácia Validação: 0.9303 | Acurácia Teste: 0.9455
                   precision    recall  f1-score   support
    
         Anabaena       0.94      1.00      0.97        30
    Aphanizomenon       0.96      0.87      0.91        30
      Gymnodinium       0.94      0.97      0.95        30
          Karenia       0.97      1.00      0.98        30
      Microcystis       0.97      0.93      0.95        30
        Noctiluca       1.00      1.00      1.00        30
        Nodularia       0.89      0.80      0.84        30
           Nostoc       0.90      0.93      0.92        30
     Oscillatoria       0.85      0.93      0.89        30
     Prorocentrum       1.00      0.97      0.98        30
      Skeletonema       1.00      1.00      1.00        30
    
         accuracy                           0.95       330
        macro avg       0.95      0.95      0.95       330
     weighted avg       0.95      0.95      0.95       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_ResNet101_linear_batch64.keras
    
    --- Abordagem: fine_tune ---
    
    ---- Batch Size: 8 ----
    🔓 Fine-tuning: descongeladas 20 camadas (BN congeladas)
    Epoch 1/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m23s[0m 130ms/step - accuracy: 0.1919 - loss: 2.5866 - val_accuracy: 0.4909 - val_loss: 1.7354 - learning_rate: 1.0000e-05
    Epoch 2/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 45ms/step - accuracy: 0.4848 - loss: 1.5490 - val_accuracy: 0.7394 - val_loss: 0.9105 - learning_rate: 1.0000e-05
    Epoch 3/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 45ms/step - accuracy: 0.7354 - loss: 0.8112 - val_accuracy: 0.8242 - val_loss: 0.5714 - learning_rate: 1.0000e-05
    Epoch 4/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 45ms/step - accuracy: 0.8475 - loss: 0.4557 - val_accuracy: 0.8545 - val_loss: 0.4774 - learning_rate: 1.0000e-05
    Epoch 5/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 45ms/step - accuracy: 0.9141 - loss: 0.2689 - val_accuracy: 0.9000 - val_loss: 0.4073 - learning_rate: 1.0000e-05
    Epoch 6/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 45ms/step - accuracy: 0.9364 - loss: 0.2124 - val_accuracy: 0.8909 - val_loss: 0.4124 - learning_rate: 1.0000e-05
    Epoch 7/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 45ms/step - accuracy: 0.9586 - loss: 0.1261 - val_accuracy: 0.9061 - val_loss: 0.3614 - learning_rate: 1.0000e-05
    Epoch 8/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 44ms/step - accuracy: 0.9687 - loss: 0.0934 - val_accuracy: 0.8970 - val_loss: 0.3991 - learning_rate: 1.0000e-05
    Epoch 9/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 45ms/step - accuracy: 0.9788 - loss: 0.0662 - val_accuracy: 0.8970 - val_loss: 0.4157 - learning_rate: 1.0000e-05
    Epoch 10/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 45ms/step - accuracy: 0.9838 - loss: 0.0513 - val_accuracy: 0.9091 - val_loss: 0.4006 - learning_rate: 1.0000e-05
    Epoch 11/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 45ms/step - accuracy: 0.9899 - loss: 0.0377 - val_accuracy: 0.9091 - val_loss: 0.4465 - learning_rate: 1.0000e-05
    Epoch 12/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 45ms/step - accuracy: 0.9909 - loss: 0.0325 - val_accuracy: 0.9061 - val_loss: 0.4223 - learning_rate: 1.0000e-05
    Epoch 13/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 45ms/step - accuracy: 0.9929 - loss: 0.0243 - val_accuracy: 0.9030 - val_loss: 0.4454 - learning_rate: 1.0000e-05
    Epoch 14/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 45ms/step - accuracy: 0.9929 - loss: 0.0258 - val_accuracy: 0.9030 - val_loss: 0.5103 - learning_rate: 1.0000e-05
    Epoch 15/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 45ms/step - accuracy: 0.9939 - loss: 0.0172 - val_accuracy: 0.9030 - val_loss: 0.4959 - learning_rate: 5.0000e-06
    Epoch 16/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 45ms/step - accuracy: 0.9980 - loss: 0.0108 - val_accuracy: 0.9000 - val_loss: 0.5239 - learning_rate: 5.0000e-06
    Epoch 17/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 45ms/step - accuracy: 0.9980 - loss: 0.0097 - val_accuracy: 0.9091 - val_loss: 0.4364 - learning_rate: 5.0000e-06
    🎯 Acurácia Validação: 0.9091 | Acurácia Teste: 0.9152
                   precision    recall  f1-score   support
    
         Anabaena       0.93      0.87      0.90        30
    Aphanizomenon       0.96      0.83      0.89        30
      Gymnodinium       0.96      0.90      0.93        30
          Karenia       1.00      1.00      1.00        30
      Microcystis       0.97      0.93      0.95        30
        Noctiluca       1.00      1.00      1.00        30
        Nodularia       0.85      0.73      0.79        30
           Nostoc       0.93      0.90      0.92        30
     Oscillatoria       0.74      0.93      0.82        30
     Prorocentrum       0.88      1.00      0.94        30
      Skeletonema       0.91      0.97      0.94        30
    
         accuracy                           0.92       330
        macro avg       0.92      0.92      0.92       330
     weighted avg       0.92      0.92      0.92       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_ResNet101_fine_tune_batch8.keras
    
    ---- Batch Size: 16 ----
    🔓 Fine-tuning: descongeladas 20 camadas (BN congeladas)
    Epoch 1/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m22s[0m 250ms/step - accuracy: 0.1828 - loss: 2.7004 - val_accuracy: 0.3485 - val_loss: 1.9831 - learning_rate: 1.0000e-05
    Epoch 2/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 77ms/step - accuracy: 0.3404 - loss: 1.9253 - val_accuracy: 0.6364 - val_loss: 1.3270 - learning_rate: 1.0000e-05
    Epoch 3/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 77ms/step - accuracy: 0.6061 - loss: 1.1926 - val_accuracy: 0.7697 - val_loss: 0.8182 - learning_rate: 1.0000e-05
    Epoch 4/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 78ms/step - accuracy: 0.7616 - loss: 0.7183 - val_accuracy: 0.8152 - val_loss: 0.5891 - learning_rate: 1.0000e-05
    Epoch 5/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 78ms/step - accuracy: 0.8535 - loss: 0.4597 - val_accuracy: 0.8636 - val_loss: 0.4962 - learning_rate: 1.0000e-05
    Epoch 6/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 78ms/step - accuracy: 0.8788 - loss: 0.3807 - val_accuracy: 0.8667 - val_loss: 0.4716 - learning_rate: 1.0000e-05
    Epoch 7/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 78ms/step - accuracy: 0.9202 - loss: 0.2202 - val_accuracy: 0.8909 - val_loss: 0.4332 - learning_rate: 1.0000e-05
    Epoch 8/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 78ms/step - accuracy: 0.9485 - loss: 0.1695 - val_accuracy: 0.8939 - val_loss: 0.4221 - learning_rate: 1.0000e-05
    Epoch 9/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 78ms/step - accuracy: 0.9596 - loss: 0.1142 - val_accuracy: 0.9061 - val_loss: 0.4132 - learning_rate: 1.0000e-05
    Epoch 10/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 77ms/step - accuracy: 0.9697 - loss: 0.0931 - val_accuracy: 0.9030 - val_loss: 0.4099 - learning_rate: 1.0000e-05
    Epoch 11/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 78ms/step - accuracy: 0.9818 - loss: 0.0645 - val_accuracy: 0.9091 - val_loss: 0.4613 - learning_rate: 1.0000e-05
    Epoch 12/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 76ms/step - accuracy: 0.9859 - loss: 0.0516 - val_accuracy: 0.9000 - val_loss: 0.4516 - learning_rate: 1.0000e-05
    Epoch 13/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 76ms/step - accuracy: 0.9798 - loss: 0.0489 - val_accuracy: 0.9061 - val_loss: 0.4313 - learning_rate: 1.0000e-05
    Epoch 14/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 78ms/step - accuracy: 0.9889 - loss: 0.0292 - val_accuracy: 0.9212 - val_loss: 0.4302 - learning_rate: 1.0000e-05
    Epoch 15/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 76ms/step - accuracy: 0.9919 - loss: 0.0254 - val_accuracy: 0.9000 - val_loss: 0.4780 - learning_rate: 1.0000e-05
    Epoch 16/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 77ms/step - accuracy: 0.9919 - loss: 0.0266 - val_accuracy: 0.9091 - val_loss: 0.4630 - learning_rate: 1.0000e-05
    Epoch 17/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 77ms/step - accuracy: 0.9960 - loss: 0.0179 - val_accuracy: 0.9152 - val_loss: 0.5010 - learning_rate: 1.0000e-05
    Epoch 18/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 77ms/step - accuracy: 0.9980 - loss: 0.0128 - val_accuracy: 0.9091 - val_loss: 0.4863 - learning_rate: 1.0000e-05
    Epoch 19/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 77ms/step - accuracy: 0.9970 - loss: 0.0123 - val_accuracy: 0.9091 - val_loss: 0.4845 - learning_rate: 5.0000e-06
    Epoch 20/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 77ms/step - accuracy: 0.9990 - loss: 0.0092 - val_accuracy: 0.9091 - val_loss: 0.4940 - learning_rate: 5.0000e-06
    Epoch 21/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 77ms/step - accuracy: 0.9990 - loss: 0.0072 - val_accuracy: 0.9121 - val_loss: 0.4905 - learning_rate: 5.0000e-06
    🎯 Acurácia Validação: 0.9212 | Acurácia Teste: 0.9212
                   precision    recall  f1-score   support
    
         Anabaena       0.88      0.93      0.90        30
    Aphanizomenon       0.93      0.87      0.90        30
      Gymnodinium       0.93      0.90      0.92        30
          Karenia       0.94      1.00      0.97        30
      Microcystis       0.93      0.93      0.93        30
        Noctiluca       1.00      1.00      1.00        30
        Nodularia       0.91      0.70      0.79        30
           Nostoc       0.96      0.90      0.93        30
     Oscillatoria       0.78      0.97      0.87        30
     Prorocentrum       0.97      0.97      0.97        30
      Skeletonema       0.94      0.97      0.95        30
    
         accuracy                           0.92       330
        macro avg       0.92      0.92      0.92       330
     weighted avg       0.92      0.92      0.92       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_ResNet101_fine_tune_batch16.keras
    
    --- Abordagem: combined ---
    
    ---- Batch Size: 8 ----
    
    === Etapa 1: Linear Probing (50 épocas) ===
    Epoch 1/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m21s[0m 121ms/step - accuracy: 0.6556 - loss: 1.2466 - val_accuracy: 0.8455 - val_loss: 0.4967 - learning_rate: 0.0010
    Epoch 2/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 40ms/step - accuracy: 0.8737 - loss: 0.3850 - val_accuracy: 0.8818 - val_loss: 0.4545 - learning_rate: 0.0010
    Epoch 3/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 40ms/step - accuracy: 0.9293 - loss: 0.2151 - val_accuracy: 0.9152 - val_loss: 0.3539 - learning_rate: 0.0010
    Epoch 4/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 40ms/step - accuracy: 0.9424 - loss: 0.1628 - val_accuracy: 0.8909 - val_loss: 0.3772 - learning_rate: 0.0010
    Epoch 5/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 40ms/step - accuracy: 0.9586 - loss: 0.1188 - val_accuracy: 0.9000 - val_loss: 0.4055 - learning_rate: 0.0010
    Epoch 6/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 40ms/step - accuracy: 0.9606 - loss: 0.1091 - val_accuracy: 0.9091 - val_loss: 0.3883 - learning_rate: 0.0010
    Epoch 7/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 40ms/step - accuracy: 0.9788 - loss: 0.0653 - val_accuracy: 0.9152 - val_loss: 0.3749 - learning_rate: 5.0000e-04
    Epoch 8/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 40ms/step - accuracy: 0.9869 - loss: 0.0384 - val_accuracy: 0.9212 - val_loss: 0.3451 - learning_rate: 5.0000e-04
    Epoch 9/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 40ms/step - accuracy: 0.9939 - loss: 0.0215 - val_accuracy: 0.9182 - val_loss: 0.3452 - learning_rate: 5.0000e-04
    Epoch 10/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 40ms/step - accuracy: 0.9889 - loss: 0.0361 - val_accuracy: 0.9212 - val_loss: 0.3510 - learning_rate: 5.0000e-04
    Epoch 11/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 40ms/step - accuracy: 0.9919 - loss: 0.0274 - val_accuracy: 0.9182 - val_loss: 0.3490 - learning_rate: 5.0000e-04
    Epoch 12/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 41ms/step - accuracy: 0.9949 - loss: 0.0197 - val_accuracy: 0.9242 - val_loss: 0.3495 - learning_rate: 2.5000e-04
    Epoch 13/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 40ms/step - accuracy: 0.9939 - loss: 0.0222 - val_accuracy: 0.9242 - val_loss: 0.3799 - learning_rate: 2.5000e-04
    Epoch 14/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 41ms/step - accuracy: 0.9960 - loss: 0.0150 - val_accuracy: 0.9303 - val_loss: 0.3672 - learning_rate: 2.5000e-04
    Epoch 15/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 40ms/step - accuracy: 0.9990 - loss: 0.0104 - val_accuracy: 0.9333 - val_loss: 0.3734 - learning_rate: 2.5000e-04
    Epoch 16/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 40ms/step - accuracy: 0.9970 - loss: 0.0106 - val_accuracy: 0.9303 - val_loss: 0.3484 - learning_rate: 2.5000e-04
    Epoch 17/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 41ms/step - accuracy: 0.9990 - loss: 0.0085 - val_accuracy: 0.9364 - val_loss: 0.3769 - learning_rate: 2.5000e-04
    Epoch 18/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 40ms/step - accuracy: 0.9949 - loss: 0.0121 - val_accuracy: 0.9303 - val_loss: 0.3626 - learning_rate: 2.5000e-04
    Epoch 19/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 40ms/step - accuracy: 1.0000 - loss: 0.0053 - val_accuracy: 0.9273 - val_loss: 0.3804 - learning_rate: 2.5000e-04
    Epoch 20/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 40ms/step - accuracy: 1.0000 - loss: 0.0046 - val_accuracy: 0.9424 - val_loss: 0.3810 - learning_rate: 2.5000e-04
    Epoch 21/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 40ms/step - accuracy: 1.0000 - loss: 0.0047 - val_accuracy: 0.9333 - val_loss: 0.3812 - learning_rate: 2.5000e-04
    Epoch 22/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 40ms/step - accuracy: 0.9990 - loss: 0.0046 - val_accuracy: 0.9303 - val_loss: 0.3839 - learning_rate: 2.5000e-04
    Epoch 23/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 40ms/step - accuracy: 0.9970 - loss: 0.0076 - val_accuracy: 0.9273 - val_loss: 0.4250 - learning_rate: 2.5000e-04
    Epoch 24/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 40ms/step - accuracy: 1.0000 - loss: 0.0049 - val_accuracy: 0.9303 - val_loss: 0.3971 - learning_rate: 1.2500e-04
    Epoch 25/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 40ms/step - accuracy: 1.0000 - loss: 0.0039 - val_accuracy: 0.9242 - val_loss: 0.4002 - learning_rate: 1.2500e-04
    
    === Etapa 2: Fine-Tuning (50 épocas) ===
    🔓 Fine-tuning: descongeladas 20 camadas (BN congeladas)
    Epoch 1/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m23s[0m 136ms/step - accuracy: 0.9970 - loss: 0.0080 - val_accuracy: 0.9303 - val_loss: 0.4476 - learning_rate: 1.0000e-05
    Epoch 2/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 45ms/step - accuracy: 1.0000 - loss: 0.0017 - val_accuracy: 0.9333 - val_loss: 0.4354 - learning_rate: 1.0000e-05
    Epoch 3/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 44ms/step - accuracy: 1.0000 - loss: 0.0023 - val_accuracy: 0.9212 - val_loss: 0.4637 - learning_rate: 1.0000e-05
    Epoch 4/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 45ms/step - accuracy: 1.0000 - loss: 0.0024 - val_accuracy: 0.9152 - val_loss: 0.4711 - learning_rate: 1.0000e-05
    Epoch 5/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 45ms/step - accuracy: 1.0000 - loss: 8.1569e-04 - val_accuracy: 0.9212 - val_loss: 0.5220 - learning_rate: 1.0000e-05
    Epoch 6/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 45ms/step - accuracy: 1.0000 - loss: 0.0013 - val_accuracy: 0.9182 - val_loss: 0.5352 - learning_rate: 1.0000e-05
    Epoch 7/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 45ms/step - accuracy: 0.9990 - loss: 0.0019 - val_accuracy: 0.9182 - val_loss: 0.5374 - learning_rate: 5.0000e-06
    Epoch 8/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 45ms/step - accuracy: 1.0000 - loss: 9.7583e-04 - val_accuracy: 0.9152 - val_loss: 0.5214 - learning_rate: 5.0000e-06
    Epoch 9/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 45ms/step - accuracy: 0.9990 - loss: 0.0015 - val_accuracy: 0.9212 - val_loss: 0.4989 - learning_rate: 5.0000e-06
    🎯 Acurácia Validação: 0.9333 | Acurácia Teste: 0.9424
                   precision    recall  f1-score   support
    
         Anabaena       0.97      1.00      0.98        30
    Aphanizomenon       0.93      0.93      0.93        30
      Gymnodinium       0.93      0.93      0.93        30
          Karenia       0.94      1.00      0.97        30
      Microcystis       0.97      0.93      0.95        30
        Noctiluca       1.00      1.00      1.00        30
        Nodularia       0.86      0.80      0.83        30
           Nostoc       0.88      0.93      0.90        30
     Oscillatoria       0.90      0.90      0.90        30
     Prorocentrum       1.00      0.93      0.97        30
      Skeletonema       1.00      1.00      1.00        30
    
         accuracy                           0.94       330
        macro avg       0.94      0.94      0.94       330
     weighted avg       0.94      0.94      0.94       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_ResNet101_combined_batch8.keras
    
    ---- Batch Size: 16 ----
    
    === Etapa 1: Linear Probing (50 épocas) ===
    Epoch 1/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m21s[0m 245ms/step - accuracy: 0.6434 - loss: 1.2768 - val_accuracy: 0.8697 - val_loss: 0.4284 - learning_rate: 0.0010
    Epoch 2/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 71ms/step - accuracy: 0.8919 - loss: 0.3118 - val_accuracy: 0.8909 - val_loss: 0.3785 - learning_rate: 0.0010
    Epoch 3/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 69ms/step - accuracy: 0.9333 - loss: 0.1938 - val_accuracy: 0.8818 - val_loss: 0.4465 - learning_rate: 0.0010
    Epoch 4/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 71ms/step - accuracy: 0.9505 - loss: 0.1426 - val_accuracy: 0.8939 - val_loss: 0.3603 - learning_rate: 0.0010
    Epoch 5/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 71ms/step - accuracy: 0.9667 - loss: 0.0883 - val_accuracy: 0.9030 - val_loss: 0.4189 - learning_rate: 0.0010
    Epoch 6/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 70ms/step - accuracy: 0.9727 - loss: 0.0861 - val_accuracy: 0.8909 - val_loss: 0.4161 - learning_rate: 0.0010
    Epoch 7/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 71ms/step - accuracy: 0.9657 - loss: 0.0982 - val_accuracy: 0.9121 - val_loss: 0.3665 - learning_rate: 0.0010
    Epoch 8/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 70ms/step - accuracy: 0.9869 - loss: 0.0505 - val_accuracy: 0.9091 - val_loss: 0.4301 - learning_rate: 0.0010
    Epoch 9/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 71ms/step - accuracy: 0.9838 - loss: 0.0452 - val_accuracy: 0.9212 - val_loss: 0.3432 - learning_rate: 0.0010
    Epoch 10/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 70ms/step - accuracy: 0.9859 - loss: 0.0417 - val_accuracy: 0.9182 - val_loss: 0.3617 - learning_rate: 0.0010
    Epoch 11/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 70ms/step - accuracy: 0.9808 - loss: 0.0722 - val_accuracy: 0.9091 - val_loss: 0.5096 - learning_rate: 0.0010
    Epoch 12/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 71ms/step - accuracy: 0.9818 - loss: 0.0410 - val_accuracy: 0.9242 - val_loss: 0.4203 - learning_rate: 0.0010
    Epoch 13/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 70ms/step - accuracy: 0.9879 - loss: 0.0385 - val_accuracy: 0.9061 - val_loss: 0.4702 - learning_rate: 0.0010
    Epoch 14/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 70ms/step - accuracy: 0.9828 - loss: 0.0458 - val_accuracy: 0.8818 - val_loss: 0.5065 - learning_rate: 0.0010
    Epoch 15/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 70ms/step - accuracy: 0.9838 - loss: 0.0486 - val_accuracy: 0.9121 - val_loss: 0.4238 - learning_rate: 0.0010
    Epoch 16/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 70ms/step - accuracy: 0.9889 - loss: 0.0289 - val_accuracy: 0.9091 - val_loss: 0.4897 - learning_rate: 5.0000e-04
    Epoch 17/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 70ms/step - accuracy: 0.9909 - loss: 0.0207 - val_accuracy: 0.9242 - val_loss: 0.3849 - learning_rate: 5.0000e-04
    
    === Etapa 2: Fine-Tuning (50 épocas) ===
    🔓 Fine-tuning: descongeladas 20 camadas (BN congeladas)
    Epoch 1/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m23s[0m 247ms/step - accuracy: 0.9949 - loss: 0.0222 - val_accuracy: 0.9333 - val_loss: 0.3927 - learning_rate: 1.0000e-05
    Epoch 2/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 77ms/step - accuracy: 0.9939 - loss: 0.0169 - val_accuracy: 0.9242 - val_loss: 0.4107 - learning_rate: 1.0000e-05
    Epoch 3/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 78ms/step - accuracy: 0.9980 - loss: 0.0068 - val_accuracy: 0.9364 - val_loss: 0.4019 - learning_rate: 1.0000e-05
    Epoch 4/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 77ms/step - accuracy: 0.9990 - loss: 0.0060 - val_accuracy: 0.9333 - val_loss: 0.4276 - learning_rate: 1.0000e-05
    Epoch 5/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 77ms/step - accuracy: 0.9990 - loss: 0.0058 - val_accuracy: 0.9303 - val_loss: 0.4361 - learning_rate: 1.0000e-05
    Epoch 6/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 77ms/step - accuracy: 0.9960 - loss: 0.0087 - val_accuracy: 0.9273 - val_loss: 0.4577 - learning_rate: 1.0000e-05
    Epoch 7/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 77ms/step - accuracy: 0.9990 - loss: 0.0046 - val_accuracy: 0.9303 - val_loss: 0.4425 - learning_rate: 1.0000e-05
    Epoch 8/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 77ms/step - accuracy: 0.9990 - loss: 0.0049 - val_accuracy: 0.9303 - val_loss: 0.4322 - learning_rate: 5.0000e-06
    Epoch 9/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 77ms/step - accuracy: 0.9990 - loss: 0.0040 - val_accuracy: 0.9364 - val_loss: 0.4297 - learning_rate: 5.0000e-06
    Epoch 10/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 78ms/step - accuracy: 0.9990 - loss: 0.0033 - val_accuracy: 0.9394 - val_loss: 0.4415 - learning_rate: 5.0000e-06
    Epoch 11/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 77ms/step - accuracy: 0.9990 - loss: 0.0019 - val_accuracy: 0.9364 - val_loss: 0.4256 - learning_rate: 5.0000e-06
    Epoch 12/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 77ms/step - accuracy: 1.0000 - loss: 0.0022 - val_accuracy: 0.9333 - val_loss: 0.4299 - learning_rate: 5.0000e-06
    Epoch 13/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 77ms/step - accuracy: 1.0000 - loss: 0.0017 - val_accuracy: 0.9364 - val_loss: 0.4278 - learning_rate: 5.0000e-06
    Epoch 14/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 77ms/step - accuracy: 1.0000 - loss: 9.3767e-04 - val_accuracy: 0.9394 - val_loss: 0.4196 - learning_rate: 5.0000e-06
    Epoch 15/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 77ms/step - accuracy: 1.0000 - loss: 0.0011 - val_accuracy: 0.9394 - val_loss: 0.4254 - learning_rate: 2.5000e-06
    Epoch 16/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 77ms/step - accuracy: 1.0000 - loss: 9.8688e-04 - val_accuracy: 0.9394 - val_loss: 0.4261 - learning_rate: 2.5000e-06
    Epoch 17/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 77ms/step - accuracy: 0.9990 - loss: 0.0024 - val_accuracy: 0.9364 - val_loss: 0.4235 - learning_rate: 2.5000e-06
    🎯 Acurácia Validação: 0.9394 | Acurácia Teste: 0.9364
                   precision    recall  f1-score   support
    
         Anabaena       0.88      1.00      0.94        30
    Aphanizomenon       0.93      0.93      0.93        30
      Gymnodinium       0.93      0.90      0.92        30
          Karenia       0.97      1.00      0.98        30
      Microcystis       0.97      0.93      0.95        30
        Noctiluca       1.00      1.00      1.00        30
        Nodularia       0.92      0.80      0.86        30
           Nostoc       0.89      0.83      0.86        30
     Oscillatoria       0.85      0.93      0.89        30
     Prorocentrum       0.97      0.97      0.97        30
      Skeletonema       1.00      1.00      1.00        30
    
         accuracy                           0.94       330
        macro avg       0.94      0.94      0.94       330
     weighted avg       0.94      0.94      0.94       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_ResNet101_combined_batch16.keras
    
    ==================== Backbone: DenseNet121 ====================
    🔄 Pré-processando dados para DenseNet121...
    
    --- Abordagem: linear ---
    
    ---- Batch Size: 16 ----
    Epoch 1/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m49s[0m 538ms/step - accuracy: 0.5626 - loss: 1.3483 - val_accuracy: 0.8545 - val_loss: 0.5803 - learning_rate: 0.0010
    Epoch 2/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.8616 - loss: 0.4607 - val_accuracy: 0.8697 - val_loss: 0.4380 - learning_rate: 0.0010
    Epoch 3/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.8980 - loss: 0.3234 - val_accuracy: 0.8818 - val_loss: 0.3586 - learning_rate: 0.0010
    Epoch 4/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.9404 - loss: 0.2055 - val_accuracy: 0.9182 - val_loss: 0.3137 - learning_rate: 0.0010
    Epoch 5/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 36ms/step - accuracy: 0.9596 - loss: 0.1585 - val_accuracy: 0.8970 - val_loss: 0.3245 - learning_rate: 0.0010
    Epoch 6/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.9535 - loss: 0.1360 - val_accuracy: 0.9212 - val_loss: 0.2990 - learning_rate: 0.0010
    Epoch 7/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 36ms/step - accuracy: 0.9626 - loss: 0.1188 - val_accuracy: 0.9091 - val_loss: 0.2971 - learning_rate: 0.0010
    Epoch 8/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 36ms/step - accuracy: 0.9838 - loss: 0.0712 - val_accuracy: 0.8970 - val_loss: 0.3539 - learning_rate: 0.0010
    Epoch 9/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 36ms/step - accuracy: 0.9859 - loss: 0.0607 - val_accuracy: 0.9121 - val_loss: 0.3013 - learning_rate: 0.0010
    Epoch 10/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 36ms/step - accuracy: 0.9869 - loss: 0.0457 - val_accuracy: 0.9212 - val_loss: 0.2919 - learning_rate: 5.0000e-04
    Epoch 11/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.9919 - loss: 0.0392 - val_accuracy: 0.9121 - val_loss: 0.2978 - learning_rate: 5.0000e-04
    🎯 Acurácia Validação: 0.9212 | Acurácia Teste: 0.9212
                   precision    recall  f1-score   support
    
         Anabaena       0.86      1.00      0.92        30
    Aphanizomenon       1.00      0.80      0.89        30
      Gymnodinium       0.91      1.00      0.95        30
          Karenia       0.97      1.00      0.98        30
      Microcystis       0.97      0.97      0.97        30
        Noctiluca       1.00      0.97      0.98        30
        Nodularia       0.95      0.60      0.73        30
           Nostoc       0.96      0.87      0.91        30
     Oscillatoria       0.70      1.00      0.82        30
     Prorocentrum       1.00      0.93      0.97        30
      Skeletonema       0.97      1.00      0.98        30
    
         accuracy                           0.92       330
        macro avg       0.93      0.92      0.92       330
     weighted avg       0.93      0.92      0.92       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_DenseNet121_linear_batch16.keras
    
    ---- Batch Size: 32 ----
    Epoch 1/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m31s[0m 803ms/step - accuracy: 0.5152 - loss: 1.5085 - val_accuracy: 0.8273 - val_loss: 0.6373 - learning_rate: 0.0010
    Epoch 2/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 76ms/step - accuracy: 0.8253 - loss: 0.5100 - val_accuracy: 0.8424 - val_loss: 0.5078 - learning_rate: 0.0010
    Epoch 3/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 74ms/step - accuracy: 0.8838 - loss: 0.3425 - val_accuracy: 0.8848 - val_loss: 0.4090 - learning_rate: 0.0010
    Epoch 4/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 75ms/step - accuracy: 0.9303 - loss: 0.2319 - val_accuracy: 0.8879 - val_loss: 0.3810 - learning_rate: 0.0010
    Epoch 5/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 73ms/step - accuracy: 0.9394 - loss: 0.1879 - val_accuracy: 0.8879 - val_loss: 0.3501 - learning_rate: 0.0010
    Epoch 6/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 75ms/step - accuracy: 0.9535 - loss: 0.1573 - val_accuracy: 0.8909 - val_loss: 0.3362 - learning_rate: 0.0010
    Epoch 7/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 75ms/step - accuracy: 0.9626 - loss: 0.1366 - val_accuracy: 0.9061 - val_loss: 0.3307 - learning_rate: 0.0010
    Epoch 8/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 73ms/step - accuracy: 0.9707 - loss: 0.1123 - val_accuracy: 0.8939 - val_loss: 0.3085 - learning_rate: 0.0010
    Epoch 9/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 74ms/step - accuracy: 0.9768 - loss: 0.0998 - val_accuracy: 0.9182 - val_loss: 0.3115 - learning_rate: 0.0010
    Epoch 10/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 73ms/step - accuracy: 0.9788 - loss: 0.0749 - val_accuracy: 0.8939 - val_loss: 0.3302 - learning_rate: 0.0010
    Epoch 11/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 73ms/step - accuracy: 0.9848 - loss: 0.0614 - val_accuracy: 0.8970 - val_loss: 0.3735 - learning_rate: 0.0010
    Epoch 12/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 75ms/step - accuracy: 0.9869 - loss: 0.0567 - val_accuracy: 0.9212 - val_loss: 0.3406 - learning_rate: 0.0010
    Epoch 13/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 73ms/step - accuracy: 0.9869 - loss: 0.0477 - val_accuracy: 0.9030 - val_loss: 0.3616 - learning_rate: 0.0010
    Epoch 14/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 73ms/step - accuracy: 0.9889 - loss: 0.0446 - val_accuracy: 0.9152 - val_loss: 0.3392 - learning_rate: 0.0010
    Epoch 15/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 75ms/step - accuracy: 0.9970 - loss: 0.0289 - val_accuracy: 0.9273 - val_loss: 0.3305 - learning_rate: 0.0010
    Epoch 16/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 74ms/step - accuracy: 0.9919 - loss: 0.0374 - val_accuracy: 0.9121 - val_loss: 0.3769 - learning_rate: 0.0010
    Epoch 17/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 74ms/step - accuracy: 0.9919 - loss: 0.0363 - val_accuracy: 0.9121 - val_loss: 0.3453 - learning_rate: 0.0010
    Epoch 18/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 73ms/step - accuracy: 0.9939 - loss: 0.0249 - val_accuracy: 0.9152 - val_loss: 0.3422 - learning_rate: 0.0010
    Epoch 19/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 73ms/step - accuracy: 0.9980 - loss: 0.0182 - val_accuracy: 0.9242 - val_loss: 0.3039 - learning_rate: 5.0000e-04
    Epoch 20/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 73ms/step - accuracy: 0.9990 - loss: 0.0139 - val_accuracy: 0.9212 - val_loss: 0.3047 - learning_rate: 5.0000e-04
    🎯 Acurácia Validação: 0.9273 | Acurácia Teste: 0.9182
                   precision    recall  f1-score   support
    
         Anabaena       0.90      0.87      0.88        30
    Aphanizomenon       0.96      0.90      0.93        30
      Gymnodinium       0.94      0.97      0.95        30
          Karenia       1.00      0.90      0.95        30
      Microcystis       0.97      0.97      0.97        30
        Noctiluca       1.00      1.00      1.00        30
        Nodularia       0.77      0.77      0.77        30
           Nostoc       0.87      0.90      0.89        30
     Oscillatoria       0.90      0.87      0.88        30
     Prorocentrum       0.88      0.97      0.92        30
      Skeletonema       0.94      1.00      0.97        30
    
         accuracy                           0.92       330
        macro avg       0.92      0.92      0.92       330
     weighted avg       0.92      0.92      0.92       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_DenseNet121_linear_batch32.keras
    
    ---- Batch Size: 64 ----
    Epoch 1/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m34s[0m 956ms/step - accuracy: 0.4212 - loss: 1.8334 - val_accuracy: 0.7667 - val_loss: 0.8335 - learning_rate: 0.0010
    Epoch 2/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 144ms/step - accuracy: 0.7970 - loss: 0.6657 - val_accuracy: 0.8303 - val_loss: 0.5910 - learning_rate: 0.0010
    Epoch 3/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 143ms/step - accuracy: 0.8485 - loss: 0.4687 - val_accuracy: 0.8576 - val_loss: 0.4931 - learning_rate: 0.0010
    Epoch 4/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 140ms/step - accuracy: 0.8818 - loss: 0.3638 - val_accuracy: 0.8576 - val_loss: 0.4405 - learning_rate: 0.0010
    Epoch 5/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 144ms/step - accuracy: 0.9364 - loss: 0.2425 - val_accuracy: 0.8848 - val_loss: 0.3780 - learning_rate: 0.0010
    Epoch 6/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 144ms/step - accuracy: 0.9475 - loss: 0.1806 - val_accuracy: 0.8879 - val_loss: 0.3684 - learning_rate: 0.0010
    Epoch 7/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 141ms/step - accuracy: 0.9616 - loss: 0.1517 - val_accuracy: 0.8879 - val_loss: 0.3590 - learning_rate: 0.0010
    Epoch 8/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 141ms/step - accuracy: 0.9707 - loss: 0.1262 - val_accuracy: 0.8879 - val_loss: 0.3513 - learning_rate: 0.0010
    Epoch 9/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 144ms/step - accuracy: 0.9697 - loss: 0.1131 - val_accuracy: 0.9121 - val_loss: 0.3348 - learning_rate: 0.0010
    Epoch 10/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 141ms/step - accuracy: 0.9798 - loss: 0.0901 - val_accuracy: 0.9091 - val_loss: 0.3293 - learning_rate: 0.0010
    Epoch 11/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 144ms/step - accuracy: 0.9798 - loss: 0.0784 - val_accuracy: 0.9273 - val_loss: 0.3035 - learning_rate: 0.0010
    Epoch 12/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 140ms/step - accuracy: 0.9919 - loss: 0.0566 - val_accuracy: 0.9121 - val_loss: 0.3179 - learning_rate: 0.0010
    Epoch 13/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 140ms/step - accuracy: 0.9909 - loss: 0.0552 - val_accuracy: 0.9152 - val_loss: 0.3146 - learning_rate: 0.0010
    Epoch 14/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 141ms/step - accuracy: 0.9869 - loss: 0.0529 - val_accuracy: 0.9212 - val_loss: 0.3055 - learning_rate: 0.0010
    Epoch 15/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 140ms/step - accuracy: 0.9939 - loss: 0.0443 - val_accuracy: 0.9212 - val_loss: 0.3054 - learning_rate: 5.0000e-04
    Epoch 16/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 140ms/step - accuracy: 0.9960 - loss: 0.0314 - val_accuracy: 0.9152 - val_loss: 0.3143 - learning_rate: 5.0000e-04
    🎯 Acurácia Validação: 0.9273 | Acurácia Teste: 0.9273
                   precision    recall  f1-score   support
    
         Anabaena       0.85      0.93      0.89        30
    Aphanizomenon       0.96      0.87      0.91        30
      Gymnodinium       0.94      1.00      0.97        30
          Karenia       0.97      1.00      0.98        30
      Microcystis       1.00      0.97      0.98        30
        Noctiluca       0.97      1.00      0.98        30
        Nodularia       0.88      0.70      0.78        30
           Nostoc       0.96      0.87      0.91        30
     Oscillatoria       0.81      0.97      0.88        30
     Prorocentrum       1.00      0.90      0.95        30
      Skeletonema       0.91      1.00      0.95        30
    
         accuracy                           0.93       330
        macro avg       0.93      0.93      0.93       330
     weighted avg       0.93      0.93      0.93       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_DenseNet121_linear_batch64.keras
    
    --- Abordagem: fine_tune ---
    
    ---- Batch Size: 8 ----
    🔓 Fine-tuning: descongeladas 20 camadas (BN congeladas)
    Epoch 1/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m47s[0m 252ms/step - accuracy: 0.1071 - loss: 2.7777 - val_accuracy: 0.2061 - val_loss: 2.2520 - learning_rate: 1.0000e-05
    Epoch 2/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.1970 - loss: 2.3835 - val_accuracy: 0.3030 - val_loss: 2.0302 - learning_rate: 1.0000e-05
    Epoch 3/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.2404 - loss: 2.2449 - val_accuracy: 0.4061 - val_loss: 1.8296 - learning_rate: 1.0000e-05
    Epoch 4/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.2990 - loss: 2.0082 - val_accuracy: 0.5121 - val_loss: 1.6493 - learning_rate: 1.0000e-05
    Epoch 5/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.3899 - loss: 1.7972 - val_accuracy: 0.6000 - val_loss: 1.4825 - learning_rate: 1.0000e-05
    Epoch 6/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.4566 - loss: 1.6327 - val_accuracy: 0.6515 - val_loss: 1.3391 - learning_rate: 1.0000e-05
    Epoch 7/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.5283 - loss: 1.4644 - val_accuracy: 0.6909 - val_loss: 1.2097 - learning_rate: 1.0000e-05
    Epoch 8/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.5828 - loss: 1.3097 - val_accuracy: 0.7303 - val_loss: 1.0988 - learning_rate: 1.0000e-05
    Epoch 9/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 20ms/step - accuracy: 0.6273 - loss: 1.2041 - val_accuracy: 0.7727 - val_loss: 1.0043 - learning_rate: 1.0000e-05
    Epoch 10/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.6495 - loss: 1.1014 - val_accuracy: 0.7818 - val_loss: 0.9289 - learning_rate: 1.0000e-05
    Epoch 11/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.6535 - loss: 1.0695 - val_accuracy: 0.7939 - val_loss: 0.8601 - learning_rate: 1.0000e-05
    Epoch 12/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.7172 - loss: 0.9085 - val_accuracy: 0.7970 - val_loss: 0.8040 - learning_rate: 1.0000e-05
    Epoch 13/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.7424 - loss: 0.8323 - val_accuracy: 0.8121 - val_loss: 0.7599 - learning_rate: 1.0000e-05
    Epoch 14/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.7626 - loss: 0.7730 - val_accuracy: 0.8152 - val_loss: 0.7149 - learning_rate: 1.0000e-05
    Epoch 15/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.7667 - loss: 0.7542 - val_accuracy: 0.8212 - val_loss: 0.6829 - learning_rate: 1.0000e-05
    Epoch 16/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.7717 - loss: 0.7000 - val_accuracy: 0.8273 - val_loss: 0.6508 - learning_rate: 1.0000e-05
    Epoch 17/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.8051 - loss: 0.6329 - val_accuracy: 0.8364 - val_loss: 0.6222 - learning_rate: 1.0000e-05
    Epoch 18/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.8101 - loss: 0.5964 - val_accuracy: 0.8364 - val_loss: 0.5990 - learning_rate: 1.0000e-05
    Epoch 19/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 19ms/step - accuracy: 0.8384 - loss: 0.5344 - val_accuracy: 0.8333 - val_loss: 0.5820 - learning_rate: 1.0000e-05
    Epoch 20/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 20ms/step - accuracy: 0.8465 - loss: 0.5123 - val_accuracy: 0.8424 - val_loss: 0.5583 - learning_rate: 1.0000e-05
    Epoch 21/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.8566 - loss: 0.4690 - val_accuracy: 0.8424 - val_loss: 0.5436 - learning_rate: 1.0000e-05
    Epoch 22/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 20ms/step - accuracy: 0.8535 - loss: 0.4790 - val_accuracy: 0.8515 - val_loss: 0.5245 - learning_rate: 1.0000e-05
    Epoch 23/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.8626 - loss: 0.4525 - val_accuracy: 0.8545 - val_loss: 0.5088 - learning_rate: 1.0000e-05
    Epoch 24/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.8758 - loss: 0.4273 - val_accuracy: 0.8545 - val_loss: 0.4966 - learning_rate: 1.0000e-05
    Epoch 25/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.8768 - loss: 0.4115 - val_accuracy: 0.8576 - val_loss: 0.4829 - learning_rate: 1.0000e-05
    Epoch 26/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 20ms/step - accuracy: 0.8879 - loss: 0.3787 - val_accuracy: 0.8636 - val_loss: 0.4706 - learning_rate: 1.0000e-05
    Epoch 27/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.8818 - loss: 0.3763 - val_accuracy: 0.8606 - val_loss: 0.4662 - learning_rate: 1.0000e-05
    Epoch 28/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.8859 - loss: 0.3539 - val_accuracy: 0.8576 - val_loss: 0.4633 - learning_rate: 1.0000e-05
    Epoch 29/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.9020 - loss: 0.3374 - val_accuracy: 0.8667 - val_loss: 0.4482 - learning_rate: 1.0000e-05
    Epoch 30/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.9091 - loss: 0.3076 - val_accuracy: 0.8697 - val_loss: 0.4337 - learning_rate: 1.0000e-05
    Epoch 31/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.9192 - loss: 0.2918 - val_accuracy: 0.8788 - val_loss: 0.4233 - learning_rate: 1.0000e-05
    Epoch 32/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 19ms/step - accuracy: 0.9101 - loss: 0.2883 - val_accuracy: 0.8697 - val_loss: 0.4205 - learning_rate: 1.0000e-05
    Epoch 33/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 19ms/step - accuracy: 0.9202 - loss: 0.2798 - val_accuracy: 0.8667 - val_loss: 0.4113 - learning_rate: 1.0000e-05
    Epoch 34/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 19ms/step - accuracy: 0.9212 - loss: 0.2548 - val_accuracy: 0.8758 - val_loss: 0.4101 - learning_rate: 1.0000e-05
    Epoch 35/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 20ms/step - accuracy: 0.9263 - loss: 0.2397 - val_accuracy: 0.8818 - val_loss: 0.3998 - learning_rate: 1.0000e-05
    Epoch 36/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.9404 - loss: 0.2172 - val_accuracy: 0.8848 - val_loss: 0.3970 - learning_rate: 1.0000e-05
    Epoch 37/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.9404 - loss: 0.2122 - val_accuracy: 0.8818 - val_loss: 0.3857 - learning_rate: 1.0000e-05
    Epoch 38/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.9475 - loss: 0.2121 - val_accuracy: 0.8848 - val_loss: 0.3808 - learning_rate: 1.0000e-05
    Epoch 39/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.9364 - loss: 0.2065 - val_accuracy: 0.8848 - val_loss: 0.3795 - learning_rate: 1.0000e-05
    Epoch 40/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.9475 - loss: 0.1879 - val_accuracy: 0.8909 - val_loss: 0.3738 - learning_rate: 1.0000e-05
    Epoch 41/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 19ms/step - accuracy: 0.9495 - loss: 0.1856 - val_accuracy: 0.8909 - val_loss: 0.3606 - learning_rate: 1.0000e-05
    Epoch 42/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.9566 - loss: 0.1613 - val_accuracy: 0.8909 - val_loss: 0.3621 - learning_rate: 1.0000e-05
    Epoch 43/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.9495 - loss: 0.1627 - val_accuracy: 0.8879 - val_loss: 0.3615 - learning_rate: 1.0000e-05
    Epoch 44/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.9616 - loss: 0.1558 - val_accuracy: 0.8970 - val_loss: 0.3443 - learning_rate: 1.0000e-05
    Epoch 45/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.9626 - loss: 0.1528 - val_accuracy: 0.8879 - val_loss: 0.3521 - learning_rate: 1.0000e-05
    Epoch 46/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 19ms/step - accuracy: 0.9636 - loss: 0.1427 - val_accuracy: 0.8939 - val_loss: 0.3463 - learning_rate: 1.0000e-05
    Epoch 47/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.9606 - loss: 0.1393 - val_accuracy: 0.8970 - val_loss: 0.3414 - learning_rate: 1.0000e-05
    Epoch 48/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.9657 - loss: 0.1264 - val_accuracy: 0.8939 - val_loss: 0.3471 - learning_rate: 1.0000e-05
    Epoch 49/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 19ms/step - accuracy: 0.9687 - loss: 0.1255 - val_accuracy: 0.8909 - val_loss: 0.3399 - learning_rate: 5.0000e-06
    Epoch 50/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 19ms/step - accuracy: 0.9636 - loss: 0.1219 - val_accuracy: 0.8909 - val_loss: 0.3340 - learning_rate: 5.0000e-06
    Epoch 51/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 20ms/step - accuracy: 0.9737 - loss: 0.1180 - val_accuracy: 0.9000 - val_loss: 0.3346 - learning_rate: 5.0000e-06
    Epoch 52/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 19ms/step - accuracy: 0.9707 - loss: 0.1051 - val_accuracy: 0.9000 - val_loss: 0.3317 - learning_rate: 5.0000e-06
    Epoch 53/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 19ms/step - accuracy: 0.9707 - loss: 0.1156 - val_accuracy: 0.8939 - val_loss: 0.3328 - learning_rate: 5.0000e-06
    Epoch 54/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.9697 - loss: 0.1119 - val_accuracy: 0.9000 - val_loss: 0.3345 - learning_rate: 5.0000e-06
    Epoch 55/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.9747 - loss: 0.1140 - val_accuracy: 0.8970 - val_loss: 0.3257 - learning_rate: 5.0000e-06
    Epoch 56/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.9818 - loss: 0.1013 - val_accuracy: 0.8970 - val_loss: 0.3253 - learning_rate: 2.5000e-06
    Epoch 57/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.9737 - loss: 0.1004 - val_accuracy: 0.9000 - val_loss: 0.3283 - learning_rate: 2.5000e-06
    Epoch 58/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.9697 - loss: 0.1093 - val_accuracy: 0.9000 - val_loss: 0.3271 - learning_rate: 2.5000e-06
    🎯 Acurácia Validação: 0.9000 | Acurácia Teste: 0.9242
                   precision    recall  f1-score   support
    
         Anabaena       0.94      1.00      0.97        30
    Aphanizomenon       0.93      0.87      0.90        30
      Gymnodinium       0.91      1.00      0.95        30
          Karenia       1.00      0.97      0.98        30
      Microcystis       1.00      0.97      0.98        30
        Noctiluca       1.00      1.00      1.00        30
        Nodularia       0.80      0.67      0.73        30
           Nostoc       0.93      0.90      0.92        30
     Oscillatoria       0.71      0.83      0.77        30
     Prorocentrum       1.00      0.97      0.98        30
      Skeletonema       0.97      1.00      0.98        30
    
         accuracy                           0.92       330
        macro avg       0.93      0.92      0.92       330
     weighted avg       0.93      0.92      0.92       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_DenseNet121_fine_tune_batch8.keras
    
    ---- Batch Size: 16 ----
    🔓 Fine-tuning: descongeladas 20 camadas (BN congeladas)
    Epoch 1/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m24s[0m 258ms/step - accuracy: 0.1081 - loss: 3.0129 - val_accuracy: 0.1212 - val_loss: 2.4963 - learning_rate: 1.0000e-05
    Epoch 2/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.1273 - loss: 2.6607 - val_accuracy: 0.1636 - val_loss: 2.2808 - learning_rate: 1.0000e-05
    Epoch 3/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.1495 - loss: 2.4678 - val_accuracy: 0.2879 - val_loss: 2.1170 - learning_rate: 1.0000e-05
    Epoch 4/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.2293 - loss: 2.2981 - val_accuracy: 0.3909 - val_loss: 1.9742 - learning_rate: 1.0000e-05
    Epoch 5/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 39ms/step - accuracy: 0.2859 - loss: 2.1315 - val_accuracy: 0.4727 - val_loss: 1.8472 - learning_rate: 1.0000e-05
    Epoch 6/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.3263 - loss: 1.9901 - val_accuracy: 0.5455 - val_loss: 1.7264 - learning_rate: 1.0000e-05
    Epoch 7/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.3778 - loss: 1.8014 - val_accuracy: 0.5939 - val_loss: 1.6106 - learning_rate: 1.0000e-05
    Epoch 8/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.4071 - loss: 1.7602 - val_accuracy: 0.6273 - val_loss: 1.5018 - learning_rate: 1.0000e-05
    Epoch 9/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.4697 - loss: 1.6123 - val_accuracy: 0.6545 - val_loss: 1.4011 - learning_rate: 1.0000e-05
    Epoch 10/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.5263 - loss: 1.4911 - val_accuracy: 0.6758 - val_loss: 1.3052 - learning_rate: 1.0000e-05
    Epoch 11/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.5667 - loss: 1.3995 - val_accuracy: 0.7030 - val_loss: 1.2185 - learning_rate: 1.0000e-05
    Epoch 12/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.5747 - loss: 1.3172 - val_accuracy: 0.7394 - val_loss: 1.1357 - learning_rate: 1.0000e-05
    Epoch 13/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.6101 - loss: 1.2326 - val_accuracy: 0.7485 - val_loss: 1.0591 - learning_rate: 1.0000e-05
    Epoch 14/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.6586 - loss: 1.1025 - val_accuracy: 0.7545 - val_loss: 0.9931 - learning_rate: 1.0000e-05
    Epoch 15/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.6828 - loss: 1.0465 - val_accuracy: 0.7636 - val_loss: 0.9367 - learning_rate: 1.0000e-05
    Epoch 16/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.7040 - loss: 0.9945 - val_accuracy: 0.7727 - val_loss: 0.8852 - learning_rate: 1.0000e-05
    Epoch 17/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.7131 - loss: 0.9624 - val_accuracy: 0.7818 - val_loss: 0.8388 - learning_rate: 1.0000e-05
    Epoch 18/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.7232 - loss: 0.8834 - val_accuracy: 0.7879 - val_loss: 0.7961 - learning_rate: 1.0000e-05
    Epoch 19/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.7343 - loss: 0.8502 - val_accuracy: 0.7909 - val_loss: 0.7622 - learning_rate: 1.0000e-05
    Epoch 20/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.7465 - loss: 0.8095 - val_accuracy: 0.7970 - val_loss: 0.7286 - learning_rate: 1.0000e-05
    Epoch 21/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.7980 - loss: 0.7091 - val_accuracy: 0.7879 - val_loss: 0.6990 - learning_rate: 1.0000e-05
    Epoch 22/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.7727 - loss: 0.7334 - val_accuracy: 0.7970 - val_loss: 0.6765 - learning_rate: 1.0000e-05
    Epoch 23/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.8030 - loss: 0.6627 - val_accuracy: 0.7970 - val_loss: 0.6479 - learning_rate: 1.0000e-05
    Epoch 24/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.7990 - loss: 0.6403 - val_accuracy: 0.8091 - val_loss: 0.6272 - learning_rate: 1.0000e-05
    Epoch 25/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.8192 - loss: 0.6080 - val_accuracy: 0.8182 - val_loss: 0.6050 - learning_rate: 1.0000e-05
    Epoch 26/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.8343 - loss: 0.5633 - val_accuracy: 0.8152 - val_loss: 0.5853 - learning_rate: 1.0000e-05
    Epoch 27/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.8182 - loss: 0.5835 - val_accuracy: 0.8212 - val_loss: 0.5702 - learning_rate: 1.0000e-05
    Epoch 28/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.8455 - loss: 0.5279 - val_accuracy: 0.8212 - val_loss: 0.5530 - learning_rate: 1.0000e-05
    Epoch 29/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.8576 - loss: 0.4731 - val_accuracy: 0.8364 - val_loss: 0.5389 - learning_rate: 1.0000e-05
    Epoch 30/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.8495 - loss: 0.5015 - val_accuracy: 0.8273 - val_loss: 0.5262 - learning_rate: 1.0000e-05
    Epoch 31/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.8576 - loss: 0.4782 - val_accuracy: 0.8273 - val_loss: 0.5146 - learning_rate: 1.0000e-05
    Epoch 32/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.8778 - loss: 0.4359 - val_accuracy: 0.8303 - val_loss: 0.5010 - learning_rate: 1.0000e-05
    Epoch 33/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.8657 - loss: 0.4343 - val_accuracy: 0.8364 - val_loss: 0.4928 - learning_rate: 1.0000e-05
    Epoch 34/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.8768 - loss: 0.4194 - val_accuracy: 0.8455 - val_loss: 0.4857 - learning_rate: 5.0000e-06
    Epoch 35/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.8848 - loss: 0.4056 - val_accuracy: 0.8364 - val_loss: 0.4840 - learning_rate: 5.0000e-06
    Epoch 36/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.8919 - loss: 0.3855 - val_accuracy: 0.8455 - val_loss: 0.4776 - learning_rate: 5.0000e-06
    Epoch 37/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.8747 - loss: 0.4093 - val_accuracy: 0.8515 - val_loss: 0.4735 - learning_rate: 5.0000e-06
    Epoch 38/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.8828 - loss: 0.3801 - val_accuracy: 0.8455 - val_loss: 0.4690 - learning_rate: 5.0000e-06
    Epoch 39/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.9040 - loss: 0.3510 - val_accuracy: 0.8485 - val_loss: 0.4618 - learning_rate: 5.0000e-06
    Epoch 40/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.9030 - loss: 0.3602 - val_accuracy: 0.8545 - val_loss: 0.4568 - learning_rate: 5.0000e-06
    Epoch 41/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.9020 - loss: 0.3478 - val_accuracy: 0.8606 - val_loss: 0.4566 - learning_rate: 5.0000e-06
    Epoch 42/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.8899 - loss: 0.3457 - val_accuracy: 0.8636 - val_loss: 0.4522 - learning_rate: 5.0000e-06
    Epoch 43/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.9030 - loss: 0.3304 - val_accuracy: 0.8636 - val_loss: 0.4491 - learning_rate: 5.0000e-06
    Epoch 44/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.8960 - loss: 0.3581 - val_accuracy: 0.8697 - val_loss: 0.4474 - learning_rate: 5.0000e-06
    Epoch 45/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.9192 - loss: 0.3197 - val_accuracy: 0.8727 - val_loss: 0.4420 - learning_rate: 5.0000e-06
    Epoch 46/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.9081 - loss: 0.3190 - val_accuracy: 0.8727 - val_loss: 0.4384 - learning_rate: 5.0000e-06
    Epoch 47/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.9071 - loss: 0.3073 - val_accuracy: 0.8667 - val_loss: 0.4379 - learning_rate: 5.0000e-06
    Epoch 48/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.9121 - loss: 0.2982 - val_accuracy: 0.8697 - val_loss: 0.4339 - learning_rate: 5.0000e-06
    Epoch 49/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.9313 - loss: 0.2838 - val_accuracy: 0.8697 - val_loss: 0.4296 - learning_rate: 5.0000e-06
    Epoch 50/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.9212 - loss: 0.3012 - val_accuracy: 0.8667 - val_loss: 0.4277 - learning_rate: 2.5000e-06
    Epoch 51/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.9182 - loss: 0.2961 - val_accuracy: 0.8697 - val_loss: 0.4261 - learning_rate: 2.5000e-06
    Epoch 52/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.9172 - loss: 0.3062 - val_accuracy: 0.8727 - val_loss: 0.4239 - learning_rate: 2.5000e-06
    🎯 Acurácia Validação: 0.8727 | Acurácia Teste: 0.9152
                   precision    recall  f1-score   support
    
         Anabaena       0.88      0.93      0.90        30
    Aphanizomenon       0.90      0.87      0.88        30
      Gymnodinium       0.94      0.97      0.95        30
          Karenia       1.00      1.00      1.00        30
      Microcystis       1.00      0.97      0.98        30
        Noctiluca       0.94      1.00      0.97        30
        Nodularia       0.78      0.60      0.68        30
           Nostoc       0.96      0.90      0.93        30
     Oscillatoria       0.77      0.90      0.83        30
     Prorocentrum       0.97      0.93      0.95        30
      Skeletonema       0.94      1.00      0.97        30
    
         accuracy                           0.92       330
        macro avg       0.92      0.92      0.91       330
     weighted avg       0.92      0.92      0.91       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_DenseNet121_fine_tune_batch16.keras
    
    --- Abordagem: combined ---
    
    ---- Batch Size: 8 ----
    
    === Etapa 1: Linear Probing (50 épocas) ===
    Epoch 1/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m22s[0m 120ms/step - accuracy: 0.6020 - loss: 1.2543 - val_accuracy: 0.8364 - val_loss: 0.5497 - learning_rate: 0.0010
    Epoch 2/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.8404 - loss: 0.4985 - val_accuracy: 0.8576 - val_loss: 0.4862 - learning_rate: 0.0010
    Epoch 3/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 19ms/step - accuracy: 0.9000 - loss: 0.3166 - val_accuracy: 0.8939 - val_loss: 0.3464 - learning_rate: 0.0010
    Epoch 4/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 19ms/step - accuracy: 0.9263 - loss: 0.2269 - val_accuracy: 0.8939 - val_loss: 0.3507 - learning_rate: 0.0010
    Epoch 5/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 19ms/step - accuracy: 0.9374 - loss: 0.2123 - val_accuracy: 0.9000 - val_loss: 0.3728 - learning_rate: 0.0010
    Epoch 6/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.9677 - loss: 0.1158 - val_accuracy: 0.9091 - val_loss: 0.3191 - learning_rate: 0.0010
    Epoch 7/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 19ms/step - accuracy: 0.9687 - loss: 0.0976 - val_accuracy: 0.9061 - val_loss: 0.3544 - learning_rate: 0.0010
    Epoch 8/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 19ms/step - accuracy: 0.9747 - loss: 0.0913 - val_accuracy: 0.9030 - val_loss: 0.3670 - learning_rate: 0.0010
    Epoch 9/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.9717 - loss: 0.0768 - val_accuracy: 0.9242 - val_loss: 0.3116 - learning_rate: 0.0010
    Epoch 10/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 19ms/step - accuracy: 0.9848 - loss: 0.0540 - val_accuracy: 0.8879 - val_loss: 0.4152 - learning_rate: 0.0010
    Epoch 11/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 19ms/step - accuracy: 0.9727 - loss: 0.0773 - val_accuracy: 0.9152 - val_loss: 0.2841 - learning_rate: 0.0010
    Epoch 12/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 19ms/step - accuracy: 0.9727 - loss: 0.0752 - val_accuracy: 0.8939 - val_loss: 0.4505 - learning_rate: 0.0010
    Epoch 13/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 19ms/step - accuracy: 0.9848 - loss: 0.0434 - val_accuracy: 0.9212 - val_loss: 0.3265 - learning_rate: 5.0000e-04
    Epoch 14/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 19ms/step - accuracy: 0.9949 - loss: 0.0226 - val_accuracy: 0.9182 - val_loss: 0.3534 - learning_rate: 5.0000e-04
    
    === Etapa 2: Fine-Tuning (50 épocas) ===
    🔓 Fine-tuning: descongeladas 20 camadas (BN congeladas)
    Epoch 1/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m23s[0m 129ms/step - accuracy: 0.9869 - loss: 0.0552 - val_accuracy: 0.9273 - val_loss: 0.3128 - learning_rate: 1.0000e-05
    Epoch 2/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.9889 - loss: 0.0448 - val_accuracy: 0.9242 - val_loss: 0.3149 - learning_rate: 1.0000e-05
    Epoch 3/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.9848 - loss: 0.0441 - val_accuracy: 0.9182 - val_loss: 0.3196 - learning_rate: 1.0000e-05
    Epoch 4/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.9859 - loss: 0.0448 - val_accuracy: 0.9212 - val_loss: 0.3204 - learning_rate: 1.0000e-05
    Epoch 5/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 20ms/step - accuracy: 0.9899 - loss: 0.0366 - val_accuracy: 0.9212 - val_loss: 0.3124 - learning_rate: 1.0000e-05
    Epoch 6/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.9939 - loss: 0.0309 - val_accuracy: 0.9212 - val_loss: 0.3170 - learning_rate: 5.0000e-06
    Epoch 7/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.9879 - loss: 0.0348 - val_accuracy: 0.9212 - val_loss: 0.3130 - learning_rate: 5.0000e-06
    Epoch 8/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 20ms/step - accuracy: 0.9919 - loss: 0.0308 - val_accuracy: 0.9212 - val_loss: 0.3158 - learning_rate: 5.0000e-06
    🎯 Acurácia Validação: 0.9273 | Acurácia Teste: 0.9182
                   precision    recall  f1-score   support
    
         Anabaena       0.90      0.93      0.92        30
    Aphanizomenon       0.96      0.90      0.93        30
      Gymnodinium       0.94      1.00      0.97        30
          Karenia       0.97      0.93      0.95        30
      Microcystis       1.00      0.97      0.98        30
        Noctiluca       0.97      1.00      0.98        30
        Nodularia       0.83      0.63      0.72        30
           Nostoc       0.90      0.87      0.88        30
     Oscillatoria       0.76      0.93      0.84        30
     Prorocentrum       0.93      0.93      0.93        30
      Skeletonema       0.97      1.00      0.98        30
    
         accuracy                           0.92       330
        macro avg       0.92      0.92      0.92       330
     weighted avg       0.92      0.92      0.92       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_DenseNet121_combined_batch8.keras
    
    ---- Batch Size: 16 ----
    
    === Etapa 1: Linear Probing (50 épocas) ===
    Epoch 1/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m23s[0m 250ms/step - accuracy: 0.5677 - loss: 1.3834 - val_accuracy: 0.8030 - val_loss: 0.6257 - learning_rate: 0.0010
    Epoch 2/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.8455 - loss: 0.4829 - val_accuracy: 0.8697 - val_loss: 0.4109 - learning_rate: 0.0010
    Epoch 3/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.8980 - loss: 0.3116 - val_accuracy: 0.8939 - val_loss: 0.3501 - learning_rate: 0.0010
    Epoch 4/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.9343 - loss: 0.2163 - val_accuracy: 0.8818 - val_loss: 0.3475 - learning_rate: 0.0010
    Epoch 5/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 36ms/step - accuracy: 0.9505 - loss: 0.1706 - val_accuracy: 0.8909 - val_loss: 0.3634 - learning_rate: 0.0010
    Epoch 6/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.9556 - loss: 0.1523 - val_accuracy: 0.9333 - val_loss: 0.2598 - learning_rate: 0.0010
    Epoch 7/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 36ms/step - accuracy: 0.9798 - loss: 0.0834 - val_accuracy: 0.9091 - val_loss: 0.3175 - learning_rate: 0.0010
    Epoch 8/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.9808 - loss: 0.0741 - val_accuracy: 0.9212 - val_loss: 0.2923 - learning_rate: 0.0010
    Epoch 9/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.9798 - loss: 0.0673 - val_accuracy: 0.9000 - val_loss: 0.3204 - learning_rate: 0.0010
    Epoch 10/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.9939 - loss: 0.0394 - val_accuracy: 0.9121 - val_loss: 0.3192 - learning_rate: 5.0000e-04
    Epoch 11/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.9919 - loss: 0.0379 - val_accuracy: 0.9091 - val_loss: 0.3068 - learning_rate: 5.0000e-04
    
    === Etapa 2: Fine-Tuning (50 épocas) ===
    🔓 Fine-tuning: descongeladas 20 camadas (BN congeladas)
    Epoch 1/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m24s[0m 244ms/step - accuracy: 0.9727 - loss: 0.0913 - val_accuracy: 0.9303 - val_loss: 0.2615 - learning_rate: 1.0000e-05
    Epoch 2/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.9778 - loss: 0.0806 - val_accuracy: 0.9333 - val_loss: 0.2651 - learning_rate: 1.0000e-05
    Epoch 3/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.9848 - loss: 0.0754 - val_accuracy: 0.9333 - val_loss: 0.2681 - learning_rate: 1.0000e-05
    Epoch 4/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.9828 - loss: 0.0689 - val_accuracy: 0.9303 - val_loss: 0.2642 - learning_rate: 1.0000e-05
    Epoch 5/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.9879 - loss: 0.0590 - val_accuracy: 0.9394 - val_loss: 0.2688 - learning_rate: 1.0000e-05
    Epoch 6/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.9859 - loss: 0.0671 - val_accuracy: 0.9303 - val_loss: 0.2644 - learning_rate: 1.0000e-05
    Epoch 7/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.9879 - loss: 0.0632 - val_accuracy: 0.9333 - val_loss: 0.2675 - learning_rate: 1.0000e-05
    Epoch 8/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.9899 - loss: 0.0600 - val_accuracy: 0.9364 - val_loss: 0.2642 - learning_rate: 1.0000e-05
    Epoch 9/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.9889 - loss: 0.0596 - val_accuracy: 0.9333 - val_loss: 0.2627 - learning_rate: 1.0000e-05
    Epoch 10/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.9899 - loss: 0.0626 - val_accuracy: 0.9364 - val_loss: 0.2651 - learning_rate: 5.0000e-06
    Epoch 11/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.9899 - loss: 0.0525 - val_accuracy: 0.9364 - val_loss: 0.2642 - learning_rate: 5.0000e-06
    Epoch 12/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 37ms/step - accuracy: 0.9939 - loss: 0.0457 - val_accuracy: 0.9364 - val_loss: 0.2627 - learning_rate: 5.0000e-06
    🎯 Acurácia Validação: 0.9394 | Acurácia Teste: 0.9333
                   precision    recall  f1-score   support
    
         Anabaena       0.88      0.97      0.92        30
    Aphanizomenon       0.96      0.90      0.93        30
      Gymnodinium       0.94      1.00      0.97        30
          Karenia       1.00      1.00      1.00        30
      Microcystis       1.00      0.97      0.98        30
        Noctiluca       0.97      1.00      0.98        30
        Nodularia       0.90      0.63      0.75        30
           Nostoc       0.96      0.87      0.91        30
     Oscillatoria       0.76      0.97      0.85        30
     Prorocentrum       1.00      0.97      0.98        30
      Skeletonema       0.94      1.00      0.97        30
    
         accuracy                           0.93       330
        macro avg       0.94      0.93      0.93       330
     weighted avg       0.94      0.93      0.93       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_DenseNet121_combined_batch16.keras
    
    ==================== Backbone: EfficientNetB0 ====================
    🔄 Pré-processando dados para EfficientNetB0...
    
    --- Abordagem: linear ---
    
    ---- Batch Size: 16 ----
    Epoch 1/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m30s[0m 313ms/step - accuracy: 0.7162 - loss: 0.9097 - val_accuracy: 0.8788 - val_loss: 0.4386 - learning_rate: 0.0010
    Epoch 2/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 20ms/step - accuracy: 0.9202 - loss: 0.2653 - val_accuracy: 0.8939 - val_loss: 0.3664 - learning_rate: 0.0010
    Epoch 3/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 19ms/step - accuracy: 0.9556 - loss: 0.1548 - val_accuracy: 0.9030 - val_loss: 0.3447 - learning_rate: 0.0010
    Epoch 4/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 20ms/step - accuracy: 0.9646 - loss: 0.1079 - val_accuracy: 0.9061 - val_loss: 0.3431 - learning_rate: 0.0010
    Epoch 5/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 20ms/step - accuracy: 0.9758 - loss: 0.0803 - val_accuracy: 0.9152 - val_loss: 0.3676 - learning_rate: 0.0010
    Epoch 6/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 20ms/step - accuracy: 0.9848 - loss: 0.0503 - val_accuracy: 0.9121 - val_loss: 0.3415 - learning_rate: 0.0010
    Epoch 7/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 20ms/step - accuracy: 0.9919 - loss: 0.0356 - val_accuracy: 0.9182 - val_loss: 0.3590 - learning_rate: 0.0010
    Epoch 8/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 20ms/step - accuracy: 0.9929 - loss: 0.0311 - val_accuracy: 0.9273 - val_loss: 0.3458 - learning_rate: 0.0010
    Epoch 9/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 19ms/step - accuracy: 0.9960 - loss: 0.0288 - val_accuracy: 0.9273 - val_loss: 0.3632 - learning_rate: 0.0010
    Epoch 10/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 19ms/step - accuracy: 0.9939 - loss: 0.0249 - val_accuracy: 0.9182 - val_loss: 0.3502 - learning_rate: 0.0010
    Epoch 11/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 20ms/step - accuracy: 0.9929 - loss: 0.0270 - val_accuracy: 0.9303 - val_loss: 0.3659 - learning_rate: 0.0010
    Epoch 12/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 20ms/step - accuracy: 0.9970 - loss: 0.0158 - val_accuracy: 0.9152 - val_loss: 0.4268 - learning_rate: 0.0010
    Epoch 13/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 20ms/step - accuracy: 0.9949 - loss: 0.0189 - val_accuracy: 0.9152 - val_loss: 0.3699 - learning_rate: 0.0010
    Epoch 14/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 19ms/step - accuracy: 0.9909 - loss: 0.0388 - val_accuracy: 0.9121 - val_loss: 0.3935 - learning_rate: 0.0010
    Epoch 15/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 19ms/step - accuracy: 0.9970 - loss: 0.0160 - val_accuracy: 0.9212 - val_loss: 0.3829 - learning_rate: 5.0000e-04
    Epoch 16/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 20ms/step - accuracy: 0.9970 - loss: 0.0169 - val_accuracy: 0.9182 - val_loss: 0.4050 - learning_rate: 5.0000e-04
    🎯 Acurácia Validação: 0.9303 | Acurácia Teste: 0.9455
                   precision    recall  f1-score   support
    
         Anabaena       0.91      0.97      0.94        30
    Aphanizomenon       0.94      0.97      0.95        30
      Gymnodinium       0.88      0.97      0.92        30
          Karenia       1.00      1.00      1.00        30
      Microcystis       1.00      0.97      0.98        30
        Noctiluca       1.00      1.00      1.00        30
        Nodularia       0.92      0.77      0.84        30
           Nostoc       0.96      0.83      0.89        30
     Oscillatoria       0.86      1.00      0.92        30
     Prorocentrum       0.97      0.93      0.95        30
      Skeletonema       1.00      1.00      1.00        30
    
         accuracy                           0.95       330
        macro avg       0.95      0.95      0.94       330
     weighted avg       0.95      0.95      0.94       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_EfficientNetB0_linear_batch16.keras
    
    ---- Batch Size: 32 ----
    Epoch 1/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m22s[0m 512ms/step - accuracy: 0.6576 - loss: 1.0839 - val_accuracy: 0.8576 - val_loss: 0.4594 - learning_rate: 0.0010
    Epoch 2/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 39ms/step - accuracy: 0.9131 - loss: 0.3099 - val_accuracy: 0.8818 - val_loss: 0.3745 - learning_rate: 0.0010
    Epoch 3/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 38ms/step - accuracy: 0.9495 - loss: 0.1753 - val_accuracy: 0.8848 - val_loss: 0.3392 - learning_rate: 0.0010
    Epoch 4/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 38ms/step - accuracy: 0.9687 - loss: 0.1326 - val_accuracy: 0.9152 - val_loss: 0.3253 - learning_rate: 0.0010
    Epoch 5/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 38ms/step - accuracy: 0.9788 - loss: 0.0950 - val_accuracy: 0.9273 - val_loss: 0.3286 - learning_rate: 0.0010
    Epoch 6/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 38ms/step - accuracy: 0.9818 - loss: 0.0640 - val_accuracy: 0.9273 - val_loss: 0.3106 - learning_rate: 0.0010
    Epoch 7/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 38ms/step - accuracy: 0.9838 - loss: 0.0612 - val_accuracy: 0.9061 - val_loss: 0.3587 - learning_rate: 0.0010
    Epoch 8/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 39ms/step - accuracy: 0.9889 - loss: 0.0432 - val_accuracy: 0.9303 - val_loss: 0.3344 - learning_rate: 0.0010
    Epoch 9/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 38ms/step - accuracy: 0.9889 - loss: 0.0371 - val_accuracy: 0.9152 - val_loss: 0.3712 - learning_rate: 0.0010
    Epoch 10/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 38ms/step - accuracy: 0.9980 - loss: 0.0242 - val_accuracy: 0.9273 - val_loss: 0.3191 - learning_rate: 0.0010
    Epoch 11/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 38ms/step - accuracy: 0.9990 - loss: 0.0210 - val_accuracy: 0.9273 - val_loss: 0.3048 - learning_rate: 0.0010
    Epoch 12/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 38ms/step - accuracy: 0.9980 - loss: 0.0225 - val_accuracy: 0.9303 - val_loss: 0.3315 - learning_rate: 5.0000e-04
    Epoch 13/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 38ms/step - accuracy: 0.9970 - loss: 0.0161 - val_accuracy: 0.9242 - val_loss: 0.3281 - learning_rate: 5.0000e-04
    🎯 Acurácia Validação: 0.9303 | Acurácia Teste: 0.9455
                   precision    recall  f1-score   support
    
         Anabaena       0.88      1.00      0.94        30
    Aphanizomenon       0.96      0.90      0.93        30
      Gymnodinium       0.91      0.97      0.94        30
          Karenia       1.00      1.00      1.00        30
      Microcystis       1.00      0.97      0.98        30
        Noctiluca       1.00      1.00      1.00        30
        Nodularia       0.92      0.80      0.86        30
           Nostoc       0.93      0.87      0.90        30
     Oscillatoria       0.85      0.97      0.91        30
     Prorocentrum       0.97      0.93      0.95        30
      Skeletonema       1.00      1.00      1.00        30
    
         accuracy                           0.95       330
        macro avg       0.95      0.95      0.95       330
     weighted avg       0.95      0.95      0.95       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_EfficientNetB0_linear_batch32.keras
    
    ---- Batch Size: 64 ----
    Epoch 1/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m22s[0m 641ms/step - accuracy: 0.6121 - loss: 1.2862 - val_accuracy: 0.8636 - val_loss: 0.5558 - learning_rate: 0.0010
    Epoch 2/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 76ms/step - accuracy: 0.9020 - loss: 0.3444 - val_accuracy: 0.8818 - val_loss: 0.4029 - learning_rate: 0.0010
    Epoch 3/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 75ms/step - accuracy: 0.9364 - loss: 0.2024 - val_accuracy: 0.9000 - val_loss: 0.3598 - learning_rate: 0.0010
    Epoch 4/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 75ms/step - accuracy: 0.9586 - loss: 0.1495 - val_accuracy: 0.9121 - val_loss: 0.3389 - learning_rate: 0.0010
    Epoch 5/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 74ms/step - accuracy: 0.9717 - loss: 0.1122 - val_accuracy: 0.9182 - val_loss: 0.3232 - learning_rate: 0.0010
    Epoch 6/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 73ms/step - accuracy: 0.9788 - loss: 0.0893 - val_accuracy: 0.9182 - val_loss: 0.3502 - learning_rate: 0.0010
    Epoch 7/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 73ms/step - accuracy: 0.9859 - loss: 0.0630 - val_accuracy: 0.9182 - val_loss: 0.3425 - learning_rate: 0.0010
    Epoch 8/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 75ms/step - accuracy: 0.9899 - loss: 0.0550 - val_accuracy: 0.9242 - val_loss: 0.3317 - learning_rate: 0.0010
    Epoch 9/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 73ms/step - accuracy: 0.9899 - loss: 0.0552 - val_accuracy: 0.9242 - val_loss: 0.3615 - learning_rate: 0.0010
    Epoch 10/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 75ms/step - accuracy: 0.9899 - loss: 0.0417 - val_accuracy: 0.9303 - val_loss: 0.3583 - learning_rate: 0.0010
    Epoch 11/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 76ms/step - accuracy: 0.9939 - loss: 0.0353 - val_accuracy: 0.9364 - val_loss: 0.3330 - learning_rate: 0.0010
    Epoch 12/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 74ms/step - accuracy: 0.9960 - loss: 0.0317 - val_accuracy: 0.9333 - val_loss: 0.3475 - learning_rate: 0.0010
    Epoch 13/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 74ms/step - accuracy: 0.9960 - loss: 0.0243 - val_accuracy: 0.9333 - val_loss: 0.3435 - learning_rate: 0.0010
    Epoch 14/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 72ms/step - accuracy: 0.9990 - loss: 0.0204 - val_accuracy: 0.9303 - val_loss: 0.3598 - learning_rate: 0.0010
    Epoch 15/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 72ms/step - accuracy: 0.9970 - loss: 0.0176 - val_accuracy: 0.9333 - val_loss: 0.3473 - learning_rate: 5.0000e-04
    Epoch 16/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 73ms/step - accuracy: 0.9980 - loss: 0.0160 - val_accuracy: 0.9242 - val_loss: 0.3500 - learning_rate: 5.0000e-04
    🎯 Acurácia Validação: 0.9364 | Acurácia Teste: 0.9455
                   precision    recall  f1-score   support
    
         Anabaena       0.97      0.97      0.97        30
    Aphanizomenon       0.97      0.93      0.95        30
      Gymnodinium       0.90      0.93      0.92        30
          Karenia       0.97      1.00      0.98        30
      Microcystis       1.00      0.97      0.98        30
        Noctiluca       0.97      1.00      0.98        30
        Nodularia       0.92      0.77      0.84        30
           Nostoc       0.93      0.93      0.93        30
     Oscillatoria       0.83      0.97      0.89        30
     Prorocentrum       0.97      0.93      0.95        30
      Skeletonema       1.00      1.00      1.00        30
    
         accuracy                           0.95       330
        macro avg       0.95      0.95      0.95       330
     weighted avg       0.95      0.95      0.95       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_EfficientNetB0_linear_batch64.keras
    
    --- Abordagem: fine_tune ---
    
    ---- Batch Size: 8 ----
    🔓 Fine-tuning: descongeladas 20 camadas (BN congeladas)
    Epoch 1/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m31s[0m 163ms/step - accuracy: 0.1717 - loss: 2.3300 - val_accuracy: 0.3455 - val_loss: 2.0892 - learning_rate: 1.0000e-05
    Epoch 2/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 12ms/step - accuracy: 0.3434 - loss: 1.9975 - val_accuracy: 0.5970 - val_loss: 1.7560 - learning_rate: 1.0000e-05
    Epoch 3/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 12ms/step - accuracy: 0.5394 - loss: 1.6318 - val_accuracy: 0.7485 - val_loss: 1.3884 - learning_rate: 1.0000e-05
    Epoch 4/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 12ms/step - accuracy: 0.6242 - loss: 1.3278 - val_accuracy: 0.7909 - val_loss: 1.0709 - learning_rate: 1.0000e-05
    Epoch 5/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 12ms/step - accuracy: 0.7162 - loss: 1.0390 - val_accuracy: 0.7909 - val_loss: 0.8502 - learning_rate: 1.0000e-05
    Epoch 6/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 12ms/step - accuracy: 0.7727 - loss: 0.8279 - val_accuracy: 0.8212 - val_loss: 0.7081 - learning_rate: 1.0000e-05
    Epoch 7/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 12ms/step - accuracy: 0.7939 - loss: 0.7197 - val_accuracy: 0.8273 - val_loss: 0.6192 - learning_rate: 1.0000e-05
    Epoch 8/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 12ms/step - accuracy: 0.8131 - loss: 0.6272 - val_accuracy: 0.8394 - val_loss: 0.5555 - learning_rate: 1.0000e-05
    Epoch 9/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 12ms/step - accuracy: 0.8364 - loss: 0.5446 - val_accuracy: 0.8455 - val_loss: 0.5116 - learning_rate: 1.0000e-05
    Epoch 10/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 12ms/step - accuracy: 0.8576 - loss: 0.4873 - val_accuracy: 0.8636 - val_loss: 0.4778 - learning_rate: 1.0000e-05
    Epoch 11/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 12ms/step - accuracy: 0.8788 - loss: 0.4016 - val_accuracy: 0.8636 - val_loss: 0.4466 - learning_rate: 1.0000e-05
    Epoch 12/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 12ms/step - accuracy: 0.8939 - loss: 0.3778 - val_accuracy: 0.8697 - val_loss: 0.4267 - learning_rate: 1.0000e-05
    Epoch 13/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 12ms/step - accuracy: 0.9010 - loss: 0.3505 - val_accuracy: 0.8697 - val_loss: 0.4089 - learning_rate: 1.0000e-05
    Epoch 14/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 12ms/step - accuracy: 0.8859 - loss: 0.3462 - val_accuracy: 0.8848 - val_loss: 0.3900 - learning_rate: 1.0000e-05
    Epoch 15/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 12ms/step - accuracy: 0.9000 - loss: 0.3116 - val_accuracy: 0.8848 - val_loss: 0.3773 - learning_rate: 1.0000e-05
    Epoch 16/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 12ms/step - accuracy: 0.9101 - loss: 0.2890 - val_accuracy: 0.8909 - val_loss: 0.3733 - learning_rate: 1.0000e-05
    Epoch 17/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 12ms/step - accuracy: 0.9232 - loss: 0.2588 - val_accuracy: 0.9000 - val_loss: 0.3595 - learning_rate: 1.0000e-05
    Epoch 18/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 12ms/step - accuracy: 0.9222 - loss: 0.2526 - val_accuracy: 0.9000 - val_loss: 0.3518 - learning_rate: 1.0000e-05
    Epoch 19/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 12ms/step - accuracy: 0.9283 - loss: 0.2335 - val_accuracy: 0.9091 - val_loss: 0.3463 - learning_rate: 1.0000e-05
    Epoch 20/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 12ms/step - accuracy: 0.9263 - loss: 0.2246 - val_accuracy: 0.9152 - val_loss: 0.3394 - learning_rate: 1.0000e-05
    Epoch 21/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 12ms/step - accuracy: 0.9424 - loss: 0.2088 - val_accuracy: 0.9152 - val_loss: 0.3303 - learning_rate: 1.0000e-05
    Epoch 22/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 12ms/step - accuracy: 0.9505 - loss: 0.1877 - val_accuracy: 0.9152 - val_loss: 0.3286 - learning_rate: 1.0000e-05
    Epoch 23/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 12ms/step - accuracy: 0.9616 - loss: 0.1613 - val_accuracy: 0.9152 - val_loss: 0.3261 - learning_rate: 1.0000e-05
    Epoch 24/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 12ms/step - accuracy: 0.9535 - loss: 0.1645 - val_accuracy: 0.9212 - val_loss: 0.3174 - learning_rate: 1.0000e-05
    Epoch 25/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 12ms/step - accuracy: 0.9566 - loss: 0.1590 - val_accuracy: 0.9242 - val_loss: 0.3216 - learning_rate: 1.0000e-05
    Epoch 26/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 11ms/step - accuracy: 0.9616 - loss: 0.1370 - val_accuracy: 0.9212 - val_loss: 0.3180 - learning_rate: 1.0000e-05
    Epoch 27/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 12ms/step - accuracy: 0.9636 - loss: 0.1292 - val_accuracy: 0.9212 - val_loss: 0.3161 - learning_rate: 1.0000e-05
    Epoch 28/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 12ms/step - accuracy: 0.9636 - loss: 0.1311 - val_accuracy: 0.9182 - val_loss: 0.3088 - learning_rate: 1.0000e-05
    Epoch 29/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 12ms/step - accuracy: 0.9566 - loss: 0.1377 - val_accuracy: 0.9182 - val_loss: 0.3089 - learning_rate: 1.0000e-05
    Epoch 30/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 12ms/step - accuracy: 0.9677 - loss: 0.1058 - val_accuracy: 0.9242 - val_loss: 0.3109 - learning_rate: 5.0000e-06
    Epoch 31/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 12ms/step - accuracy: 0.9707 - loss: 0.1143 - val_accuracy: 0.9242 - val_loss: 0.3069 - learning_rate: 5.0000e-06
    Epoch 32/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 12ms/step - accuracy: 0.9778 - loss: 0.1010 - val_accuracy: 0.9242 - val_loss: 0.3051 - learning_rate: 5.0000e-06
    🎯 Acurácia Validação: 0.9242 | Acurácia Teste: 0.9303
                   precision    recall  f1-score   support
    
         Anabaena       0.93      0.93      0.93        30
    Aphanizomenon       0.90      0.90      0.90        30
      Gymnodinium       0.88      0.93      0.90        30
          Karenia       0.97      1.00      0.98        30
      Microcystis       1.00      0.97      0.98        30
        Noctiluca       1.00      1.00      1.00        30
        Nodularia       0.88      0.77      0.82        30
           Nostoc       0.96      0.87      0.91        30
     Oscillatoria       0.78      0.93      0.85        30
     Prorocentrum       0.97      0.93      0.95        30
      Skeletonema       1.00      1.00      1.00        30
    
         accuracy                           0.93       330
        macro avg       0.93      0.93      0.93       330
     weighted avg       0.93      0.93      0.93       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_EfficientNetB0_fine_tune_batch8.keras
    
    ---- Batch Size: 16 ----
    🔓 Fine-tuning: descongeladas 20 camadas (BN congeladas)
    Epoch 1/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m19s[0m 196ms/step - accuracy: 0.0889 - loss: 2.5137 - val_accuracy: 0.1394 - val_loss: 2.3176 - learning_rate: 1.0000e-05
    Epoch 2/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.1737 - loss: 2.2661 - val_accuracy: 0.3394 - val_loss: 2.0976 - learning_rate: 1.0000e-05
    Epoch 3/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.3253 - loss: 2.0253 - val_accuracy: 0.5091 - val_loss: 1.8709 - learning_rate: 1.0000e-05
    Epoch 4/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.4495 - loss: 1.8033 - val_accuracy: 0.6212 - val_loss: 1.6261 - learning_rate: 1.0000e-05
    Epoch 5/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.5697 - loss: 1.5376 - val_accuracy: 0.6909 - val_loss: 1.3783 - learning_rate: 1.0000e-05
    Epoch 6/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.6343 - loss: 1.3241 - val_accuracy: 0.7273 - val_loss: 1.1582 - learning_rate: 1.0000e-05
    Epoch 7/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.7101 - loss: 1.1074 - val_accuracy: 0.7485 - val_loss: 0.9749 - learning_rate: 1.0000e-05
    Epoch 8/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.7475 - loss: 0.9559 - val_accuracy: 0.7848 - val_loss: 0.8380 - learning_rate: 1.0000e-05
    Epoch 9/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.7859 - loss: 0.8267 - val_accuracy: 0.7970 - val_loss: 0.7345 - learning_rate: 1.0000e-05
    Epoch 10/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.7990 - loss: 0.7326 - val_accuracy: 0.8091 - val_loss: 0.6637 - learning_rate: 1.0000e-05
    Epoch 11/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.8172 - loss: 0.6511 - val_accuracy: 0.8091 - val_loss: 0.6105 - learning_rate: 1.0000e-05
    Epoch 12/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.8293 - loss: 0.5874 - val_accuracy: 0.8152 - val_loss: 0.5669 - learning_rate: 1.0000e-05
    Epoch 13/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.8424 - loss: 0.5188 - val_accuracy: 0.8212 - val_loss: 0.5312 - learning_rate: 1.0000e-05
    Epoch 14/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.8586 - loss: 0.4888 - val_accuracy: 0.8333 - val_loss: 0.5040 - learning_rate: 1.0000e-05
    Epoch 15/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.8646 - loss: 0.4538 - val_accuracy: 0.8394 - val_loss: 0.4772 - learning_rate: 1.0000e-05
    Epoch 16/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.8889 - loss: 0.4088 - val_accuracy: 0.8515 - val_loss: 0.4549 - learning_rate: 1.0000e-05
    Epoch 17/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.8848 - loss: 0.3996 - val_accuracy: 0.8606 - val_loss: 0.4373 - learning_rate: 1.0000e-05
    Epoch 18/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.8808 - loss: 0.3639 - val_accuracy: 0.8697 - val_loss: 0.4228 - learning_rate: 1.0000e-05
    Epoch 19/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.8828 - loss: 0.3623 - val_accuracy: 0.8818 - val_loss: 0.4114 - learning_rate: 1.0000e-05
    Epoch 20/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9081 - loss: 0.3177 - val_accuracy: 0.8818 - val_loss: 0.3961 - learning_rate: 1.0000e-05
    Epoch 21/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.9131 - loss: 0.2961 - val_accuracy: 0.8848 - val_loss: 0.3857 - learning_rate: 1.0000e-05
    Epoch 22/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9172 - loss: 0.2913 - val_accuracy: 0.8939 - val_loss: 0.3778 - learning_rate: 1.0000e-05
    Epoch 23/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9131 - loss: 0.2860 - val_accuracy: 0.8879 - val_loss: 0.3704 - learning_rate: 1.0000e-05
    Epoch 24/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.9323 - loss: 0.2452 - val_accuracy: 0.8970 - val_loss: 0.3596 - learning_rate: 1.0000e-05
    Epoch 25/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9293 - loss: 0.2337 - val_accuracy: 0.9000 - val_loss: 0.3531 - learning_rate: 1.0000e-05
    Epoch 26/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.9505 - loss: 0.2166 - val_accuracy: 0.9030 - val_loss: 0.3477 - learning_rate: 1.0000e-05
    Epoch 27/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9374 - loss: 0.2148 - val_accuracy: 0.9030 - val_loss: 0.3438 - learning_rate: 1.0000e-05
    Epoch 28/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9364 - loss: 0.2191 - val_accuracy: 0.9030 - val_loss: 0.3364 - learning_rate: 1.0000e-05
    Epoch 29/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.9465 - loss: 0.2012 - val_accuracy: 0.9061 - val_loss: 0.3307 - learning_rate: 1.0000e-05
    Epoch 30/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9495 - loss: 0.1777 - val_accuracy: 0.9061 - val_loss: 0.3266 - learning_rate: 1.0000e-05
    Epoch 31/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9455 - loss: 0.1860 - val_accuracy: 0.9152 - val_loss: 0.3272 - learning_rate: 1.0000e-05
    Epoch 32/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9566 - loss: 0.1702 - val_accuracy: 0.9121 - val_loss: 0.3266 - learning_rate: 1.0000e-05
    Epoch 33/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9596 - loss: 0.1564 - val_accuracy: 0.9182 - val_loss: 0.3233 - learning_rate: 1.0000e-05
    Epoch 34/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9566 - loss: 0.1609 - val_accuracy: 0.9121 - val_loss: 0.3142 - learning_rate: 1.0000e-05
    Epoch 35/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9616 - loss: 0.1592 - val_accuracy: 0.9091 - val_loss: 0.3114 - learning_rate: 1.0000e-05
    Epoch 36/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9636 - loss: 0.1420 - val_accuracy: 0.9182 - val_loss: 0.3082 - learning_rate: 1.0000e-05
    Epoch 37/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9626 - loss: 0.1271 - val_accuracy: 0.9182 - val_loss: 0.3076 - learning_rate: 1.0000e-05
    Epoch 38/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.9646 - loss: 0.1271 - val_accuracy: 0.9212 - val_loss: 0.3075 - learning_rate: 5.0000e-06
    Epoch 39/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9657 - loss: 0.1250 - val_accuracy: 0.9182 - val_loss: 0.3069 - learning_rate: 5.0000e-06
    Epoch 40/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9687 - loss: 0.1261 - val_accuracy: 0.9212 - val_loss: 0.3061 - learning_rate: 5.0000e-06
    Epoch 41/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9707 - loss: 0.1206 - val_accuracy: 0.9182 - val_loss: 0.3074 - learning_rate: 5.0000e-06
    Epoch 42/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9646 - loss: 0.1229 - val_accuracy: 0.9212 - val_loss: 0.3069 - learning_rate: 5.0000e-06
    Epoch 43/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9677 - loss: 0.1166 - val_accuracy: 0.9242 - val_loss: 0.3043 - learning_rate: 2.5000e-06
    Epoch 44/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9727 - loss: 0.1090 - val_accuracy: 0.9242 - val_loss: 0.3033 - learning_rate: 2.5000e-06
    Epoch 45/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9667 - loss: 0.1210 - val_accuracy: 0.9212 - val_loss: 0.3051 - learning_rate: 2.5000e-06
    Epoch 46/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 20ms/step - accuracy: 0.9626 - loss: 0.1165 - val_accuracy: 0.9212 - val_loss: 0.3051 - learning_rate: 2.5000e-06
    Epoch 47/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9717 - loss: 0.1081 - val_accuracy: 0.9212 - val_loss: 0.3041 - learning_rate: 2.5000e-06
    Epoch 48/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9667 - loss: 0.1050 - val_accuracy: 0.9212 - val_loss: 0.3046 - learning_rate: 1.2500e-06
    Epoch 49/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9697 - loss: 0.1171 - val_accuracy: 0.9242 - val_loss: 0.3036 - learning_rate: 1.2500e-06
    Epoch 50/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9707 - loss: 0.1143 - val_accuracy: 0.9242 - val_loss: 0.3025 - learning_rate: 1.2500e-06
    🎯 Acurácia Validação: 0.9242 | Acurácia Teste: 0.9515
                   precision    recall  f1-score   support
    
         Anabaena       0.97      0.97      0.97        30
    Aphanizomenon       0.93      0.90      0.92        30
      Gymnodinium       0.97      0.97      0.97        30
          Karenia       1.00      1.00      1.00        30
      Microcystis       1.00      0.97      0.98        30
        Noctiluca       1.00      1.00      1.00        30
        Nodularia       0.92      0.77      0.84        30
           Nostoc       0.94      0.97      0.95        30
     Oscillatoria       0.81      0.97      0.88        30
     Prorocentrum       0.97      0.97      0.97        30
      Skeletonema       1.00      1.00      1.00        30
    
         accuracy                           0.95       330
        macro avg       0.95      0.95      0.95       330
     weighted avg       0.95      0.95      0.95       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_EfficientNetB0_fine_tune_batch16.keras
    
    --- Abordagem: combined ---
    
    ---- Batch Size: 8 ----
    
    === Etapa 1: Linear Probing (50 épocas) ===
    Epoch 1/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m15s[0m 79ms/step - accuracy: 0.7374 - loss: 0.8510 - val_accuracy: 0.8848 - val_loss: 0.4324 - learning_rate: 0.0010
    Epoch 2/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 11ms/step - accuracy: 0.9222 - loss: 0.2548 - val_accuracy: 0.8970 - val_loss: 0.3800 - learning_rate: 0.0010
    Epoch 3/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 11ms/step - accuracy: 0.9596 - loss: 0.1451 - val_accuracy: 0.9152 - val_loss: 0.3797 - learning_rate: 0.0010
    Epoch 4/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 11ms/step - accuracy: 0.9657 - loss: 0.0966 - val_accuracy: 0.9000 - val_loss: 0.4099 - learning_rate: 0.0010
    Epoch 5/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 11ms/step - accuracy: 0.9727 - loss: 0.0897 - val_accuracy: 0.9061 - val_loss: 0.4609 - learning_rate: 0.0010
    Epoch 6/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 11ms/step - accuracy: 0.9879 - loss: 0.0564 - val_accuracy: 0.9152 - val_loss: 0.3867 - learning_rate: 0.0010
    Epoch 7/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 11ms/step - accuracy: 0.9909 - loss: 0.0327 - val_accuracy: 0.9273 - val_loss: 0.3745 - learning_rate: 5.0000e-04
    Epoch 8/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 11ms/step - accuracy: 0.9960 - loss: 0.0230 - val_accuracy: 0.9273 - val_loss: 0.3615 - learning_rate: 5.0000e-04
    Epoch 9/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 11ms/step - accuracy: 0.9970 - loss: 0.0165 - val_accuracy: 0.9333 - val_loss: 0.3650 - learning_rate: 5.0000e-04
    Epoch 10/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 11ms/step - accuracy: 0.9980 - loss: 0.0223 - val_accuracy: 0.9242 - val_loss: 0.3826 - learning_rate: 5.0000e-04
    Epoch 11/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 11ms/step - accuracy: 0.9970 - loss: 0.0169 - val_accuracy: 0.9303 - val_loss: 0.3727 - learning_rate: 5.0000e-04
    Epoch 12/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 11ms/step - accuracy: 0.9970 - loss: 0.0155 - val_accuracy: 0.9273 - val_loss: 0.3950 - learning_rate: 5.0000e-04
    Epoch 13/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 11ms/step - accuracy: 0.9960 - loss: 0.0157 - val_accuracy: 0.9333 - val_loss: 0.4016 - learning_rate: 2.5000e-04
    Epoch 14/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 11ms/step - accuracy: 0.9980 - loss: 0.0114 - val_accuracy: 0.9333 - val_loss: 0.3883 - learning_rate: 2.5000e-04
    
    === Etapa 2: Fine-Tuning (50 épocas) ===
    🔓 Fine-tuning: descongeladas 20 camadas (BN congeladas)
    Epoch 1/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m17s[0m 89ms/step - accuracy: 0.9960 - loss: 0.0180 - val_accuracy: 0.9333 - val_loss: 0.3818 - learning_rate: 1.0000e-05
    Epoch 2/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 12ms/step - accuracy: 0.9980 - loss: 0.0099 - val_accuracy: 0.9364 - val_loss: 0.3812 - learning_rate: 1.0000e-05
    Epoch 3/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 12ms/step - accuracy: 0.9960 - loss: 0.0142 - val_accuracy: 0.9333 - val_loss: 0.3843 - learning_rate: 1.0000e-05
    Epoch 4/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 12ms/step - accuracy: 1.0000 - loss: 0.0074 - val_accuracy: 0.9333 - val_loss: 0.3861 - learning_rate: 1.0000e-05
    Epoch 5/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 12ms/step - accuracy: 0.9990 - loss: 0.0105 - val_accuracy: 0.9303 - val_loss: 0.3962 - learning_rate: 1.0000e-05
    Epoch 6/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 12ms/step - accuracy: 0.9980 - loss: 0.0113 - val_accuracy: 0.9303 - val_loss: 0.3968 - learning_rate: 1.0000e-05
    Epoch 7/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 12ms/step - accuracy: 0.9970 - loss: 0.0091 - val_accuracy: 0.9303 - val_loss: 0.3967 - learning_rate: 5.0000e-06
    Epoch 8/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 12ms/step - accuracy: 0.9990 - loss: 0.0071 - val_accuracy: 0.9303 - val_loss: 0.3998 - learning_rate: 5.0000e-06
    Epoch 9/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 12ms/step - accuracy: 0.9990 - loss: 0.0085 - val_accuracy: 0.9303 - val_loss: 0.3942 - learning_rate: 5.0000e-06
    🎯 Acurácia Validação: 0.9364 | Acurácia Teste: 0.9455
                   precision    recall  f1-score   support
    
         Anabaena       0.91      0.97      0.94        30
    Aphanizomenon       0.96      0.90      0.93        30
      Gymnodinium       0.88      0.97      0.92        30
          Karenia       1.00      1.00      1.00        30
      Microcystis       1.00      0.97      0.98        30
        Noctiluca       1.00      1.00      1.00        30
        Nodularia       0.92      0.80      0.86        30
           Nostoc       0.93      0.90      0.92        30
     Oscillatoria       0.85      0.97      0.91        30
     Prorocentrum       0.97      0.93      0.95        30
      Skeletonema       1.00      1.00      1.00        30
    
         accuracy                           0.95       330
        macro avg       0.95      0.95      0.95       330
     weighted avg       0.95      0.95      0.95       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_EfficientNetB0_combined_batch8.keras
    
    ---- Batch Size: 16 ----
    
    === Etapa 1: Linear Probing (50 épocas) ===
    Epoch 1/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m15s[0m 156ms/step - accuracy: 0.7141 - loss: 0.9187 - val_accuracy: 0.8848 - val_loss: 0.3964 - learning_rate: 0.0010
    Epoch 2/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 20ms/step - accuracy: 0.9263 - loss: 0.2510 - val_accuracy: 0.8939 - val_loss: 0.3610 - learning_rate: 0.0010
    Epoch 3/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 20ms/step - accuracy: 0.9434 - loss: 0.1793 - val_accuracy: 0.9121 - val_loss: 0.3354 - learning_rate: 0.0010
    Epoch 4/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 20ms/step - accuracy: 0.9707 - loss: 0.1188 - val_accuracy: 0.9303 - val_loss: 0.3347 - learning_rate: 0.0010
    Epoch 5/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 20ms/step - accuracy: 0.9848 - loss: 0.0713 - val_accuracy: 0.9182 - val_loss: 0.3297 - learning_rate: 0.0010
    Epoch 6/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 20ms/step - accuracy: 0.9828 - loss: 0.0647 - val_accuracy: 0.9212 - val_loss: 0.3601 - learning_rate: 0.0010
    Epoch 7/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 20ms/step - accuracy: 0.9889 - loss: 0.0426 - val_accuracy: 0.9212 - val_loss: 0.3685 - learning_rate: 0.0010
    Epoch 8/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9909 - loss: 0.0333 - val_accuracy: 0.9364 - val_loss: 0.3259 - learning_rate: 5.0000e-04
    Epoch 9/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 20ms/step - accuracy: 0.9939 - loss: 0.0260 - val_accuracy: 0.9182 - val_loss: 0.3737 - learning_rate: 5.0000e-04
    Epoch 10/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 20ms/step - accuracy: 0.9980 - loss: 0.0173 - val_accuracy: 0.9333 - val_loss: 0.3611 - learning_rate: 5.0000e-04
    Epoch 11/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 20ms/step - accuracy: 0.9970 - loss: 0.0235 - val_accuracy: 0.9273 - val_loss: 0.3830 - learning_rate: 5.0000e-04
    Epoch 12/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 20ms/step - accuracy: 0.9970 - loss: 0.0145 - val_accuracy: 0.9273 - val_loss: 0.3682 - learning_rate: 2.5000e-04
    Epoch 13/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 20ms/step - accuracy: 0.9980 - loss: 0.0180 - val_accuracy: 0.9242 - val_loss: 0.3692 - learning_rate: 2.5000e-04
    
    === Etapa 2: Fine-Tuning (50 épocas) ===
    🔓 Fine-tuning: descongeladas 20 camadas (BN congeladas)
    Epoch 1/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m16s[0m 170ms/step - accuracy: 0.9929 - loss: 0.0298 - val_accuracy: 0.9394 - val_loss: 0.3295 - learning_rate: 1.0000e-05
    Epoch 2/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.9960 - loss: 0.0241 - val_accuracy: 0.9424 - val_loss: 0.3461 - learning_rate: 1.0000e-05
    Epoch 3/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9970 - loss: 0.0183 - val_accuracy: 0.9333 - val_loss: 0.3597 - learning_rate: 1.0000e-05
    Epoch 4/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9980 - loss: 0.0161 - val_accuracy: 0.9364 - val_loss: 0.3637 - learning_rate: 1.0000e-05
    Epoch 5/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9960 - loss: 0.0195 - val_accuracy: 0.9333 - val_loss: 0.3733 - learning_rate: 1.0000e-05
    Epoch 6/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9980 - loss: 0.0147 - val_accuracy: 0.9364 - val_loss: 0.3674 - learning_rate: 1.0000e-05
    Epoch 7/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9970 - loss: 0.0126 - val_accuracy: 0.9364 - val_loss: 0.3644 - learning_rate: 5.0000e-06
    Epoch 8/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9990 - loss: 0.0128 - val_accuracy: 0.9394 - val_loss: 0.3617 - learning_rate: 5.0000e-06
    Epoch 9/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9980 - loss: 0.0138 - val_accuracy: 0.9364 - val_loss: 0.3669 - learning_rate: 5.0000e-06
    🎯 Acurácia Validação: 0.9424 | Acurácia Teste: 0.9545
                   precision    recall  f1-score   support
    
         Anabaena       0.97      1.00      0.98        30
    Aphanizomenon       0.93      0.93      0.93        30
      Gymnodinium       0.94      0.97      0.95        30
          Karenia       1.00      1.00      1.00        30
      Microcystis       1.00      0.97      0.98        30
        Noctiluca       1.00      1.00      1.00        30
        Nodularia       0.89      0.80      0.84        30
           Nostoc       0.90      0.93      0.92        30
     Oscillatoria       0.91      0.97      0.94        30
     Prorocentrum       0.97      0.93      0.95        30
      Skeletonema       1.00      1.00      1.00        30
    
         accuracy                           0.95       330
        macro avg       0.95      0.95      0.95       330
     weighted avg       0.95      0.95      0.95       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_EfficientNetB0_combined_batch16.keras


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
# Selecionar o melhor resultado de cada backbone (pela validação)
melhores_por_backbone = df_resultados.loc[
    df_resultados.groupby('Backbone')['Acurácia Validação'].idxmax()
].copy()

melhores_por_backbone = melhores_por_backbone.sort_values(
    'Acurácia Validação', ascending=False
)

print("\n### Tabela 1: Comparativo de desempenho (melhores resultados por backbone)")
print("\n| Backbone | Abordagem | Batch Size | Acurácia Val. | Acurácia Teste | F1-Score |")
print("|----------|-----------|------------|---------------|----------------|----------|")

for _, row in melhores_por_backbone.iterrows():
    print(f"| {row['Backbone']} | {row['Abordagem']} | {row['Batch Size']} | "
          f"{row['Acurácia Validação']:.4f} | {row['Acurácia Teste']:.4f} | "
          f"{row['f1-score']:.4f} |")

tabela_md = melhores_por_backbone.to_markdown(index=False)
with open('tabela_comparativa.md', 'w') as f:
    f.write(tabela_md)
print("\n💾 Tabela Markdown salva em 'tabela_comparativa.md'")
```
| Backbone | Abordagem | Batch Size | Acurácia Val. | Acurácia Teste | F1-Score |
|----------|-----------|------------|---------------|----------------|----------|
| DenseNet121 | combined | 8 | 0.9394 | 0.9273 | 0.9259 |
| EfficientNetB0 | combined | 8 | 0.9394 | 0.9455 | 0.9449 |
| ResNet101 | combined | 8 | 0.9394 | 0.9303 | 0.9298 |
| ResNet50 | combined | 16 | 0.9242 | 0.9212 | 0.9205 |

    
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
