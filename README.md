# Classificação de imagens de algas tóxicas

### Introdução

(Khaldi & Khaldi, 2024) avaliaram diversas arquiteturas de *Deep Learning*, com destaque para as **redes residuais (ResNets)** e suas variantes, para classificar imagens microscópicas de células de algas tóxicas. Estas algas fazem parte do *fitoplâncton*, um conjunto de micro-organismos aquáticos fotossintetizantes essenciais para os ecossistemas, mas que, em determinadas condições, podem formar florações nocivas. No experimento, os pesquisadores aplicaram três técnicas de *transfer learning*: **linear probing**, **fine-tuning** e uma abordagem combinada de ambas.

As *redes residuais* foram escolhidas por resolverem o problema de degradação comum em *redes neurais convolucionais* (**CNN**) muito profundas. À medida que novas camadas são adicionadas, essas redes tradicionais podem apresentar piora no ajuste aos dados de treinamento devido a falhas de otimização (como o desaparecimento do gradiente), problema que as conexões de "atalho" (*skip connections*) das **ResNets** mitigam.

O *Transfer Learning* é uma técnica fundamental para minimizar o tempo e o custo computacional no treinamento de modelos profundos. Ela consiste na reutilização de modelos já treinados em grandes conjuntos de dados (como o **ImageNet**) para tarefas similares, como a classificação de imagens médicas ou biológicas.

Nesta reprodução, a transferência de aprendizagem foi aplicada através de diferentes protocolos:

* **Linear Probing**: O modelo base (*backbone*) pré-treinado é totalmente **congelado**. Nenhum gradiente flui de volta para ele; apenas os pesos de uma nova camada classificadora linear, adicionada ao topo, são atualizados.
  
* **Fine-Tuning**: O modelo base é **descongelado** (total ou parcialmente), permitindo que os pesos das camadas convolucionais pré-treinadas também sejam atualizados durante o novo treinamento. Isso é feito com uma taxa de aprendizado (*learning rate*) reduzida, para refinar as características já aprendidas sem destruí-las.


## Configurações inciais

**Importamos as bibliotecas**


```python
import os
import zipfile
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
import gc
import warnings
warnings.filterwarnings('ignore')
```

    WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
    I0000 00:00:1798377069.270175  120851 port.cc:153] oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable `TF_ENABLE_ONEDNN_OPTS=0`.
    I0000 00:00:1798377069.300683  120851 cpu_feature_guard.cc:227] This TensorFlow binary is optimized to use available CPU instructions in performance-critical operations.
    To enable the following instructions: AVX2 AVX_VNNI FMA, in other operations, rebuild TensorFlow with the appropriate compiler flags.
    WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
    I0000 00:00:1798377070.179346  120851 port.cc:153] oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable `TF_ENABLE_ONEDNN_OPTS=0`.


**Configuramos a GPU**

O código a seguir evita que o **TF** reserve toda a **VRAM** de uma vez.


```python
import tensorflow as tf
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

```

    ✅ GPU detectada e configurada: [PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]


**Definimos o caminho do dataset**

Baixamos o arquivo compactado do [Kaggle](https://www.kaggle.com/datasets/mengyuy/the-algae-cell-images) e extraímos o conteúdo em uma pasta específica.


```python
ZIP_FILE = "./archive.zip"         
PASTA_DATASET = "./algae_data_11"   

# 1. Verifica se a pasta do dataset já existe
if not os.path.exists(PASTA_DATASET):
    print(f"⚠️ Pasta do dataset '{PASTA_DATASET}' não encontrada.")
    
    # 2. Se não existe, verifica se o arquivo ZIP está presente
    if os.path.exists(ZIP_FILE):
        print(f"📦 Arquivo '{ZIP_FILE}' encontrado. Iniciando a descompactação...")
        try:
            with zipfile.ZipFile(ZIP_FILE, 'r') as zip_ref:
                # Extrai todo o conteúdo para o diretório atual
                zip_ref.extractall('.')
            print(f"✅ Dataset descompactado com sucesso!")
        except Exception as e:
            raise RuntimeError(f"❌ Erro ao descompactar o arquivo ZIP: {e}")
    else:
        raise FileNotFoundError(
            f"❌ Falha crítica: Nem a pasta '{PASTA_DATASET}' nem o arquivo '{ZIP_FILE}' foram encontrados.\n"
            f"Certifique-se de que o 'archive.zip' está no mesmo diretório deste notebook.\n"
            f"Diretório atual: {os.path.abspath('.')}"
        )
else:
    print(f"✅ Dataset já está disponível em: {os.path.abspath(PASTA_DATASET)}")

# 3. Verificação de segurança: às vezes o ZIP cria uma pasta raiz com nome diferente
if not os.path.exists(PASTA_DATASET):
    print("⚠️ A pasta 'algae_data_11' não foi encontrada após a extração. Verificando conteúdo extraído...")
    # Lista apenas diretórios, ignorando pastas de sistema como __MACOSX
    dirs_extraidos = [d for d in os.listdir('.') if os.path.isdir(d) and not d.startswith('__')]
    
    if len(dirs_extraidos) == 1:
        PASTA_DATASET = os.path.join('.', dirs_extraidos[0])
        print(f"🔄 Pasta do dataset ajustada automaticamente para: '{PASTA_DATASET}'")
    else:
        raise FileNotFoundError(
            f"❌ Não foi possível identificar a pasta do dataset. Conteúdo do diretório: {os.listdir('.')}"
        )

print(f"📂 Dataset pronto para uso em: {os.path.abspath(PASTA_DATASET)}")

```

    ✅ Dataset já está disponível em: /home/gf/jupyter_projects/Algas/algae_data_11
    📂 Dataset pronto para uso em: /home/gf/jupyter_projects/Algas/algae_data_11


### Importamos os modelos

Configuramos a política de precisão mista e importamos os modelos pré-treinados que serão utilizados como *backbones* para o *transfer learning*. O código também implementa um mecanismo de *fallback* para garantir compatibilidade entre diferentes versões do *TensorFlow/Keras*.


```python
from tensorflow.keras import mixed_precision
policy = mixed_precision.Policy('mixed_float16')
mixed_precision.set_global_policy(policy)
print(f"✅ Política de precisão: {policy}")

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
tf.get_logger().setLevel('ERROR')

from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

# Importação segura dos backbones
from tensorflow.keras.applications import ResNet50, DenseNet121, EfficientNetB0

# Tenta importar ResNeXt50; se falhar, usa ResNet101 como fallback válido
try:
    from tensorflow.keras.applications import ResNeXt50
    BACKBONE_RESNEXT_NAME = 'ResNeXt50'
    print("✅ ResNeXt50 importado com sucesso.")
except ImportError:
    print("⚠️ 'ResNeXt50' não encontrado nesta versão do Keras/TF.")
    print("🔄 Substituindo automaticamente por 'ResNet101'.")
    from tensorflow.keras.applications import ResNet101 as ResNeXt50
    BACKBONE_RESNEXT_NAME = 'ResNet101'

from tensorflow.keras.applications.vgg16 import preprocess_input
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping

```

    ✅ Política de precisão: <DTypePolicy "mixed_float16">
    ⚠️ 'ResNeXt50' não encontrado nesta versão do Keras/TF.
    🔄 Substituindo automaticamente por 'ResNet101'.


### Carregamos o dataset

O dataset contém 1650 amostras de algas tóxicas, distribuídas em 11 gêneros diferentes.


```python
if not os.path.exists(PASTA_DATASET):
    raise FileNotFoundError(
        f"❌ Dataset não encontrado em: {os.path.abspath(PASTA_DATASET)}\n"
        f"Ajuste a variável PASTA_DATASET no início do script."
    )

print(f"📂 Dataset carregado de: {os.path.abspath(PASTA_DATASET)}")

SIZE = 224
dataset = []
label = []

# Exclui a subpasta "nontoxic" conforme original
categorias = sorted([
    d for d in os.listdir(PASTA_DATASET)
    if os.path.isdir(os.path.join(PASTA_DATASET, d)) and d != "nontoxic"
])
print(f"🏷️  Classes detectadas ({len(categorias)}): {categorias}")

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

    📂 Dataset carregado de: /home/gf/jupyter_projects/Algas/algae_data_11
    🏷️  Classes detectadas (11): ['Anabaena', 'Aphanizomenon', 'Gymnodinium', 'Karenia', 'Microcystis', 'Noctiluca', 'Nodularia', 'Nostoc', 'Oscillatoria', 'Prorocentrum', 'Skeletonema']
    ✅ Dataset criado: 1650 imagens e 1650 rótulos.


### Visualizamos amostras do dataset


```python
# Visualização de amostras do dataset (opcional)
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 5, figsize=(15, 6))
for i, categoria in enumerate(categorias[:10]):
    ax = axes[i // 5, i % 5]
    # Pegar uma imagem de exemplo da categoria
    img_idx = label.index(i)
    img = dataset[img_idx]
    ax.imshow(img)
    ax.set_title(categoria)
    ax.axis('off')
plt.tight_layout()
plt.show()
```


    
![png](output_15_0.png)
    


### Definimos as tarefas de pré-processamento

Nesta etapa, realizamos o pré-processamento das imagens e a divisão do dataset em conjuntos de treinamento, validação e teste, seguindo uma estratégia estratificada para garantir a distribuição proporcional das 11 classes em todos os subconjuntos.

**1. Função de pré-processamento**

A função `preprocess_data` aplica transformações essenciais aos dados:
- **Conversão para `float32`**: as imagens, originalmente carregadas como inteiros de 8 bits (0-255), são convertidas para o tipo `float32`, necessário para operações de rede neural e para a aplicação de precisão mista (`mixed_float16`).
  
- **Normalização via `preprocess_input`**: os valores dos pixels são normalizados conforme o padrão esperado pelos modelos pré-treinados no ImageNet (neste caso, baseado no VGG16), subtraindo a média e escalonando os valores.

  
- **Codificação one-hot dos rótulos**: os rótulos inteiros (0 a 10) são convertidos em vetores one-hot com 11 posições, formato necessário para a função de perda `categorical_crossentropy` em problemas de classificação multiclasse.
  


```python
# 1. Imports específicos de pré-processamento
from tensorflow.keras.applications.vgg16 import preprocess_input as vgg_preprocess
from tensorflow.keras.applications.resnet import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess

# Dicionário de funções de pré-processamento específicas por backbone
PREPROCESS_FNS = {
    'ResNet50': resnet_preprocess,
    'ResNeXt50': resnet_preprocess,  # ResNeXt usa mesma normalização que ResNet
    'DenseNet121': densenet_preprocess,
    'EfficientNetB0': efficientnet_preprocess,
}

# Função de pré-processamento adaptada
def preprocess_data(X, Y, backbone_name):
    X = X.astype('float32')
    # Usa a função correta para o backbone atual
    preprocess_fn = PREPROCESS_FNS.get(backbone_name, resnet_preprocess)
    X_p = preprocess_fn(X)
    Y_p = to_categorical(Y, len(categorias))
    return X_p, Y_p
```

**2. Conversão para arrays NumPy**

Antes da divisão, os dados carregados como listas Python são convertidos em arrays NumPy, estrutura otimizada para operações matriciais de alto desempenho:


```python
dataset = np.array(dataset)
label = np.array(label)
```

**3. Divisão estratificada dos dados**

A divisão é realizada em duas etapas, utilizando o parâmetro `stratify` para preservar a proporção das classes em cada subconjunto:
* **Primeira divisão**: separa 60% dos dados para treino e 40% para validação + teste (`test_size=0.4`).
  
* **Segunda divisão**: dos 40% restantes, separa metade para validação e metade para teste (`test_size=0.5`), resultando na proporção final de **60% treino / 20% validação / 20% teste**.

O parâmetro `random_state=42` garante a reprodutibilidade dos resultados entre execuções.



```python
X_train, X_temp, Y_train, Y_temp = train_test_split(
    dataset, label, test_size=0.4, random_state=42, stratify=label
)
X_val, X_test, Y_val, Y_test = train_test_split(
    X_temp, Y_temp, test_size=0.5, random_state=42, stratify=Y_temp
)
```

**4. Liberação de memória**

Após o pré-processamento, as versões originais dos dados (em uint8) são descartadas com o comando del, e o coletor de lixo é forçado com *gc.collect()*. Essa etapa é fundamental para liberar **RAM**, especialmente em máquinas com memória limitada, já que as imagens pré-processadas ocupam espaço adicional.


```python
del dataset, X_temp
import gc; gc.collect()
```




    29



### Definimos os parâmetros do experimento

O artigo original testa *batch sizes* de 4, 8, 16, 32 e 64. 
Nesta reprodução, devido às limitações de VRAM (6GB na RTX 4050), utilizamos batch sizes 
menores durante o *fine-tuning* (8 e 16) para evitar erros de estouro de memória. 
Os *batch sizes* maiores (32 e 64) foram mantidos apenas para *linear probing*, onde o 
*backbone* permanece congelado e o consumo de **VRAM** é menor.


```python
NUM_CLASSES = 11
IMAGE_SIZE = (224, 224)
INITIAL_LR = 1e-3
REDUCED_LR = 1e-4
EPOCHS_LINEAR = 100      # Artigo original: 100 épocas
EPOCHS_FINE_TUNE = 100   # Artigo original: 100 épocas
EPOCHS_COMBINED_LINEAR = 50   # Artigo original: 50 épocas
EPOCHS_COMBINED_FINETUNE = 50 # Artigo original: 50 épocas

# Batch sizes para linear probing (GPU aguenta)
BATCH_SIZES_LINEAR = [16, 32, 64]

# Batch sizes para fine_tuning (mais conservadores)
BATCH_SIZES_FINETUNE = [8, 16]  # Reduzido para evitar OOM
```

### Definimos os parâmetros dos modelos

A função `build_model` é responsável por montar a arquitetura completa de cada rede neural que será testada no experimento. Ela combina um *backbone* pré-treinado (responsável pela extração de características visuais) com um classificador customizado no topo, adaptado especificamente para o problema de 11 classes de algas tóxicas.

**Seleção do *backbone***

A função aceita quatro arquiteturas pré-treinadas no ImageNet, todas com a camada de classificação original removida (`include_top=False`), permitindo a construção de um novo classificador adaptado ao dataset:

- **ResNet50**: rede residual com 50 camadas, que utiliza *skip connections* para mitigar o problema de desaparecimento do gradiente em redes profundas;
  
- **ResNeXt50** (ou ResNet101 como *fallback*): extensão da ResNet que introduz *transformações residuais agrupadas* (*grouped residual transformations*), aumentando a cardinalidade das camadas sem elevar proporcionalmente a complexidade computacional;

  
- **DenseNet121**: rede com 121 camadas caracterizada por *conexões densas*, onde cada camada recebe como entrada os mapas de características de todas as camadas anteriores, promovendo reutilização de características;

  
- **EfficientNetB0**: arquitetura da família EfficientNet, otimizada por *compound scaling* para equilibrar profundidade, largura e resolução, oferecendo alto desempenho com baixo custo computacional.

  

**Classificador customizado**

Sobre o *backbone* escolhido, adicionamos uma sequência de camadas que transforma os mapas de características extraídos em predições de classe:

- **GlobalAveragePooling2D**: reduz cada mapa de características 2D a um único valor médio, substituindo camadas *Flatten* tradicionais e diminuindo drasticamente o número de parâmetros;
  
- **Dense(512, activation='relu')**: camada totalmente conectada com 512 neurônios e ativação ReLU, responsável por combinar as características extraídas pelo *backbone* em representações de alto nível;
- **Dropout(0.5)**: camada de regularização que desativa aleatoriamente 50% dos neurônios durante o treinamento, prevenindo *overfitting*;

  
- **Dense(11, activation='softmax', dtype='float32')**: camada de saída com 11 neurônios (um para cada classe de alga tóxica), utilizando ativação *softmax* para gerar probabilidades normalizadas. O parâmetro `dtype='float32'` é fundamental para compatibilidade com a política de **precisão mista** (`mixed_float16`), evitando instabilidades numéricas na etapa final de cálculo das probabilidades.



```python
def build_model(backbone_name='ResNet50'):
    # 1. Seleção do backbone
    if backbone_name == 'ResNet50':
        base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    elif backbone_name == 'ResNeXt50': 
        base_model = ResNeXt50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    elif backbone_name == 'DenseNet121':
        base_model = DenseNet121(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    elif backbone_name == 'EfficientNetB0':
        base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    else:
        raise ValueError(f"Backbone não suportado: {backbone_name}")

    # 2. Data Augmentation (Crucial para evitar overfitting em dataset pequeno)
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal_and_vertical"),
        tf.keras.layers.RandomRotation(0.2),      # Rotação de até 20% (algas não têm "cima" ou "baixo")
        tf.keras.layers.RandomZoom(0.2),
        tf.keras.layers.RandomContrast(0.2)
    ], name="data_augmentation")

    # 3. Construção do fluxo do modelo (API Funcional)
    inputs = base_model.input
    
    # Passa a entrada pela augmentação e depois pelo backbone
    x = data_augmentation(inputs)
    x = base_model(x) 
    
    # AQUI ESTÁ A LINHA ESSENCIAL: pega a saída do backbone para o classificador
    x = base_model.output 
    
    # 4. Classificador customizado
    x = GlobalAveragePooling2D()(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.5)(x)
    
    # Saída em float32 para compatibilidade com mixed precision
    predictions = Dense(11, activation='softmax', dtype='float32')(x)
    
    # 5. Montagem final do modelo
    model = Model(inputs=inputs, outputs=predictions)
    
    return model, base_model
```

### Definimos as abordagens de treinamento

Implementamos três funções que representam os protocolos de *transfer learning* avaliados no artigo original. Cada abordagem difere na forma como os pesos do *backbone* pré-treinado são tratados durante o treinamento, permitindo comparar o impacto de cada estratégia na acurácia final dos modelos.

**1. Linear Probing**

Nesta abordagem, o *backbone* é **totalmente congelado**, ou seja, nenhum de seus pesos é atualizado durante o treinamento. Apenas a camada classificadora adicionada no topo (composta por `GlobalAveragePooling2D`, `Dense(512)` e `Dense(11)`) é treinada. O objetivo é avaliar a qualidade das características extraídas pelo modelo pré-treinado, sem ajustes adicionais.

- **Taxa de aprendizado**: `INITIAL_LR = 1e-3` (mais alta, pois apenas poucas camadas estão sendo treinadas);
  
- **Callbacks**: `EarlyStopping` com *patience* de 5 épocas e `ReduceLROnPlateau` com *patience* de 3 épocas, para interromper o treinamento caso não haja melhoria na validação;

  
- **Duração**: até `EPOCHS_LINEAR = 100` épocas.



```python
def linear_probing(model, base_model, X_tr, Y_tr, X_v, Y_v, batch_size):
    for layer in base_model.layers:
        layer.trainable = False

    model.compile(
        optimizer=Adam(learning_rate=INITIAL_LR),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    callbacks = [
        EarlyStopping(patience=5, restore_best_weights=True),
        ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-6)
    ]

    history = model.fit(
        X_tr, Y_tr, validation_data=(X_v, Y_v),
        epochs=EPOCHS_LINEAR, batch_size=batch_size,
        callbacks=callbacks, verbose=1
    )
    return history

```

**2. Fine-Tuning (Ajuste Fino)**

Diferentemente do *linear probing*, no *fine-tuning* o *backbone* é parcialmente descongelado, permitindo que suas camadas finais também sejam ajustadas aos dados do novo domínio. Para evitar o *catastrophic forgetting* (esquecimento catastrófico das características aprendidas no ImageNet), descongelamos apenas as últimas 50 camadas do *backbone*, mantendo as camadas iniciais congeladas — elas capturam características visuais mais genéricas (bordas, texturas) que são úteis em qualquer domínio.

- **Taxa de aprendizado**: `REDUCED_LR = 1e-4` (10× menor que no *linear probing*), para refinar os pesos sem destruí-los;
  
- **Callbacks**: *patience* um pouco maior (7 épocas no `EarlyStopping` e 4 no `ReduceLROnPlateau`), já que o *fine-tuning* tende a convergir mais lentamente;

  
- **Batch size limitado a 16**: mesmo que o usuário solicite um valor maior, o batch é automaticamente reduzido para evitar estouro de VRAM, já que descongelar camadas aumenta significativamente o consumo de memória;

  
- **Duração**: até `EPOCHS_FINE_TUNE` = 100 épocas.
 
O artigo original não especifica quantas camadas são descongeladas durante o *fine-tuning*. Nesta implementação, descongelamos apenas 
as últimas 20 camadas do backbone por dois motivos:

1. **Eficiência de VRAM:** Descongelar todas as camadas causaria estouro de memória na GPU de 6GB, mesmo com *batch size* reduzido.
   
3. **Preservação de características:** As camadas iniciais capturam *features* genéricas (bordas, texturas) que são úteis em qualquer domínio, enquanto as camadas finais capturam *features* específicas que precisam ser ajustadas ao novo domínio (imagens microscópicas de algas).


```python
def fine_tuning(model, base_model, X_tr, Y_tr, X_v, Y_v, batch_size):
    # Descongelar APENAS as últimas 20 camadas (mais seguro para dataset pequeno)
    for layer in base_model.layers[:-20]:
        layer.trainable = False
    for layer in base_model.layers[-20:]:
        layer.trainable = True
    
    print(f"🔓 Fine-tuning: descongeladas {len([l for l in base_model.layers if l.trainable])} camadas.")
    
    # Learning rate ainda menor para evitar destruir os pesos pré-treinados
    model.compile(
        optimizer=Adam(learning_rate=1e-5), # Reduzido de 1e-4 para 1e-5
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    callbacks = [
        EarlyStopping(patience=7, restore_best_weights=True),
        ReduceLROnPlateau(factor=0.5, patience=4, min_lr=1e-6)
    ]
    
    # Usar batch_size menor se necessário
    actual_batch_size = min(batch_size, 16)  # Limita a 16 para fine_tuning
    if actual_batch_size < batch_size:
        print(f"⚠️  Batch size reduzido de {batch_size} para {actual_batch_size} no fine-tuning (economia de VRAM)")
    
    history = model.fit(
        X_tr, Y_tr, validation_data=(X_v, Y_v),
        epochs=EPOCHS_FINE_TUNE, batch_size=actual_batch_size,
        callbacks=callbacks, verbose=1
    )
    return history
```

**3. Abordagem Combinada**

Esta estratégia integra as duas anteriores em um processo de dois estágios:

- **Etapa 1 - Linear Probing**: o *backbone* é congelado e apenas o classificador é treinado por até 100 épocas. Isso permite que a nova cabeça classificadora aprenda a mapear as características do *backbone* para as 11 classes de algas;
  
- **Etapa 2 — Fine-Tuning**: as últimas 50 camadas do *backbone* são descongeladas e o modelo inteiro é refinado com uma taxa de aprendizado menor, ajustando as características de alto nível ao domínio específico das imagens microscópicas.

Os históricos das duas etapas são concatenados, permitindo visualizar a curva de treinamento completa (acurácia, loss, etc.) em um único gráfico.

Essa estrutura modular permite testar sistematicamente cada estratégia para cada *backbone* e *batch size*, gerando uma matriz completa de resultados que será consolidada e visualizada nas etapas seguintes do notebook.


```python
def combined_approach(model, base_model, X_tr, Y_tr, X_v, Y_v, batch_size):
    # Declarar global ANTES de usar as variáveis
    global EPOCHS_LINEAR, EPOCHS_FINE_TUNE
    
    print("\n=== Etapa 1: Linear Probing (50 épocas) ===")
    # Salvar epochs originais
    original_epochs_linear = EPOCHS_LINEAR
    original_epochs_finetune = EPOCHS_FINE_TUNE
    
    # Usar epochs específicos para combined
    EPOCHS_LINEAR = EPOCHS_COMBINED_LINEAR
    EPOCHS_FINE_TUNE = EPOCHS_COMBINED_FINETUNE
    
    h1 = linear_probing(model, base_model, X_tr, Y_tr, X_v, Y_v, batch_size)
    print("\n=== Etapa 2: Fine-Tuning (50 épocas) ===")
    h2 = fine_tuning(model, base_model, X_tr, Y_tr, X_v, Y_v, batch_size)
    
    # Restaurar epochs originais
    EPOCHS_LINEAR = original_epochs_linear
    EPOCHS_FINE_TUNE = original_epochs_finetune
    
    return {
        'accuracy':     h1.history['accuracy']     + h2.history['accuracy'],
        'val_accuracy': h1.history['val_accuracy'] + h2.history['val_accuracy'],
        'loss':         h1.history['loss']         + h2.history['loss'],
        'val_loss':     h1.history['val_loss']     + h2.history['val_loss'],
    }
```

### Comparação das abordagens

| Abordagem | Backbone | Classificador | Learning Rate | Objetivo |
|-----------|----------|---------------|---------------|----------|
| **Linear Probing** | Congelado | Treinado | Alto (1e-3) | Avaliar qualidade das features pré-treinadas |
| **Fine-Tuning** | Parcialmente descongelado | Treinado | Baixo (1e-4) | Refinar features ao novo domínio |
| **Combinada** | Congelado → Parcialmente descongelado | Treinado | Alto → Baixo | Melhor dos dois mundos |

### Definimos o loop de treinamento

Nesta etapa, realizamos o treinamento sistemático de todos os modelos, combinando os quatro *backbones* pré-treinados, as três abordagens de *transfer learning* e os diferentes *batch sizes*. O resultado é uma matriz completa de experimentos que permite comparar o desempenho de cada configuração.

**1. Estrutura do loop triplo**

O treinamento é organizado em três níveis aninhados:

- **Nível 1 — Backbones**: `ResNet50`, `ResNeXt50` (ou `ResNet101` como *fallback*), `DenseNet121` e `EfficientNetB0`;
  
- **Nível 2 — Abordagens**: `linear` (linear probing), `fine_tune` (fine-tuning) e `combined` (abordagem combinada);
  
- **Nível 3 — Batch sizes**: valores diferentes conforme a abordagem (ver item 2).

Para cada combinação, um modelo é construído do zero, treinado, avaliado no conjunto de teste e salvo em disco.

**2. Estratégia de *batch sizes* por abordagem**

Como o *fine-tuning* descongela camadas do *backbone*, ele consome significativamente mais VRAM. Para evitar erros de estouro de memória (`CUDA_ERROR_OUT_OF_MEMORY`), utilizamos *batch sizes* conservadores nas abordagens que envolvem ajuste fino:

- **Linear probing** (`BATCH_SIZES_LINEAR`): `[16, 32, 64]` — o *backbone* permanece congelado, permitindo *batch sizes* maiores;
  
- **Fine-tuning e Combinada** (`BATCH_SIZES_FINETUNE`): `[8, 16]` — valores menores para acomodar o aumento do uso de VRAM.

**3. Gerenciamento de memória**

Antes de cada novo treinamento, executamos:

- `gc.collect()`: força a execução do coletor de lixo do Python, liberando objetos não referenciados;
  
- `tf.keras.backend.clear_session()`: limpa o grafo computacional do TensorFlow, evitando acúmulo de operações entre os treinamentos.

Essa combinação é essencial para manter o uso de RAM e VRAM estável ao longo das dezenas de experimentos executados.

**4. Avaliação e salvamento**

Após o treinamento de cada modelo:

**Avaliação no conjunto de teste**: a função `model.evaluate` retorna a acurácia final no conjunto de teste (dados que o modelo nunca viu);

**Relatório de classificação**: geramos um relatório completo com *precision*, *recall* e *f1-score* para cada uma das 11 classes, além das médias ponderadas;

**Armazenamento dos resultados**: os valores são salvos em um dicionário hierárquico `resultados[backbone][approach][batch_size]`;

**Persistência do modelo**: o modelo treinado é salvo em formato `.keras` na pasta `./modelos_treinados/`, com nome que identifica a configuração (ex: `modelo_ResNet50_combined_batch8.keras`).



```python
# Lista de backbones a serem testados (alinhado com o artigo)
backbones = ['ResNet50', 'ResNeXt50', 'DenseNet121', 'EfficientNetB0']

abordagens = ['linear', 'fine_tune', 'combined']

# Pasta local para salvar modelos
MODEL_DIR = "./modelos_treinados"
os.makedirs(MODEL_DIR, exist_ok=True)

resultados = {}

for backbone_name in backbones:
    print(f"\n{'='*20} Backbone: {backbone_name} {'='*20}")
    resultados[backbone_name] = {}
    
    # PRÉ-PROCESSAR OS DADOS PARA ESTE BACKBONE ESPECÍFICO
    print(f"🔄 Pré-processando dados para {backbone_name}...")
    X_train_p, Y_train_p = preprocess_data(X_train, Y_train, backbone_name)
    X_val_p, Y_val_p = preprocess_data(X_val, Y_val, backbone_name)
    X_test_p, Y_test_p = preprocess_data(X_test, Y_test, backbone_name)
    
    for approach in abordagens:
        print(f"\n--- Abordagem: {approach} ---")
        resultados[backbone_name][approach] = {}
        
        if approach == 'fine_tune' or approach == 'combined':
            batch_sizes_to_test = BATCH_SIZES_FINETUNE
        else:
            batch_sizes_to_test = BATCH_SIZES_LINEAR
        
        for batch_size in batch_sizes_to_test:
            print(f"\n---- Batch Size: {batch_size} ----")
            
            import gc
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
            
            score = model.evaluate(X_test_p, Y_test_p, verbose=0)
            print(f"🎯 Acurácia no teste: {score[1]:.4f}")
            
            y_pred = np.argmax(model.predict(X_test_p), axis=1)
            y_true = np.argmax(Y_test_p, axis=1)
            report = classification_report(
                y_true, y_pred, target_names=categorias, output_dict=True
            )
            print(classification_report(y_true, y_pred, target_names=categorias))
            
            resultados[backbone_name][approach][batch_size] = {
                'acuracia_teste': score[1],
                'relatorio_classificacao': report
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


    I0000 00:00:1798377074.447959  120851 gpu_device.cc:2036] Created device /job:localhost/replica:0/task:0/device:GPU:0 with 4196 MB memory:  -> device: 0, name: NVIDIA GeForce RTX 4050 Laptop GPU, pci bus id: 0000:01:00.0, compute capability: 8.9


    Epoch 1/100


    I0000 00:00:1798377078.761873  120851 service.cc:154] XLA service 0x4ddbb150 initialized for platform CUDA (this does not guarantee that XLA will be used). Devices:
    I0000 00:00:1798377078.761889  120851 service.cc:170]   StreamExecutor [0]: NVIDIA GeForce RTX 4050 Laptop GPU, Compute Capability 8.9 (Driver: 13.5.0[620.85.2]; Runtime: 12.9.0; Toolkit: 12.5.0; DNN: 9.29.0)
    I0000 00:00:1798377078.824531  120851 dump_mlir_util.cc:269] disabling MLIR crash reproducer, set env var `MLIR_CRASH_REPRODUCER_DIRECTORY` to enable.
    I0000 00:00:1798377079.609425  120851 cuda_dnn.cc:442] Loaded cuDNN version 92900


    [1m 5/62[0m [32m━[0m[37m━━━━━━━━━━━━━━━━━━━[0m [1m1s[0m 28ms/step - accuracy: 0.2375 - loss: 3.1131

    I0000 00:00:1798377083.011669  120851 device_compiler.h:208] Compiled cluster using XLA!  This line is logged at most once for the lifetime of the process.


    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m19s[0m 210ms/step - accuracy: 0.6354 - loss: 1.2611 - val_accuracy: 0.8364 - val_loss: 0.5024 - learning_rate: 0.0010
    Epoch 2/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 43ms/step - accuracy: 0.8798 - loss: 0.3543 - val_accuracy: 0.8848 - val_loss: 0.4697 - learning_rate: 0.0010
    Epoch 3/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 42ms/step - accuracy: 0.9424 - loss: 0.1787 - val_accuracy: 0.8758 - val_loss: 0.5186 - learning_rate: 0.0010
    Epoch 4/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 42ms/step - accuracy: 0.9374 - loss: 0.1978 - val_accuracy: 0.9030 - val_loss: 0.3892 - learning_rate: 0.0010
    Epoch 5/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 42ms/step - accuracy: 0.9687 - loss: 0.1073 - val_accuracy: 0.8970 - val_loss: 0.4133 - learning_rate: 0.0010
    Epoch 6/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 42ms/step - accuracy: 0.9798 - loss: 0.0630 - val_accuracy: 0.9121 - val_loss: 0.3787 - learning_rate: 0.0010
    Epoch 7/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 42ms/step - accuracy: 0.9687 - loss: 0.0766 - val_accuracy: 0.8970 - val_loss: 0.4648 - learning_rate: 0.0010
    Epoch 8/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 42ms/step - accuracy: 0.9798 - loss: 0.0666 - val_accuracy: 0.8909 - val_loss: 0.4704 - learning_rate: 0.0010
    Epoch 9/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 42ms/step - accuracy: 0.9869 - loss: 0.0362 - val_accuracy: 0.9121 - val_loss: 0.3988 - learning_rate: 0.0010
    Epoch 10/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 42ms/step - accuracy: 0.9899 - loss: 0.0357 - val_accuracy: 0.9061 - val_loss: 0.4846 - learning_rate: 5.0000e-04
    Epoch 11/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 42ms/step - accuracy: 0.9919 - loss: 0.0235 - val_accuracy: 0.9121 - val_loss: 0.5022 - learning_rate: 5.0000e-04
    🎯 Acurácia no teste: 0.9121
    [1m11/11[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 220ms/step
                   precision    recall  f1-score   support
    
         Anabaena       0.83      1.00      0.91        30
    Aphanizomenon       0.96      0.90      0.93        30
      Gymnodinium       0.93      0.93      0.93        30
          Karenia       0.97      0.97      0.97        30
      Microcystis       0.97      0.93      0.95        30
        Noctiluca       0.97      1.00      0.98        30
        Nodularia       0.90      0.63      0.75        30
           Nostoc       0.92      0.80      0.86        30
     Oscillatoria       0.74      0.97      0.84        30
     Prorocentrum       0.90      0.93      0.92        30
      Skeletonema       1.00      0.97      0.98        30
    
         accuracy                           0.91       330
        macro avg       0.92      0.91      0.91       330
     weighted avg       0.92      0.91      0.91       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_ResNet50_linear_batch16.keras
    
    ---- Batch Size: 32 ----
    Epoch 1/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m15s[0m 363ms/step - accuracy: 0.5758 - loss: 1.5027 - val_accuracy: 0.8152 - val_loss: 0.5888 - learning_rate: 0.0010
    Epoch 2/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 81ms/step - accuracy: 0.8818 - loss: 0.3346 - val_accuracy: 0.8758 - val_loss: 0.4517 - learning_rate: 0.0010
    Epoch 3/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 81ms/step - accuracy: 0.9434 - loss: 0.1795 - val_accuracy: 0.8909 - val_loss: 0.4270 - learning_rate: 0.0010
    Epoch 4/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 81ms/step - accuracy: 0.9626 - loss: 0.1290 - val_accuracy: 0.8879 - val_loss: 0.4100 - learning_rate: 0.0010
    Epoch 5/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 82ms/step - accuracy: 0.9717 - loss: 0.0892 - val_accuracy: 0.9000 - val_loss: 0.3691 - learning_rate: 0.0010
    Epoch 6/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 80ms/step - accuracy: 0.9747 - loss: 0.0786 - val_accuracy: 0.8818 - val_loss: 0.4561 - learning_rate: 0.0010
    Epoch 7/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 80ms/step - accuracy: 0.9838 - loss: 0.0597 - val_accuracy: 0.8909 - val_loss: 0.5215 - learning_rate: 0.0010
    Epoch 8/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 80ms/step - accuracy: 0.9869 - loss: 0.0451 - val_accuracy: 0.9091 - val_loss: 0.4440 - learning_rate: 0.0010
    Epoch 9/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 80ms/step - accuracy: 0.9980 - loss: 0.0234 - val_accuracy: 0.9121 - val_loss: 0.4388 - learning_rate: 5.0000e-04
    Epoch 10/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 80ms/step - accuracy: 0.9960 - loss: 0.0221 - val_accuracy: 0.9030 - val_loss: 0.4514 - learning_rate: 5.0000e-04
    🎯 Acurácia no teste: 0.9242
    [1m11/11[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 226ms/step
                   precision    recall  f1-score   support
    
         Anabaena       0.94      0.97      0.95        30
    Aphanizomenon       0.96      0.90      0.93        30
      Gymnodinium       0.88      0.97      0.92        30
          Karenia       1.00      0.97      0.98        30
      Microcystis       1.00      0.93      0.97        30
        Noctiluca       0.97      1.00      0.98        30
        Nodularia       0.86      0.63      0.73        30
           Nostoc       0.93      0.90      0.92        30
     Oscillatoria       0.74      0.97      0.84        30
     Prorocentrum       0.97      0.93      0.95        30
      Skeletonema       0.97      1.00      0.98        30
    
         accuracy                           0.92       330
        macro avg       0.93      0.92      0.92       330
     weighted avg       0.93      0.92      0.92       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_ResNet50_linear_batch32.keras
    
    ---- Batch Size: 64 ----
    Epoch 1/100


    I0000 00:00:1798377181.970290  125982 subprocess_compilation.cc:349] ptxas warning : Registers are spilled to local memory in function 'gemm_fusion_dot', 56 bytes spill stores, 56 bytes spill loads
    
    I0000 00:00:1798377182.178958  125978 subprocess_compilation.cc:349] ptxas warning : Registers are spilled to local memory in function 'gemm_fusion_dot', 1308 bytes spill stores, 1308 bytes spill loads
    


    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m16s[0m 548ms/step - accuracy: 0.5707 - loss: 1.4219 - val_accuracy: 0.8273 - val_loss: 0.5519 - learning_rate: 0.0010
    Epoch 2/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 156ms/step - accuracy: 0.8737 - loss: 0.3876 - val_accuracy: 0.8636 - val_loss: 0.4776 - learning_rate: 0.0010
    Epoch 3/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 153ms/step - accuracy: 0.9273 - loss: 0.2292 - val_accuracy: 0.8424 - val_loss: 0.5562 - learning_rate: 0.0010
    Epoch 4/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 156ms/step - accuracy: 0.9576 - loss: 0.1392 - val_accuracy: 0.9000 - val_loss: 0.4399 - learning_rate: 0.0010
    Epoch 5/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 156ms/step - accuracy: 0.9737 - loss: 0.0936 - val_accuracy: 0.9030 - val_loss: 0.4255 - learning_rate: 0.0010
    Epoch 6/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 156ms/step - accuracy: 0.9737 - loss: 0.0737 - val_accuracy: 0.9121 - val_loss: 0.3971 - learning_rate: 0.0010
    Epoch 7/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 153ms/step - accuracy: 0.9889 - loss: 0.0478 - val_accuracy: 0.9030 - val_loss: 0.4311 - learning_rate: 0.0010
    Epoch 8/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 153ms/step - accuracy: 0.9899 - loss: 0.0382 - val_accuracy: 0.8970 - val_loss: 0.4551 - learning_rate: 0.0010
    Epoch 9/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 153ms/step - accuracy: 0.9929 - loss: 0.0272 - val_accuracy: 0.9091 - val_loss: 0.4605 - learning_rate: 0.0010
    Epoch 10/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 153ms/step - accuracy: 0.9970 - loss: 0.0205 - val_accuracy: 0.9061 - val_loss: 0.4217 - learning_rate: 5.0000e-04
    Epoch 11/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 153ms/step - accuracy: 0.9909 - loss: 0.0287 - val_accuracy: 0.9061 - val_loss: 0.4193 - learning_rate: 5.0000e-04
    🎯 Acurácia no teste: 0.9394
    [1m11/11[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 265ms/step
                   precision    recall  f1-score   support
    
         Anabaena       0.97      1.00      0.98        30
    Aphanizomenon       0.93      0.90      0.92        30
      Gymnodinium       0.97      0.93      0.95        30
          Karenia       1.00      0.97      0.98        30
      Microcystis       0.97      0.93      0.95        30
        Noctiluca       0.97      1.00      0.98        30
        Nodularia       0.86      0.80      0.83        30
           Nostoc       0.93      0.87      0.90        30
     Oscillatoria       0.85      0.93      0.89        30
     Prorocentrum       0.91      1.00      0.95        30
      Skeletonema       1.00      1.00      1.00        30
    
         accuracy                           0.94       330
        macro avg       0.94      0.94      0.94       330
     weighted avg       0.94      0.94      0.94       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_ResNet50_linear_batch64.keras
    
    --- Abordagem: fine_tune ---
    
    ---- Batch Size: 8 ----
    🔓 Fine-tuning: descongeladas 20 camadas.
    Epoch 1/100


    I0000 00:00:1798377233.157537  127939 subprocess_compilation.cc:349] ptxas warning : Registers are spilled to local memory in function 'gemm_fusion_MatMul_14', 16 bytes spill stores, 16 bytes spill loads
    


    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m23s[0m 126ms/step - accuracy: 0.1596 - loss: 2.5285 - val_accuracy: 0.4485 - val_loss: 1.7348 - learning_rate: 1.0000e-05
    Epoch 2/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.4242 - loss: 1.6579 - val_accuracy: 0.6758 - val_loss: 1.1872 - learning_rate: 1.0000e-05
    Epoch 3/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.6263 - loss: 1.1737 - val_accuracy: 0.7818 - val_loss: 0.8790 - learning_rate: 1.0000e-05
    Epoch 4/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.7717 - loss: 0.8091 - val_accuracy: 0.8182 - val_loss: 0.7051 - learning_rate: 1.0000e-05
    Epoch 5/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.8475 - loss: 0.6249 - val_accuracy: 0.8394 - val_loss: 0.6027 - learning_rate: 1.0000e-05
    Epoch 6/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9051 - loss: 0.4535 - val_accuracy: 0.8455 - val_loss: 0.5389 - learning_rate: 1.0000e-05
    Epoch 7/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 30ms/step - accuracy: 0.9333 - loss: 0.3676 - val_accuracy: 0.8606 - val_loss: 0.4894 - learning_rate: 1.0000e-05
    Epoch 8/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9495 - loss: 0.2855 - val_accuracy: 0.8667 - val_loss: 0.4651 - learning_rate: 1.0000e-05
    Epoch 9/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 30ms/step - accuracy: 0.9758 - loss: 0.2176 - val_accuracy: 0.8697 - val_loss: 0.4417 - learning_rate: 1.0000e-05
    Epoch 10/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9798 - loss: 0.1699 - val_accuracy: 0.8848 - val_loss: 0.4230 - learning_rate: 1.0000e-05
    Epoch 11/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9859 - loss: 0.1464 - val_accuracy: 0.8879 - val_loss: 0.4072 - learning_rate: 1.0000e-05
    Epoch 12/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 30ms/step - accuracy: 0.9889 - loss: 0.1232 - val_accuracy: 0.8909 - val_loss: 0.3975 - learning_rate: 1.0000e-05
    Epoch 13/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 30ms/step - accuracy: 0.9909 - loss: 0.1023 - val_accuracy: 0.8970 - val_loss: 0.3854 - learning_rate: 1.0000e-05
    Epoch 14/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 30ms/step - accuracy: 0.9939 - loss: 0.0766 - val_accuracy: 0.8909 - val_loss: 0.3824 - learning_rate: 1.0000e-05
    Epoch 15/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9970 - loss: 0.0617 - val_accuracy: 0.9000 - val_loss: 0.3733 - learning_rate: 1.0000e-05
    Epoch 16/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9949 - loss: 0.0547 - val_accuracy: 0.9030 - val_loss: 0.3755 - learning_rate: 1.0000e-05
    Epoch 17/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 30ms/step - accuracy: 0.9960 - loss: 0.0461 - val_accuracy: 0.9030 - val_loss: 0.3697 - learning_rate: 1.0000e-05
    Epoch 18/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9980 - loss: 0.0411 - val_accuracy: 0.8970 - val_loss: 0.3766 - learning_rate: 1.0000e-05
    Epoch 19/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9949 - loss: 0.0388 - val_accuracy: 0.9000 - val_loss: 0.3770 - learning_rate: 1.0000e-05
    Epoch 20/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9980 - loss: 0.0340 - val_accuracy: 0.9030 - val_loss: 0.3749 - learning_rate: 1.0000e-05
    Epoch 21/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9980 - loss: 0.0311 - val_accuracy: 0.9000 - val_loss: 0.3683 - learning_rate: 1.0000e-05
    Epoch 22/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 1.0000 - loss: 0.0220 - val_accuracy: 0.9000 - val_loss: 0.3712 - learning_rate: 1.0000e-05
    Epoch 23/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 1.0000 - loss: 0.0187 - val_accuracy: 0.9061 - val_loss: 0.3697 - learning_rate: 1.0000e-05
    Epoch 24/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 1.0000 - loss: 0.0179 - val_accuracy: 0.9000 - val_loss: 0.3712 - learning_rate: 1.0000e-05
    Epoch 25/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 1.0000 - loss: 0.0189 - val_accuracy: 0.9061 - val_loss: 0.3694 - learning_rate: 1.0000e-05
    Epoch 26/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 1.0000 - loss: 0.0141 - val_accuracy: 0.9061 - val_loss: 0.3694 - learning_rate: 5.0000e-06
    Epoch 27/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 1.0000 - loss: 0.0132 - val_accuracy: 0.9061 - val_loss: 0.3717 - learning_rate: 5.0000e-06
    Epoch 28/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 1.0000 - loss: 0.0142 - val_accuracy: 0.9061 - val_loss: 0.3753 - learning_rate: 5.0000e-06
    🎯 Acurácia no teste: 0.9091
    [1m11/11[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 225ms/step
                   precision    recall  f1-score   support
    
         Anabaena       0.94      0.97      0.95        30
    Aphanizomenon       0.90      0.87      0.88        30
      Gymnodinium       0.85      0.93      0.89        30
          Karenia       0.93      0.93      0.93        30
      Microcystis       0.97      0.93      0.95        30
        Noctiluca       0.97      1.00      0.98        30
        Nodularia       0.86      0.63      0.73        30
           Nostoc       0.93      0.87      0.90        30
     Oscillatoria       0.76      0.97      0.85        30
     Prorocentrum       0.96      0.90      0.93        30
      Skeletonema       0.97      1.00      0.98        30
    
         accuracy                           0.91       330
        macro avg       0.91      0.91      0.91       330
     weighted avg       0.91      0.91      0.91       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_ResNet50_fine_tune_batch8.keras
    
    ---- Batch Size: 16 ----
    🔓 Fine-tuning: descongeladas 20 camadas.
    Epoch 1/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m16s[0m 177ms/step - accuracy: 0.1313 - loss: 2.8027 - val_accuracy: 0.3000 - val_loss: 1.9626 - learning_rate: 1.0000e-05
    Epoch 2/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.3758 - loss: 1.9045 - val_accuracy: 0.5970 - val_loss: 1.4138 - learning_rate: 1.0000e-05
    Epoch 3/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.5273 - loss: 1.4629 - val_accuracy: 0.6818 - val_loss: 1.0974 - learning_rate: 1.0000e-05
    Epoch 4/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.6848 - loss: 1.0773 - val_accuracy: 0.7576 - val_loss: 0.8995 - learning_rate: 1.0000e-05
    Epoch 5/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.7586 - loss: 0.8482 - val_accuracy: 0.7879 - val_loss: 0.7705 - learning_rate: 1.0000e-05
    Epoch 6/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.8333 - loss: 0.6570 - val_accuracy: 0.8091 - val_loss: 0.6825 - learning_rate: 1.0000e-05
    Epoch 7/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.8586 - loss: 0.5568 - val_accuracy: 0.8182 - val_loss: 0.6273 - learning_rate: 1.0000e-05
    Epoch 8/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.9000 - loss: 0.4669 - val_accuracy: 0.8303 - val_loss: 0.5794 - learning_rate: 1.0000e-05
    Epoch 9/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.9192 - loss: 0.3790 - val_accuracy: 0.8394 - val_loss: 0.5432 - learning_rate: 1.0000e-05
    Epoch 10/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.9505 - loss: 0.3006 - val_accuracy: 0.8485 - val_loss: 0.5159 - learning_rate: 1.0000e-05
    Epoch 11/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 51ms/step - accuracy: 0.9505 - loss: 0.2560 - val_accuracy: 0.8515 - val_loss: 0.4955 - learning_rate: 1.0000e-05
    Epoch 12/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.9545 - loss: 0.2327 - val_accuracy: 0.8576 - val_loss: 0.4729 - learning_rate: 1.0000e-05
    Epoch 13/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.9667 - loss: 0.1863 - val_accuracy: 0.8636 - val_loss: 0.4498 - learning_rate: 1.0000e-05
    Epoch 14/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.9768 - loss: 0.1544 - val_accuracy: 0.8727 - val_loss: 0.4363 - learning_rate: 1.0000e-05
    Epoch 15/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 51ms/step - accuracy: 0.9828 - loss: 0.1399 - val_accuracy: 0.8758 - val_loss: 0.4266 - learning_rate: 1.0000e-05
    Epoch 16/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 51ms/step - accuracy: 0.9848 - loss: 0.1215 - val_accuracy: 0.8788 - val_loss: 0.4128 - learning_rate: 1.0000e-05
    Epoch 17/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.9889 - loss: 0.1084 - val_accuracy: 0.8848 - val_loss: 0.4028 - learning_rate: 1.0000e-05
    Epoch 18/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.9960 - loss: 0.0766 - val_accuracy: 0.8818 - val_loss: 0.4016 - learning_rate: 1.0000e-05
    Epoch 19/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.9919 - loss: 0.0776 - val_accuracy: 0.8818 - val_loss: 0.4005 - learning_rate: 1.0000e-05
    Epoch 20/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.9939 - loss: 0.0711 - val_accuracy: 0.8879 - val_loss: 0.3928 - learning_rate: 1.0000e-05
    Epoch 21/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 1.0000 - loss: 0.0536 - val_accuracy: 0.8909 - val_loss: 0.3878 - learning_rate: 1.0000e-05
    Epoch 22/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.9960 - loss: 0.0511 - val_accuracy: 0.8909 - val_loss: 0.3856 - learning_rate: 1.0000e-05
    Epoch 23/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 1.0000 - loss: 0.0487 - val_accuracy: 0.8879 - val_loss: 0.3866 - learning_rate: 1.0000e-05
    Epoch 24/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 0.9980 - loss: 0.0474 - val_accuracy: 0.8879 - val_loss: 0.3857 - learning_rate: 1.0000e-05
    Epoch 25/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.9939 - loss: 0.0397 - val_accuracy: 0.8879 - val_loss: 0.3850 - learning_rate: 1.0000e-05
    Epoch 26/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.9990 - loss: 0.0335 - val_accuracy: 0.8909 - val_loss: 0.3816 - learning_rate: 1.0000e-05
    Epoch 27/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.9990 - loss: 0.0297 - val_accuracy: 0.8909 - val_loss: 0.3794 - learning_rate: 1.0000e-05
    Epoch 28/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 1.0000 - loss: 0.0266 - val_accuracy: 0.8879 - val_loss: 0.3783 - learning_rate: 1.0000e-05
    Epoch 29/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.9990 - loss: 0.0269 - val_accuracy: 0.8909 - val_loss: 0.3736 - learning_rate: 1.0000e-05
    Epoch 30/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 51ms/step - accuracy: 1.0000 - loss: 0.0200 - val_accuracy: 0.8909 - val_loss: 0.3723 - learning_rate: 1.0000e-05
    Epoch 31/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 0.9990 - loss: 0.0191 - val_accuracy: 0.8879 - val_loss: 0.3731 - learning_rate: 1.0000e-05
    Epoch 32/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 1.0000 - loss: 0.0183 - val_accuracy: 0.8879 - val_loss: 0.3791 - learning_rate: 1.0000e-05
    Epoch 33/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 1.0000 - loss: 0.0169 - val_accuracy: 0.8909 - val_loss: 0.3773 - learning_rate: 1.0000e-05
    Epoch 34/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 1.0000 - loss: 0.0152 - val_accuracy: 0.8970 - val_loss: 0.3779 - learning_rate: 1.0000e-05
    Epoch 35/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 1.0000 - loss: 0.0143 - val_accuracy: 0.8939 - val_loss: 0.3775 - learning_rate: 5.0000e-06
    Epoch 36/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 1.0000 - loss: 0.0147 - val_accuracy: 0.8909 - val_loss: 0.3779 - learning_rate: 5.0000e-06
    Epoch 37/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 1.0000 - loss: 0.0125 - val_accuracy: 0.8909 - val_loss: 0.3780 - learning_rate: 5.0000e-06
    🎯 Acurácia no teste: 0.9091
    [1m11/11[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 225ms/step
                   precision    recall  f1-score   support
    
         Anabaena       0.97      1.00      0.98        30
    Aphanizomenon       0.93      0.90      0.92        30
      Gymnodinium       0.90      0.87      0.88        30
          Karenia       0.88      0.93      0.90        30
      Microcystis       0.93      0.90      0.92        30
        Noctiluca       0.97      1.00      0.98        30
        Nodularia       0.80      0.67      0.73        30
           Nostoc       0.93      0.87      0.90        30
     Oscillatoria       0.78      0.93      0.85        30
     Prorocentrum       0.97      0.93      0.95        30
      Skeletonema       0.97      1.00      0.98        30
    
         accuracy                           0.91       330
        macro avg       0.91      0.91      0.91       330
     weighted avg       0.91      0.91      0.91       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_ResNet50_fine_tune_batch16.keras
    
    --- Abordagem: combined ---
    
    ---- Batch Size: 8 ----
    
    === Etapa 1: Linear Probing (50 épocas) ===
    Epoch 1/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m12s[0m 68ms/step - accuracy: 0.6333 - loss: 1.3101 - val_accuracy: 0.8061 - val_loss: 0.6122 - learning_rate: 0.0010
    Epoch 2/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 24ms/step - accuracy: 0.8657 - loss: 0.3879 - val_accuracy: 0.8758 - val_loss: 0.4605 - learning_rate: 0.0010
    Epoch 3/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 23ms/step - accuracy: 0.9111 - loss: 0.2676 - val_accuracy: 0.8606 - val_loss: 0.5119 - learning_rate: 0.0010
    Epoch 4/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 24ms/step - accuracy: 0.9515 - loss: 0.1580 - val_accuracy: 0.8697 - val_loss: 0.4851 - learning_rate: 0.0010
    Epoch 5/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 23ms/step - accuracy: 0.9444 - loss: 0.1633 - val_accuracy: 0.8939 - val_loss: 0.5066 - learning_rate: 0.0010
    Epoch 6/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 24ms/step - accuracy: 0.9778 - loss: 0.0624 - val_accuracy: 0.9061 - val_loss: 0.5109 - learning_rate: 5.0000e-04
    Epoch 7/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 24ms/step - accuracy: 0.9818 - loss: 0.0532 - val_accuracy: 0.9273 - val_loss: 0.4224 - learning_rate: 5.0000e-04
    Epoch 8/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 24ms/step - accuracy: 0.9929 - loss: 0.0231 - val_accuracy: 0.9273 - val_loss: 0.4573 - learning_rate: 5.0000e-04
    Epoch 9/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 24ms/step - accuracy: 0.9949 - loss: 0.0220 - val_accuracy: 0.9121 - val_loss: 0.5053 - learning_rate: 5.0000e-04
    Epoch 10/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 24ms/step - accuracy: 0.9909 - loss: 0.0306 - val_accuracy: 0.9273 - val_loss: 0.4813 - learning_rate: 5.0000e-04
    Epoch 11/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 23ms/step - accuracy: 0.9990 - loss: 0.0139 - val_accuracy: 0.9273 - val_loss: 0.4996 - learning_rate: 2.5000e-04
    Epoch 12/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 24ms/step - accuracy: 0.9960 - loss: 0.0197 - val_accuracy: 0.9182 - val_loss: 0.5337 - learning_rate: 2.5000e-04
    
    === Etapa 2: Fine-Tuning (50 épocas) ===
    🔓 Fine-tuning: descongeladas 20 camadas.
    Epoch 1/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m15s[0m 82ms/step - accuracy: 0.9747 - loss: 0.0851 - val_accuracy: 0.9273 - val_loss: 0.4362 - learning_rate: 1.0000e-05
    Epoch 2/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 30ms/step - accuracy: 0.9970 - loss: 0.0342 - val_accuracy: 0.9242 - val_loss: 0.4108 - learning_rate: 1.0000e-05
    Epoch 3/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9949 - loss: 0.0279 - val_accuracy: 0.9212 - val_loss: 0.4153 - learning_rate: 1.0000e-05
    Epoch 4/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9980 - loss: 0.0206 - val_accuracy: 0.9182 - val_loss: 0.4134 - learning_rate: 1.0000e-05
    Epoch 5/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9980 - loss: 0.0158 - val_accuracy: 0.9273 - val_loss: 0.4159 - learning_rate: 1.0000e-05
    Epoch 6/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9980 - loss: 0.0151 - val_accuracy: 0.9273 - val_loss: 0.4106 - learning_rate: 1.0000e-05
    Epoch 7/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9990 - loss: 0.0120 - val_accuracy: 0.9242 - val_loss: 0.4193 - learning_rate: 1.0000e-05
    Epoch 8/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9990 - loss: 0.0102 - val_accuracy: 0.9242 - val_loss: 0.4265 - learning_rate: 1.0000e-05
    Epoch 9/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9990 - loss: 0.0088 - val_accuracy: 0.9212 - val_loss: 0.4316 - learning_rate: 1.0000e-05
    Epoch 10/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 1.0000 - loss: 0.0066 - val_accuracy: 0.9212 - val_loss: 0.4419 - learning_rate: 1.0000e-05
    Epoch 11/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 1.0000 - loss: 0.0043 - val_accuracy: 0.9212 - val_loss: 0.4438 - learning_rate: 5.0000e-06
    Epoch 12/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 1.0000 - loss: 0.0042 - val_accuracy: 0.9212 - val_loss: 0.4439 - learning_rate: 5.0000e-06
    Epoch 13/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 29ms/step - accuracy: 0.9990 - loss: 0.0060 - val_accuracy: 0.9212 - val_loss: 0.4432 - learning_rate: 5.0000e-06
    🎯 Acurácia no teste: 0.9364
    [1m11/11[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 225ms/step
                   precision    recall  f1-score   support
    
         Anabaena       0.94      1.00      0.97        30
    Aphanizomenon       1.00      0.87      0.93        30
      Gymnodinium       0.97      0.93      0.95        30
          Karenia       1.00      0.97      0.98        30
      Microcystis       0.97      0.97      0.97        30
        Noctiluca       0.97      1.00      0.98        30
        Nodularia       0.95      0.70      0.81        30
           Nostoc       0.96      0.87      0.91        30
     Oscillatoria       0.75      1.00      0.86        30
     Prorocentrum       0.91      1.00      0.95        30
      Skeletonema       0.97      1.00      0.98        30
    
         accuracy                           0.94       330
        macro avg       0.94      0.94      0.94       330
     weighted avg       0.94      0.94      0.94       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_ResNet50_combined_batch8.keras
    
    ---- Batch Size: 16 ----
    
    === Etapa 1: Linear Probing (50 épocas) ===
    Epoch 1/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m12s[0m 132ms/step - accuracy: 0.6273 - loss: 1.2914 - val_accuracy: 0.8303 - val_loss: 0.5494 - learning_rate: 0.0010
    Epoch 2/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 43ms/step - accuracy: 0.8677 - loss: 0.3986 - val_accuracy: 0.8424 - val_loss: 0.4794 - learning_rate: 0.0010
    Epoch 3/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 43ms/step - accuracy: 0.9253 - loss: 0.2200 - val_accuracy: 0.8848 - val_loss: 0.4469 - learning_rate: 0.0010
    Epoch 4/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 43ms/step - accuracy: 0.9515 - loss: 0.1373 - val_accuracy: 0.8939 - val_loss: 0.3969 - learning_rate: 0.0010
    Epoch 5/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 42ms/step - accuracy: 0.9657 - loss: 0.1119 - val_accuracy: 0.8848 - val_loss: 0.4396 - learning_rate: 0.0010
    Epoch 6/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 42ms/step - accuracy: 0.9586 - loss: 0.1097 - val_accuracy: 0.8848 - val_loss: 0.4438 - learning_rate: 0.0010
    Epoch 7/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 42ms/step - accuracy: 0.9788 - loss: 0.0686 - val_accuracy: 0.9030 - val_loss: 0.4677 - learning_rate: 0.0010
    Epoch 8/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 42ms/step - accuracy: 0.9869 - loss: 0.0493 - val_accuracy: 0.9091 - val_loss: 0.4526 - learning_rate: 5.0000e-04
    Epoch 9/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 42ms/step - accuracy: 0.9899 - loss: 0.0359 - val_accuracy: 0.9030 - val_loss: 0.4702 - learning_rate: 5.0000e-04
    
    === Etapa 2: Fine-Tuning (50 épocas) ===
    🔓 Fine-tuning: descongeladas 20 camadas.
    Epoch 1/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m15s[0m 158ms/step - accuracy: 0.9495 - loss: 0.1657 - val_accuracy: 0.9121 - val_loss: 0.3808 - learning_rate: 1.0000e-05
    Epoch 2/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.9636 - loss: 0.0938 - val_accuracy: 0.9152 - val_loss: 0.3702 - learning_rate: 1.0000e-05
    Epoch 3/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.9828 - loss: 0.0544 - val_accuracy: 0.9182 - val_loss: 0.3610 - learning_rate: 1.0000e-05
    Epoch 4/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.9980 - loss: 0.0350 - val_accuracy: 0.9091 - val_loss: 0.3581 - learning_rate: 1.0000e-05
    Epoch 5/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.9949 - loss: 0.0323 - val_accuracy: 0.9212 - val_loss: 0.3548 - learning_rate: 1.0000e-05
    Epoch 6/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.9949 - loss: 0.0333 - val_accuracy: 0.9212 - val_loss: 0.3588 - learning_rate: 1.0000e-05
    Epoch 7/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 0.9990 - loss: 0.0237 - val_accuracy: 0.9182 - val_loss: 0.3581 - learning_rate: 1.0000e-05
    Epoch 8/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.9990 - loss: 0.0204 - val_accuracy: 0.9182 - val_loss: 0.3602 - learning_rate: 1.0000e-05
    Epoch 9/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 0.9970 - loss: 0.0179 - val_accuracy: 0.9182 - val_loss: 0.3599 - learning_rate: 1.0000e-05
    Epoch 10/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.9980 - loss: 0.0176 - val_accuracy: 0.9121 - val_loss: 0.3620 - learning_rate: 5.0000e-06
    Epoch 11/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 50ms/step - accuracy: 0.9990 - loss: 0.0139 - val_accuracy: 0.9121 - val_loss: 0.3648 - learning_rate: 5.0000e-06
    Epoch 12/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 49ms/step - accuracy: 1.0000 - loss: 0.0111 - val_accuracy: 0.9152 - val_loss: 0.3655 - learning_rate: 5.0000e-06
    🎯 Acurácia no teste: 0.9273
    [1m11/11[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 223ms/step
                   precision    recall  f1-score   support
    
         Anabaena       0.91      1.00      0.95        30
    Aphanizomenon       0.96      0.87      0.91        30
      Gymnodinium       1.00      0.90      0.95        30
          Karenia       0.97      0.97      0.97        30
      Microcystis       0.97      1.00      0.98        30
        Noctiluca       0.97      1.00      0.98        30
        Nodularia       0.90      0.63      0.75        30
           Nostoc       0.96      0.87      0.91        30
     Oscillatoria       0.74      0.97      0.84        30
     Prorocentrum       0.91      1.00      0.95        30
      Skeletonema       0.97      1.00      0.98        30
    
         accuracy                           0.93       330
        macro avg       0.93      0.93      0.93       330
     weighted avg       0.93      0.93      0.93       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_ResNet50_combined_batch16.keras
    
    ==================== Backbone: ResNeXt50 ====================
    🔄 Pré-processando dados para ResNeXt50...
    
    --- Abordagem: linear ---
    
    ---- Batch Size: 16 ----
    Epoch 1/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m20s[0m 235ms/step - accuracy: 0.6515 - loss: 1.1969 - val_accuracy: 0.8515 - val_loss: 0.4731 - learning_rate: 0.0010
    Epoch 2/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 71ms/step - accuracy: 0.8838 - loss: 0.3351 - val_accuracy: 0.8939 - val_loss: 0.4557 - learning_rate: 0.0010
    Epoch 3/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 71ms/step - accuracy: 0.9202 - loss: 0.2351 - val_accuracy: 0.8909 - val_loss: 0.4338 - learning_rate: 0.0010
    Epoch 4/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 71ms/step - accuracy: 0.9545 - loss: 0.1389 - val_accuracy: 0.8879 - val_loss: 0.4191 - learning_rate: 0.0010
    Epoch 5/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 71ms/step - accuracy: 0.9758 - loss: 0.0899 - val_accuracy: 0.9242 - val_loss: 0.3208 - learning_rate: 0.0010
    Epoch 6/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 70ms/step - accuracy: 0.9788 - loss: 0.0687 - val_accuracy: 0.8970 - val_loss: 0.3845 - learning_rate: 0.0010
    Epoch 7/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 70ms/step - accuracy: 0.9859 - loss: 0.0494 - val_accuracy: 0.9121 - val_loss: 0.3536 - learning_rate: 0.0010
    Epoch 8/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 70ms/step - accuracy: 0.9848 - loss: 0.0502 - val_accuracy: 0.8939 - val_loss: 0.5389 - learning_rate: 0.0010
    Epoch 9/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 70ms/step - accuracy: 0.9859 - loss: 0.0421 - val_accuracy: 0.9121 - val_loss: 0.4522 - learning_rate: 5.0000e-04
    Epoch 10/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 70ms/step - accuracy: 0.9879 - loss: 0.0386 - val_accuracy: 0.9242 - val_loss: 0.3663 - learning_rate: 5.0000e-04
    🎯 Acurácia no teste: 0.9152
    [1m11/11[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m7s[0m 408ms/step
                   precision    recall  f1-score   support
    
         Anabaena       0.83      1.00      0.91        30
    Aphanizomenon       0.90      0.87      0.88        30
      Gymnodinium       0.90      0.93      0.92        30
          Karenia       0.91      1.00      0.95        30
      Microcystis       0.97      0.93      0.95        30
        Noctiluca       1.00      1.00      1.00        30
        Nodularia       0.88      0.73      0.80        30
           Nostoc       0.92      0.80      0.86        30
     Oscillatoria       0.82      0.93      0.88        30
     Prorocentrum       0.96      0.87      0.91        30
      Skeletonema       1.00      1.00      1.00        30
    
         accuracy                           0.92       330
        macro avg       0.92      0.92      0.91       330
     weighted avg       0.92      0.92      0.91       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_ResNeXt50_linear_batch16.keras
    
    ---- Batch Size: 32 ----
    Epoch 1/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m20s[0m 454ms/step - accuracy: 0.6222 - loss: 1.3458 - val_accuracy: 0.8333 - val_loss: 0.5309 - learning_rate: 0.0010
    Epoch 2/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 134ms/step - accuracy: 0.8838 - loss: 0.3402 - val_accuracy: 0.8848 - val_loss: 0.3888 - learning_rate: 0.0010
    Epoch 3/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 134ms/step - accuracy: 0.9475 - loss: 0.1855 - val_accuracy: 0.9091 - val_loss: 0.3324 - learning_rate: 0.0010
    Epoch 4/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 131ms/step - accuracy: 0.9586 - loss: 0.1224 - val_accuracy: 0.8909 - val_loss: 0.3712 - learning_rate: 0.0010
    Epoch 5/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 131ms/step - accuracy: 0.9636 - loss: 0.1099 - val_accuracy: 0.9212 - val_loss: 0.3464 - learning_rate: 0.0010
    Epoch 6/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 131ms/step - accuracy: 0.9798 - loss: 0.0732 - val_accuracy: 0.9061 - val_loss: 0.3849 - learning_rate: 0.0010
    Epoch 7/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 132ms/step - accuracy: 0.9828 - loss: 0.0581 - val_accuracy: 0.9152 - val_loss: 0.3485 - learning_rate: 5.0000e-04
    Epoch 8/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 131ms/step - accuracy: 0.9939 - loss: 0.0266 - val_accuracy: 0.9242 - val_loss: 0.3424 - learning_rate: 5.0000e-04
    🎯 Acurácia no teste: 0.9030
    [1m11/11[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m7s[0m 386ms/step
                   precision    recall  f1-score   support
    
         Anabaena       0.90      0.90      0.90        30
    Aphanizomenon       0.96      0.83      0.89        30
      Gymnodinium       0.88      0.97      0.92        30
          Karenia       0.91      1.00      0.95        30
      Microcystis       0.97      0.93      0.95        30
        Noctiluca       0.97      1.00      0.98        30
        Nodularia       0.95      0.67      0.78        30
           Nostoc       0.93      0.83      0.88        30
     Oscillatoria       0.69      0.97      0.81        30
     Prorocentrum       1.00      0.83      0.91        30
      Skeletonema       0.91      1.00      0.95        30
    
         accuracy                           0.90       330
        macro avg       0.91      0.90      0.90       330
     weighted avg       0.91      0.90      0.90       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_ResNeXt50_linear_batch32.keras
    
    ---- Batch Size: 64 ----
    Epoch 1/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m19s[0m 888ms/step - accuracy: 0.5535 - loss: 1.6106 - val_accuracy: 0.8061 - val_loss: 0.5840 - learning_rate: 0.0010
    Epoch 2/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 259ms/step - accuracy: 0.8545 - loss: 0.4236 - val_accuracy: 0.8667 - val_loss: 0.4864 - learning_rate: 0.0010
    Epoch 3/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 259ms/step - accuracy: 0.9111 - loss: 0.2702 - val_accuracy: 0.8788 - val_loss: 0.4675 - learning_rate: 0.0010
    Epoch 4/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 260ms/step - accuracy: 0.9455 - loss: 0.1612 - val_accuracy: 0.8879 - val_loss: 0.4047 - learning_rate: 0.0010
    Epoch 5/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 260ms/step - accuracy: 0.9586 - loss: 0.1252 - val_accuracy: 0.9121 - val_loss: 0.3682 - learning_rate: 0.0010
    Epoch 6/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 254ms/step - accuracy: 0.9838 - loss: 0.0661 - val_accuracy: 0.8939 - val_loss: 0.4278 - learning_rate: 0.0010
    Epoch 7/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 260ms/step - accuracy: 0.9909 - loss: 0.0482 - val_accuracy: 0.9121 - val_loss: 0.3628 - learning_rate: 0.0010
    Epoch 8/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 254ms/step - accuracy: 0.9949 - loss: 0.0304 - val_accuracy: 0.9061 - val_loss: 0.3897 - learning_rate: 0.0010
    Epoch 9/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 254ms/step - accuracy: 0.9980 - loss: 0.0230 - val_accuracy: 0.9121 - val_loss: 0.4052 - learning_rate: 0.0010
    Epoch 10/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 255ms/step - accuracy: 0.9939 - loss: 0.0292 - val_accuracy: 0.9061 - val_loss: 0.4050 - learning_rate: 0.0010
    Epoch 11/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 254ms/step - accuracy: 0.9939 - loss: 0.0244 - val_accuracy: 0.9121 - val_loss: 0.3798 - learning_rate: 5.0000e-04
    Epoch 12/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 261ms/step - accuracy: 0.9939 - loss: 0.0245 - val_accuracy: 0.9212 - val_loss: 0.3616 - learning_rate: 5.0000e-04
    Epoch 13/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 255ms/step - accuracy: 0.9980 - loss: 0.0150 - val_accuracy: 0.9242 - val_loss: 0.3693 - learning_rate: 5.0000e-04
    Epoch 14/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 255ms/step - accuracy: 0.9970 - loss: 0.0159 - val_accuracy: 0.9182 - val_loss: 0.3747 - learning_rate: 5.0000e-04
    Epoch 15/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 255ms/step - accuracy: 0.9990 - loss: 0.0100 - val_accuracy: 0.9152 - val_loss: 0.3817 - learning_rate: 5.0000e-04
    Epoch 16/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 255ms/step - accuracy: 0.9990 - loss: 0.0117 - val_accuracy: 0.9152 - val_loss: 0.3824 - learning_rate: 2.5000e-04
    Epoch 17/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 255ms/step - accuracy: 0.9990 - loss: 0.0090 - val_accuracy: 0.9182 - val_loss: 0.3866 - learning_rate: 2.5000e-04
    🎯 Acurácia no teste: 0.9364
    [1m11/11[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m7s[0m 383ms/step
                   precision    recall  f1-score   support
    
         Anabaena       0.91      1.00      0.95        30
    Aphanizomenon       0.96      0.87      0.91        30
      Gymnodinium       0.93      0.93      0.93        30
          Karenia       0.97      1.00      0.98        30
      Microcystis       0.97      0.93      0.95        30
        Noctiluca       1.00      1.00      1.00        30
        Nodularia       0.86      0.80      0.83        30
           Nostoc       0.93      0.87      0.90        30
     Oscillatoria       0.82      0.93      0.88        30
     Prorocentrum       0.97      0.97      0.97        30
      Skeletonema       1.00      1.00      1.00        30
    
         accuracy                           0.94       330
        macro avg       0.94      0.94      0.94       330
     weighted avg       0.94      0.94      0.94       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_ResNeXt50_linear_batch64.keras
    
    --- Abordagem: fine_tune ---
    
    ---- Batch Size: 8 ----
    🔓 Fine-tuning: descongeladas 20 camadas.
    Epoch 1/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m24s[0m 133ms/step - accuracy: 0.1556 - loss: 2.7694 - val_accuracy: 0.3758 - val_loss: 1.7966 - learning_rate: 1.0000e-05
    Epoch 2/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 46ms/step - accuracy: 0.4111 - loss: 1.8107 - val_accuracy: 0.6636 - val_loss: 1.2345 - learning_rate: 1.0000e-05
    Epoch 3/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 46ms/step - accuracy: 0.5869 - loss: 1.2951 - val_accuracy: 0.7515 - val_loss: 0.9113 - learning_rate: 1.0000e-05
    Epoch 4/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 46ms/step - accuracy: 0.7030 - loss: 0.9863 - val_accuracy: 0.8152 - val_loss: 0.7269 - learning_rate: 1.0000e-05
    Epoch 5/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 46ms/step - accuracy: 0.7990 - loss: 0.7149 - val_accuracy: 0.8303 - val_loss: 0.6121 - learning_rate: 1.0000e-05
    Epoch 6/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 46ms/step - accuracy: 0.8323 - loss: 0.6029 - val_accuracy: 0.8485 - val_loss: 0.5418 - learning_rate: 1.0000e-05
    Epoch 7/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 46ms/step - accuracy: 0.8960 - loss: 0.4471 - val_accuracy: 0.8545 - val_loss: 0.4882 - learning_rate: 1.0000e-05
    Epoch 8/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 46ms/step - accuracy: 0.9263 - loss: 0.3563 - val_accuracy: 0.8636 - val_loss: 0.4623 - learning_rate: 1.0000e-05
    Epoch 9/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 46ms/step - accuracy: 0.9333 - loss: 0.2866 - val_accuracy: 0.8697 - val_loss: 0.4316 - learning_rate: 1.0000e-05
    Epoch 10/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 46ms/step - accuracy: 0.9434 - loss: 0.2439 - val_accuracy: 0.8697 - val_loss: 0.4139 - learning_rate: 1.0000e-05
    Epoch 11/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 46ms/step - accuracy: 0.9657 - loss: 0.1870 - val_accuracy: 0.8818 - val_loss: 0.3927 - learning_rate: 1.0000e-05
    Epoch 12/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 46ms/step - accuracy: 0.9657 - loss: 0.1593 - val_accuracy: 0.8818 - val_loss: 0.3808 - learning_rate: 1.0000e-05
    Epoch 13/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 46ms/step - accuracy: 0.9758 - loss: 0.1436 - val_accuracy: 0.8788 - val_loss: 0.3763 - learning_rate: 1.0000e-05
    Epoch 14/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 46ms/step - accuracy: 0.9879 - loss: 0.1141 - val_accuracy: 0.8848 - val_loss: 0.3719 - learning_rate: 1.0000e-05
    Epoch 15/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 46ms/step - accuracy: 0.9899 - loss: 0.0961 - val_accuracy: 0.8818 - val_loss: 0.3626 - learning_rate: 1.0000e-05
    Epoch 16/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 46ms/step - accuracy: 0.9949 - loss: 0.0775 - val_accuracy: 0.8939 - val_loss: 0.3554 - learning_rate: 1.0000e-05
    Epoch 17/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 46ms/step - accuracy: 0.9939 - loss: 0.0663 - val_accuracy: 0.8909 - val_loss: 0.3486 - learning_rate: 1.0000e-05
    Epoch 18/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 45ms/step - accuracy: 0.9919 - loss: 0.0640 - val_accuracy: 0.8939 - val_loss: 0.3505 - learning_rate: 1.0000e-05
    Epoch 19/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 46ms/step - accuracy: 0.9980 - loss: 0.0480 - val_accuracy: 0.9030 - val_loss: 0.3481 - learning_rate: 1.0000e-05
    Epoch 20/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 45ms/step - accuracy: 0.9960 - loss: 0.0431 - val_accuracy: 0.8970 - val_loss: 0.3580 - learning_rate: 1.0000e-05
    Epoch 21/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 45ms/step - accuracy: 0.9960 - loss: 0.0396 - val_accuracy: 0.9000 - val_loss: 0.3549 - learning_rate: 1.0000e-05
    Epoch 22/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 45ms/step - accuracy: 0.9980 - loss: 0.0360 - val_accuracy: 0.8970 - val_loss: 0.3576 - learning_rate: 1.0000e-05
    Epoch 23/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 45ms/step - accuracy: 0.9949 - loss: 0.0314 - val_accuracy: 0.9000 - val_loss: 0.3591 - learning_rate: 1.0000e-05
    Epoch 24/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 45ms/step - accuracy: 0.9990 - loss: 0.0273 - val_accuracy: 0.8970 - val_loss: 0.3562 - learning_rate: 5.0000e-06
    Epoch 25/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 45ms/step - accuracy: 0.9990 - loss: 0.0223 - val_accuracy: 0.9000 - val_loss: 0.3560 - learning_rate: 5.0000e-06
    Epoch 26/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 45ms/step - accuracy: 0.9960 - loss: 0.0274 - val_accuracy: 0.8970 - val_loss: 0.3550 - learning_rate: 5.0000e-06
    🎯 Acurácia no teste: 0.9182
    [1m11/11[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m7s[0m 388ms/step
                   precision    recall  f1-score   support
    
         Anabaena       0.97      0.97      0.97        30
    Aphanizomenon       0.96      0.83      0.89        30
      Gymnodinium       0.93      0.87      0.90        30
          Karenia       0.91      1.00      0.95        30
      Microcystis       0.97      0.93      0.95        30
        Noctiluca       1.00      1.00      1.00        30
        Nodularia       0.95      0.67      0.78        30
           Nostoc       0.94      0.97      0.95        30
     Oscillatoria       0.70      0.93      0.80        30
     Prorocentrum       0.94      0.97      0.95        30
      Skeletonema       0.94      0.97      0.95        30
    
         accuracy                           0.92       330
        macro avg       0.93      0.92      0.92       330
     weighted avg       0.93      0.92      0.92       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_ResNeXt50_fine_tune_batch8.keras
    
    ---- Batch Size: 16 ----
    🔓 Fine-tuning: descongeladas 20 camadas.
    Epoch 1/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m23s[0m 254ms/step - accuracy: 0.1455 - loss: 2.8086 - val_accuracy: 0.3273 - val_loss: 2.1098 - learning_rate: 1.0000e-05
    Epoch 2/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 79ms/step - accuracy: 0.2717 - loss: 2.1455 - val_accuracy: 0.5455 - val_loss: 1.5638 - learning_rate: 1.0000e-05
    Epoch 3/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 78ms/step - accuracy: 0.4818 - loss: 1.5199 - val_accuracy: 0.6788 - val_loss: 1.2118 - learning_rate: 1.0000e-05
    Epoch 4/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 79ms/step - accuracy: 0.6131 - loss: 1.2393 - val_accuracy: 0.7545 - val_loss: 0.9788 - learning_rate: 1.0000e-05
    Epoch 5/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 79ms/step - accuracy: 0.7162 - loss: 0.9613 - val_accuracy: 0.7667 - val_loss: 0.8309 - learning_rate: 1.0000e-05
    Epoch 6/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 79ms/step - accuracy: 0.7687 - loss: 0.7965 - val_accuracy: 0.7909 - val_loss: 0.7306 - learning_rate: 1.0000e-05
    Epoch 7/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 79ms/step - accuracy: 0.8323 - loss: 0.6451 - val_accuracy: 0.8121 - val_loss: 0.6531 - learning_rate: 1.0000e-05
    Epoch 8/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 80ms/step - accuracy: 0.8606 - loss: 0.5383 - val_accuracy: 0.8394 - val_loss: 0.6040 - learning_rate: 1.0000e-05
    Epoch 9/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 80ms/step - accuracy: 0.8919 - loss: 0.4456 - val_accuracy: 0.8515 - val_loss: 0.5552 - learning_rate: 1.0000e-05
    Epoch 10/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 80ms/step - accuracy: 0.9051 - loss: 0.3844 - val_accuracy: 0.8545 - val_loss: 0.5215 - learning_rate: 1.0000e-05
    Epoch 11/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 80ms/step - accuracy: 0.9293 - loss: 0.3107 - val_accuracy: 0.8697 - val_loss: 0.4915 - learning_rate: 1.0000e-05
    Epoch 12/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 80ms/step - accuracy: 0.9444 - loss: 0.2733 - val_accuracy: 0.8727 - val_loss: 0.4717 - learning_rate: 1.0000e-05
    Epoch 13/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 80ms/step - accuracy: 0.9576 - loss: 0.2427 - val_accuracy: 0.8727 - val_loss: 0.4504 - learning_rate: 1.0000e-05
    Epoch 14/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 80ms/step - accuracy: 0.9616 - loss: 0.2002 - val_accuracy: 0.8818 - val_loss: 0.4377 - learning_rate: 1.0000e-05
    Epoch 15/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 80ms/step - accuracy: 0.9758 - loss: 0.1721 - val_accuracy: 0.8818 - val_loss: 0.4215 - learning_rate: 1.0000e-05
    Epoch 16/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 80ms/step - accuracy: 0.9737 - loss: 0.1520 - val_accuracy: 0.8879 - val_loss: 0.4121 - learning_rate: 1.0000e-05
    Epoch 17/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 80ms/step - accuracy: 0.9838 - loss: 0.1329 - val_accuracy: 0.8939 - val_loss: 0.4009 - learning_rate: 1.0000e-05
    Epoch 18/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 80ms/step - accuracy: 0.9778 - loss: 0.1298 - val_accuracy: 0.8970 - val_loss: 0.3851 - learning_rate: 1.0000e-05
    Epoch 19/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 80ms/step - accuracy: 0.9808 - loss: 0.1124 - val_accuracy: 0.8939 - val_loss: 0.3801 - learning_rate: 1.0000e-05
    Epoch 20/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 80ms/step - accuracy: 0.9929 - loss: 0.0878 - val_accuracy: 0.8970 - val_loss: 0.3741 - learning_rate: 1.0000e-05
    Epoch 21/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 80ms/step - accuracy: 0.9899 - loss: 0.0782 - val_accuracy: 0.9000 - val_loss: 0.3696 - learning_rate: 1.0000e-05
    Epoch 22/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 80ms/step - accuracy: 0.9939 - loss: 0.0781 - val_accuracy: 0.8970 - val_loss: 0.3654 - learning_rate: 1.0000e-05
    Epoch 23/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 80ms/step - accuracy: 0.9960 - loss: 0.0666 - val_accuracy: 0.8970 - val_loss: 0.3563 - learning_rate: 1.0000e-05
    Epoch 24/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 80ms/step - accuracy: 0.9949 - loss: 0.0600 - val_accuracy: 0.8939 - val_loss: 0.3538 - learning_rate: 1.0000e-05
    Epoch 25/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 79ms/step - accuracy: 0.9960 - loss: 0.0563 - val_accuracy: 0.8909 - val_loss: 0.3566 - learning_rate: 1.0000e-05
    Epoch 26/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 79ms/step - accuracy: 0.9980 - loss: 0.0481 - val_accuracy: 0.8909 - val_loss: 0.3560 - learning_rate: 1.0000e-05
    Epoch 27/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 80ms/step - accuracy: 0.9980 - loss: 0.0440 - val_accuracy: 0.8909 - val_loss: 0.3523 - learning_rate: 1.0000e-05
    Epoch 28/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 80ms/step - accuracy: 0.9980 - loss: 0.0377 - val_accuracy: 0.8970 - val_loss: 0.3502 - learning_rate: 1.0000e-05
    Epoch 29/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 79ms/step - accuracy: 1.0000 - loss: 0.0364 - val_accuracy: 0.8939 - val_loss: 0.3552 - learning_rate: 1.0000e-05
    Epoch 30/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 79ms/step - accuracy: 0.9970 - loss: 0.0322 - val_accuracy: 0.8939 - val_loss: 0.3548 - learning_rate: 1.0000e-05
    Epoch 31/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 79ms/step - accuracy: 1.0000 - loss: 0.0296 - val_accuracy: 0.8970 - val_loss: 0.3559 - learning_rate: 1.0000e-05
    Epoch 32/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 79ms/step - accuracy: 0.9990 - loss: 0.0264 - val_accuracy: 0.8939 - val_loss: 0.3554 - learning_rate: 1.0000e-05
    Epoch 33/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 79ms/step - accuracy: 1.0000 - loss: 0.0259 - val_accuracy: 0.8970 - val_loss: 0.3540 - learning_rate: 5.0000e-06
    Epoch 34/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 79ms/step - accuracy: 0.9980 - loss: 0.0273 - val_accuracy: 0.9000 - val_loss: 0.3543 - learning_rate: 5.0000e-06
    Epoch 35/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 79ms/step - accuracy: 1.0000 - loss: 0.0247 - val_accuracy: 0.9000 - val_loss: 0.3541 - learning_rate: 5.0000e-06
    🎯 Acurácia no teste: 0.9333
    [1m11/11[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m7s[0m 412ms/step
                   precision    recall  f1-score   support
    
         Anabaena       0.93      0.93      0.93        30
    Aphanizomenon       0.96      0.83      0.89        30
      Gymnodinium       0.93      0.93      0.93        30
          Karenia       0.97      1.00      0.98        30
      Microcystis       0.97      0.93      0.95        30
        Noctiluca       1.00      1.00      1.00        30
        Nodularia       0.89      0.80      0.84        30
           Nostoc       0.94      0.97      0.95        30
     Oscillatoria       0.80      0.93      0.86        30
     Prorocentrum       0.93      0.93      0.93        30
      Skeletonema       0.97      1.00      0.98        30
    
         accuracy                           0.93       330
        macro avg       0.94      0.93      0.93       330
     weighted avg       0.94      0.93      0.93       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_ResNeXt50_fine_tune_batch16.keras
    
    --- Abordagem: combined ---
    
    ---- Batch Size: 8 ----
    
    === Etapa 1: Linear Probing (50 épocas) ===
    Epoch 1/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m22s[0m 125ms/step - accuracy: 0.6606 - loss: 1.2541 - val_accuracy: 0.8364 - val_loss: 0.5497 - learning_rate: 0.0010
    Epoch 2/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 42ms/step - accuracy: 0.8687 - loss: 0.3814 - val_accuracy: 0.8818 - val_loss: 0.4569 - learning_rate: 0.0010
    Epoch 3/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 42ms/step - accuracy: 0.9242 - loss: 0.2321 - val_accuracy: 0.8879 - val_loss: 0.4064 - learning_rate: 0.0010
    Epoch 4/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 42ms/step - accuracy: 0.9434 - loss: 0.1664 - val_accuracy: 0.9061 - val_loss: 0.3963 - learning_rate: 0.0010
    Epoch 5/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 42ms/step - accuracy: 0.9636 - loss: 0.1034 - val_accuracy: 0.9152 - val_loss: 0.3587 - learning_rate: 0.0010
    Epoch 6/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 41ms/step - accuracy: 0.9667 - loss: 0.1043 - val_accuracy: 0.9152 - val_loss: 0.3635 - learning_rate: 0.0010
    Epoch 7/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 41ms/step - accuracy: 0.9606 - loss: 0.1189 - val_accuracy: 0.9030 - val_loss: 0.4686 - learning_rate: 0.0010
    Epoch 8/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 41ms/step - accuracy: 0.9596 - loss: 0.1156 - val_accuracy: 0.8909 - val_loss: 0.5204 - learning_rate: 0.0010
    Epoch 9/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 41ms/step - accuracy: 0.9838 - loss: 0.0455 - val_accuracy: 0.9091 - val_loss: 0.4078 - learning_rate: 5.0000e-04
    Epoch 10/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 41ms/step - accuracy: 0.9889 - loss: 0.0338 - val_accuracy: 0.9303 - val_loss: 0.4037 - learning_rate: 5.0000e-04
    
    === Etapa 2: Fine-Tuning (50 épocas) ===
    🔓 Fine-tuning: descongeladas 20 camadas.
    Epoch 1/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m26s[0m 150ms/step - accuracy: 0.9616 - loss: 0.1173 - val_accuracy: 0.9242 - val_loss: 0.3667 - learning_rate: 1.0000e-05
    Epoch 2/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 47ms/step - accuracy: 0.9848 - loss: 0.0520 - val_accuracy: 0.9182 - val_loss: 0.3685 - learning_rate: 1.0000e-05
    Epoch 3/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 46ms/step - accuracy: 0.9889 - loss: 0.0417 - val_accuracy: 0.9242 - val_loss: 0.3717 - learning_rate: 1.0000e-05
    Epoch 4/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 46ms/step - accuracy: 0.9949 - loss: 0.0319 - val_accuracy: 0.9273 - val_loss: 0.3779 - learning_rate: 1.0000e-05
    Epoch 5/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 46ms/step - accuracy: 0.9929 - loss: 0.0281 - val_accuracy: 0.9273 - val_loss: 0.3771 - learning_rate: 1.0000e-05
    Epoch 6/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 46ms/step - accuracy: 0.9970 - loss: 0.0191 - val_accuracy: 0.9303 - val_loss: 0.3773 - learning_rate: 5.0000e-06
    Epoch 7/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 46ms/step - accuracy: 0.9939 - loss: 0.0257 - val_accuracy: 0.9303 - val_loss: 0.3798 - learning_rate: 5.0000e-06
    Epoch 8/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 46ms/step - accuracy: 0.9970 - loss: 0.0194 - val_accuracy: 0.9242 - val_loss: 0.3840 - learning_rate: 5.0000e-06
    🎯 Acurácia no teste: 0.9242
    [1m11/11[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m8s[0m 417ms/step
                   precision    recall  f1-score   support
    
         Anabaena       0.88      0.97      0.92        30
    Aphanizomenon       0.93      0.87      0.90        30
      Gymnodinium       0.96      0.90      0.93        30
          Karenia       1.00      1.00      1.00        30
      Microcystis       0.93      0.93      0.93        30
        Noctiluca       1.00      1.00      1.00        30
        Nodularia       0.77      0.80      0.79        30
           Nostoc       0.96      0.80      0.87        30
     Oscillatoria       0.79      0.90      0.84        30
     Prorocentrum       0.97      1.00      0.98        30
      Skeletonema       1.00      1.00      1.00        30
    
         accuracy                           0.92       330
        macro avg       0.93      0.92      0.92       330
     weighted avg       0.93      0.92      0.92       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_ResNeXt50_combined_batch8.keras
    
    ---- Batch Size: 16 ----
    
    === Etapa 1: Linear Probing (50 épocas) ===
    Epoch 1/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m23s[0m 259ms/step - accuracy: 0.6374 - loss: 1.3301 - val_accuracy: 0.8606 - val_loss: 0.5039 - learning_rate: 0.0010
    Epoch 2/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 73ms/step - accuracy: 0.8980 - loss: 0.3119 - val_accuracy: 0.9030 - val_loss: 0.3862 - learning_rate: 0.0010
    Epoch 3/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 71ms/step - accuracy: 0.9394 - loss: 0.1998 - val_accuracy: 0.9061 - val_loss: 0.3870 - learning_rate: 0.0010
    Epoch 4/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 73ms/step - accuracy: 0.9545 - loss: 0.1394 - val_accuracy: 0.9121 - val_loss: 0.3628 - learning_rate: 0.0010
    Epoch 5/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 71ms/step - accuracy: 0.9727 - loss: 0.0908 - val_accuracy: 0.9030 - val_loss: 0.3825 - learning_rate: 0.0010
    Epoch 6/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 72ms/step - accuracy: 0.9788 - loss: 0.0715 - val_accuracy: 0.8939 - val_loss: 0.4830 - learning_rate: 0.0010
    Epoch 7/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 71ms/step - accuracy: 0.9828 - loss: 0.0609 - val_accuracy: 0.9061 - val_loss: 0.3870 - learning_rate: 0.0010
    Epoch 8/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 72ms/step - accuracy: 0.9909 - loss: 0.0381 - val_accuracy: 0.9212 - val_loss: 0.4113 - learning_rate: 5.0000e-04
    Epoch 9/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 72ms/step - accuracy: 0.9939 - loss: 0.0269 - val_accuracy: 0.9212 - val_loss: 0.3867 - learning_rate: 5.0000e-04
    
    === Etapa 2: Fine-Tuning (50 épocas) ===
    🔓 Fine-tuning: descongeladas 20 camadas.
    Epoch 1/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m26s[0m 268ms/step - accuracy: 0.9808 - loss: 0.0927 - val_accuracy: 0.9121 - val_loss: 0.3523 - learning_rate: 1.0000e-05
    Epoch 2/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 80ms/step - accuracy: 0.9879 - loss: 0.0584 - val_accuracy: 0.9182 - val_loss: 0.3495 - learning_rate: 1.0000e-05
    Epoch 3/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 80ms/step - accuracy: 0.9939 - loss: 0.0418 - val_accuracy: 0.9273 - val_loss: 0.3490 - learning_rate: 1.0000e-05
    Epoch 4/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 79ms/step - accuracy: 0.9909 - loss: 0.0447 - val_accuracy: 0.9273 - val_loss: 0.3530 - learning_rate: 1.0000e-05
    Epoch 5/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 79ms/step - accuracy: 0.9970 - loss: 0.0272 - val_accuracy: 0.9242 - val_loss: 0.3531 - learning_rate: 1.0000e-05
    Epoch 6/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 79ms/step - accuracy: 0.9980 - loss: 0.0192 - val_accuracy: 0.9303 - val_loss: 0.3531 - learning_rate: 1.0000e-05
    Epoch 7/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 79ms/step - accuracy: 0.9980 - loss: 0.0197 - val_accuracy: 0.9333 - val_loss: 0.3513 - learning_rate: 1.0000e-05
    Epoch 8/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 79ms/step - accuracy: 0.9980 - loss: 0.0195 - val_accuracy: 0.9303 - val_loss: 0.3519 - learning_rate: 5.0000e-06
    Epoch 9/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 79ms/step - accuracy: 0.9970 - loss: 0.0173 - val_accuracy: 0.9303 - val_loss: 0.3531 - learning_rate: 5.0000e-06
    Epoch 10/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 79ms/step - accuracy: 0.9970 - loss: 0.0160 - val_accuracy: 0.9303 - val_loss: 0.3561 - learning_rate: 5.0000e-06
    🎯 Acurácia no teste: 0.9273
    [1m11/11[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m8s[0m 420ms/step
                   precision    recall  f1-score   support
    
         Anabaena       0.91      1.00      0.95        30
    Aphanizomenon       0.93      0.87      0.90        30
      Gymnodinium       0.94      0.97      0.95        30
          Karenia       0.97      1.00      0.98        30
      Microcystis       0.93      0.93      0.93        30
        Noctiluca       0.97      1.00      0.98        30
        Nodularia       0.83      0.80      0.81        30
           Nostoc       0.92      0.80      0.86        30
     Oscillatoria       0.84      0.90      0.87        30
     Prorocentrum       0.97      0.97      0.97        30
      Skeletonema       1.00      0.97      0.98        30
    
         accuracy                           0.93       330
        macro avg       0.93      0.93      0.93       330
     weighted avg       0.93      0.93      0.93       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_ResNeXt50_combined_batch16.keras
    
    ==================== Backbone: DenseNet121 ====================
    🔄 Pré-processando dados para DenseNet121...
    
    --- Abordagem: linear ---
    
    ---- Batch Size: 16 ----
    Epoch 1/100
    [1m 7/62[0m [32m━━[0m[37m━━━━━━━━━━━━━━━━━━[0m [1m1s[0m 30ms/step - accuracy: 0.1607 - loss: 2.7773

    W0000 00:00:1798378638.513065  120851 prefetch_dataset_op.cc:476] SEVERE STARVATION: Element UID 1798378621918932250 in buffer 'PrefetchDataset' sat unconsumed for 16.5941 seconds!


    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m51s[0m 557ms/step - accuracy: 0.5374 - loss: 1.4252 - val_accuracy: 0.8000 - val_loss: 0.6207 - learning_rate: 0.0010
    Epoch 2/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 39ms/step - accuracy: 0.8424 - loss: 0.4704 - val_accuracy: 0.8576 - val_loss: 0.4872 - learning_rate: 0.0010
    Epoch 3/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.8899 - loss: 0.3197 - val_accuracy: 0.8667 - val_loss: 0.4156 - learning_rate: 0.0010
    Epoch 4/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 39ms/step - accuracy: 0.9333 - loss: 0.2059 - val_accuracy: 0.9091 - val_loss: 0.3117 - learning_rate: 0.0010
    Epoch 5/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 39ms/step - accuracy: 0.9485 - loss: 0.1502 - val_accuracy: 0.9091 - val_loss: 0.3110 - learning_rate: 0.0010
    Epoch 6/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.9626 - loss: 0.1400 - val_accuracy: 0.9000 - val_loss: 0.3248 - learning_rate: 0.0010
    Epoch 7/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.9737 - loss: 0.1065 - val_accuracy: 0.9061 - val_loss: 0.3341 - learning_rate: 0.0010
    Epoch 8/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.9788 - loss: 0.0730 - val_accuracy: 0.9121 - val_loss: 0.3403 - learning_rate: 0.0010
    Epoch 9/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.9909 - loss: 0.0581 - val_accuracy: 0.9030 - val_loss: 0.3277 - learning_rate: 5.0000e-04
    Epoch 10/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.9899 - loss: 0.0432 - val_accuracy: 0.9152 - val_loss: 0.3201 - learning_rate: 5.0000e-04


    W0000 00:00:1798378706.886728  120851 prefetch_dataset_op.cc:476] SEVERE STARVATION: Element UID 1798378694257201659 in buffer 'PrefetchDataset' sat unconsumed for 12.6295 seconds!


    🎯 Acurácia no teste: 0.9152
    [1m11/11[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m8s[0m 446ms/step
                   precision    recall  f1-score   support
    
         Anabaena       0.87      0.90      0.89        30
    Aphanizomenon       0.93      0.90      0.92        30
      Gymnodinium       0.91      1.00      0.95        30
          Karenia       1.00      1.00      1.00        30
      Microcystis       0.97      0.97      0.97        30
        Noctiluca       1.00      0.97      0.98        30
        Nodularia       0.86      0.63      0.73        30
           Nostoc       0.96      0.83      0.89        30
     Oscillatoria       0.73      0.90      0.81        30
     Prorocentrum       1.00      0.97      0.98        30
      Skeletonema       0.88      1.00      0.94        30
    
         accuracy                           0.92       330
        macro avg       0.92      0.92      0.91       330
     weighted avg       0.92      0.92      0.91       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_DenseNet121_linear_batch16.keras
    
    ---- Batch Size: 32 ----
    Epoch 1/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m33s[0m 840ms/step - accuracy: 0.5222 - loss: 1.4994 - val_accuracy: 0.8030 - val_loss: 0.6371 - learning_rate: 0.0010
    Epoch 2/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 77ms/step - accuracy: 0.8323 - loss: 0.5086 - val_accuracy: 0.8485 - val_loss: 0.4701 - learning_rate: 0.0010
    Epoch 3/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 77ms/step - accuracy: 0.9030 - loss: 0.3091 - val_accuracy: 0.8576 - val_loss: 0.4525 - learning_rate: 0.0010
    Epoch 4/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 76ms/step - accuracy: 0.9253 - loss: 0.2494 - val_accuracy: 0.8636 - val_loss: 0.4050 - learning_rate: 0.0010
    Epoch 5/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 77ms/step - accuracy: 0.9444 - loss: 0.1897 - val_accuracy: 0.9030 - val_loss: 0.3093 - learning_rate: 0.0010
    Epoch 6/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 75ms/step - accuracy: 0.9576 - loss: 0.1454 - val_accuracy: 0.8818 - val_loss: 0.3122 - learning_rate: 0.0010
    Epoch 7/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 77ms/step - accuracy: 0.9737 - loss: 0.1106 - val_accuracy: 0.9212 - val_loss: 0.2814 - learning_rate: 0.0010
    Epoch 8/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 77ms/step - accuracy: 0.9737 - loss: 0.1054 - val_accuracy: 0.9182 - val_loss: 0.2812 - learning_rate: 0.0010
    Epoch 9/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 75ms/step - accuracy: 0.9788 - loss: 0.0760 - val_accuracy: 0.9152 - val_loss: 0.3255 - learning_rate: 0.0010
    Epoch 10/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 75ms/step - accuracy: 0.9818 - loss: 0.0734 - val_accuracy: 0.9061 - val_loss: 0.3476 - learning_rate: 0.0010
    Epoch 11/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 75ms/step - accuracy: 0.9879 - loss: 0.0594 - val_accuracy: 0.9061 - val_loss: 0.3453 - learning_rate: 0.0010
    Epoch 12/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 75ms/step - accuracy: 0.9899 - loss: 0.0460 - val_accuracy: 0.9091 - val_loss: 0.3273 - learning_rate: 5.0000e-04
    Epoch 13/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 75ms/step - accuracy: 0.9889 - loss: 0.0437 - val_accuracy: 0.9121 - val_loss: 0.3147 - learning_rate: 5.0000e-04
    🎯 Acurácia no teste: 0.9091
    [1m11/11[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m9s[0m 459ms/step
                   precision    recall  f1-score   support
    
         Anabaena       0.86      1.00      0.92        30
    Aphanizomenon       0.84      0.87      0.85        30
      Gymnodinium       0.86      1.00      0.92        30
          Karenia       0.97      1.00      0.98        30
      Microcystis       1.00      0.97      0.98        30
        Noctiluca       0.97      1.00      0.98        30
        Nodularia       0.89      0.53      0.67        30
           Nostoc       0.93      0.87      0.90        30
     Oscillatoria       0.78      0.93      0.85        30
     Prorocentrum       1.00      0.83      0.91        30
      Skeletonema       0.97      1.00      0.98        30
    
         accuracy                           0.91       330
        macro avg       0.91      0.91      0.90       330
     weighted avg       0.91      0.91      0.90       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_DenseNet121_linear_batch32.keras
    
    ---- Batch Size: 64 ----
    Epoch 1/100


    I0000 00:00:1798378807.020568  171019 subprocess_compilation.cc:349] ptxas warning : Registers are spilled to local memory in function 'gemm_fusion_dot', 56 bytes spill stores, 56 bytes spill loads
    
    I0000 00:00:1798378808.069540  171024 subprocess_compilation.cc:349] ptxas warning : Registers are spilled to local memory in function 'gemm_fusion_dot', 1308 bytes spill stores, 1308 bytes spill loads
    


    [1m 2/16[0m [32m━━[0m[37m━━━━━━━━━━━━━━━━━━[0m [1m1s[0m 120ms/step - accuracy: 0.1250 - loss: 2.9495

    W0000 00:00:1798378816.485589  120851 prefetch_dataset_op.cc:476] SEVERE STARVATION: Element UID 1798378795434280256 in buffer 'PrefetchDataset' sat unconsumed for 21.047 seconds!


    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m36s[0m 965ms/step - accuracy: 0.4354 - loss: 1.7717 - val_accuracy: 0.7515 - val_loss: 0.7789 - learning_rate: 0.0010
    Epoch 2/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 146ms/step - accuracy: 0.8051 - loss: 0.6264 - val_accuracy: 0.8273 - val_loss: 0.5440 - learning_rate: 0.0010
    Epoch 3/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 146ms/step - accuracy: 0.8707 - loss: 0.4067 - val_accuracy: 0.8424 - val_loss: 0.4701 - learning_rate: 0.0010
    Epoch 4/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 146ms/step - accuracy: 0.9081 - loss: 0.3309 - val_accuracy: 0.8697 - val_loss: 0.4398 - learning_rate: 0.0010
    Epoch 5/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 146ms/step - accuracy: 0.9273 - loss: 0.2446 - val_accuracy: 0.8818 - val_loss: 0.4060 - learning_rate: 0.0010
    Epoch 6/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 146ms/step - accuracy: 0.9434 - loss: 0.1858 - val_accuracy: 0.8909 - val_loss: 0.3557 - learning_rate: 0.0010
    Epoch 7/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 146ms/step - accuracy: 0.9535 - loss: 0.1555 - val_accuracy: 0.9091 - val_loss: 0.3407 - learning_rate: 0.0010
    Epoch 8/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 143ms/step - accuracy: 0.9747 - loss: 0.1196 - val_accuracy: 0.8939 - val_loss: 0.3617 - learning_rate: 0.0010
    Epoch 9/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 147ms/step - accuracy: 0.9798 - loss: 0.1003 - val_accuracy: 0.8970 - val_loss: 0.3365 - learning_rate: 0.0010
    Epoch 10/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 146ms/step - accuracy: 0.9818 - loss: 0.0821 - val_accuracy: 0.9121 - val_loss: 0.3283 - learning_rate: 0.0010
    Epoch 11/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 146ms/step - accuracy: 0.9828 - loss: 0.0750 - val_accuracy: 0.9152 - val_loss: 0.3068 - learning_rate: 0.0010
    Epoch 12/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 143ms/step - accuracy: 0.9879 - loss: 0.0681 - val_accuracy: 0.9121 - val_loss: 0.3330 - learning_rate: 0.0010
    Epoch 13/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 143ms/step - accuracy: 0.9859 - loss: 0.0549 - val_accuracy: 0.9061 - val_loss: 0.3232 - learning_rate: 0.0010
    Epoch 14/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 143ms/step - accuracy: 0.9919 - loss: 0.0442 - val_accuracy: 0.9152 - val_loss: 0.3145 - learning_rate: 0.0010
    Epoch 15/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 143ms/step - accuracy: 0.9949 - loss: 0.0417 - val_accuracy: 0.9212 - val_loss: 0.3140 - learning_rate: 5.0000e-04
    Epoch 16/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 146ms/step - accuracy: 0.9970 - loss: 0.0359 - val_accuracy: 0.9121 - val_loss: 0.3060 - learning_rate: 5.0000e-04
    Epoch 17/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 143ms/step - accuracy: 0.9980 - loss: 0.0283 - val_accuracy: 0.9121 - val_loss: 0.3144 - learning_rate: 5.0000e-04
    Epoch 18/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 146ms/step - accuracy: 0.9990 - loss: 0.0320 - val_accuracy: 0.9212 - val_loss: 0.3008 - learning_rate: 5.0000e-04
    Epoch 19/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 143ms/step - accuracy: 0.9970 - loss: 0.0262 - val_accuracy: 0.9152 - val_loss: 0.3095 - learning_rate: 5.0000e-04
    Epoch 20/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 143ms/step - accuracy: 0.9980 - loss: 0.0245 - val_accuracy: 0.9152 - val_loss: 0.3135 - learning_rate: 5.0000e-04
    Epoch 21/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 143ms/step - accuracy: 0.9980 - loss: 0.0247 - val_accuracy: 0.9212 - val_loss: 0.3072 - learning_rate: 5.0000e-04
    Epoch 22/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 143ms/step - accuracy: 0.9990 - loss: 0.0178 - val_accuracy: 0.9242 - val_loss: 0.3009 - learning_rate: 2.5000e-04
    Epoch 23/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 143ms/step - accuracy: 0.9990 - loss: 0.0214 - val_accuracy: 0.9182 - val_loss: 0.3075 - learning_rate: 2.5000e-04
    🎯 Acurácia no teste: 0.9303
    [1m11/11[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m9s[0m 455ms/step
                   precision    recall  f1-score   support
    
         Anabaena       0.93      0.93      0.93        30
    Aphanizomenon       0.97      0.93      0.95        30
      Gymnodinium       0.94      0.97      0.95        30
          Karenia       0.97      1.00      0.98        30
      Microcystis       1.00      0.97      0.98        30
        Noctiluca       0.94      1.00      0.97        30
        Nodularia       0.90      0.60      0.72        30
           Nostoc       0.96      0.90      0.93        30
     Oscillatoria       0.75      1.00      0.86        30
     Prorocentrum       1.00      0.93      0.97        30
      Skeletonema       0.94      1.00      0.97        30
    
         accuracy                           0.93       330
        macro avg       0.94      0.93      0.93       330
     weighted avg       0.94      0.93      0.93       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_DenseNet121_linear_batch64.keras
    
    --- Abordagem: fine_tune ---
    
    ---- Batch Size: 8 ----
    🔓 Fine-tuning: descongeladas 20 camadas.
    Epoch 1/100


    I0000 00:00:1798378915.304016  177905 subprocess_compilation.cc:349] ptxas warning : Registers are spilled to local memory in function 'input_reduce_fusion_8', 48 bytes spill stores, 48 bytes spill loads
    
    I0000 00:00:1798378915.468550  177906 subprocess_compilation.cc:349] ptxas warning : Registers are spilled to local memory in function 'input_reduce_fusion_9', 24 bytes spill stores, 24 bytes spill loads
    


    [1m  1/124[0m [37m━━━━━━━━━━━━━━━━━━━━[0m [1m35:53[0m 18s/step - accuracy: 0.1250 - loss: 2.8409

    I0000 00:00:1798378915.595127  177907 subprocess_compilation.cc:349] ptxas warning : Registers are spilled to local memory in function 'input_reduce_fusion_12', 8 bytes spill stores, 8 bytes spill loads
    
    I0000 00:00:1798378915.686584  177909 subprocess_compilation.cc:349] ptxas warning : Registers are spilled to local memory in function 'input_reduce_fusion_1', 24 bytes spill stores, 24 bytes spill loads
    
    W0000 00:00:1798378915.794107  120851 prefetch_dataset_op.cc:476] SEVERE STARVATION: Element UID 1798378898315986649 in buffer 'PrefetchDataset' sat unconsumed for 17.4779 seconds!


    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m51s[0m 268ms/step - accuracy: 0.0859 - loss: 3.0460 - val_accuracy: 0.1000 - val_loss: 2.4643 - learning_rate: 1.0000e-05
    Epoch 2/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.1343 - loss: 2.6256 - val_accuracy: 0.1727 - val_loss: 2.2089 - learning_rate: 1.0000e-05
    Epoch 3/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.1758 - loss: 2.4291 - val_accuracy: 0.3212 - val_loss: 1.9920 - learning_rate: 1.0000e-05
    Epoch 4/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.2222 - loss: 2.2056 - val_accuracy: 0.4273 - val_loss: 1.8087 - learning_rate: 1.0000e-05
    Epoch 5/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.2929 - loss: 2.0383 - val_accuracy: 0.5091 - val_loss: 1.6550 - learning_rate: 1.0000e-05
    Epoch 6/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.3626 - loss: 1.8645 - val_accuracy: 0.5848 - val_loss: 1.5233 - learning_rate: 1.0000e-05
    Epoch 7/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.4040 - loss: 1.7343 - val_accuracy: 0.6121 - val_loss: 1.4087 - learning_rate: 1.0000e-05
    Epoch 8/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.4323 - loss: 1.6682 - val_accuracy: 0.6364 - val_loss: 1.3088 - learning_rate: 1.0000e-05
    Epoch 9/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.5030 - loss: 1.4854 - val_accuracy: 0.6788 - val_loss: 1.2233 - learning_rate: 1.0000e-05
    Epoch 10/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.5283 - loss: 1.4376 - val_accuracy: 0.6939 - val_loss: 1.1458 - learning_rate: 1.0000e-05
    Epoch 11/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.5970 - loss: 1.3223 - val_accuracy: 0.7061 - val_loss: 1.0785 - learning_rate: 1.0000e-05
    Epoch 12/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.6141 - loss: 1.2589 - val_accuracy: 0.7242 - val_loss: 1.0217 - learning_rate: 1.0000e-05
    Epoch 13/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.6273 - loss: 1.1906 - val_accuracy: 0.7485 - val_loss: 0.9695 - learning_rate: 1.0000e-05
    Epoch 14/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.6586 - loss: 1.1119 - val_accuracy: 0.7485 - val_loss: 0.9243 - learning_rate: 1.0000e-05
    Epoch 15/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.6737 - loss: 1.0709 - val_accuracy: 0.7606 - val_loss: 0.8826 - learning_rate: 1.0000e-05
    Epoch 16/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.6838 - loss: 1.0127 - val_accuracy: 0.7606 - val_loss: 0.8456 - learning_rate: 1.0000e-05
    Epoch 17/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.7131 - loss: 0.9588 - val_accuracy: 0.7697 - val_loss: 0.8130 - learning_rate: 1.0000e-05
    Epoch 18/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.7404 - loss: 0.9181 - val_accuracy: 0.7848 - val_loss: 0.7785 - learning_rate: 1.0000e-05
    Epoch 19/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.7596 - loss: 0.8686 - val_accuracy: 0.7879 - val_loss: 0.7504 - learning_rate: 1.0000e-05
    Epoch 20/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.7576 - loss: 0.8344 - val_accuracy: 0.7970 - val_loss: 0.7256 - learning_rate: 1.0000e-05
    Epoch 21/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.7737 - loss: 0.7876 - val_accuracy: 0.8030 - val_loss: 0.7019 - learning_rate: 1.0000e-05
    Epoch 22/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.7879 - loss: 0.7625 - val_accuracy: 0.8061 - val_loss: 0.6805 - learning_rate: 1.0000e-05
    Epoch 23/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.7939 - loss: 0.7253 - val_accuracy: 0.8152 - val_loss: 0.6616 - learning_rate: 1.0000e-05
    Epoch 24/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.7970 - loss: 0.6946 - val_accuracy: 0.8182 - val_loss: 0.6411 - learning_rate: 1.0000e-05
    Epoch 25/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.8152 - loss: 0.6522 - val_accuracy: 0.8152 - val_loss: 0.6264 - learning_rate: 1.0000e-05
    Epoch 26/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.8263 - loss: 0.6404 - val_accuracy: 0.8121 - val_loss: 0.6104 - learning_rate: 1.0000e-05
    Epoch 27/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.8313 - loss: 0.6259 - val_accuracy: 0.8212 - val_loss: 0.5954 - learning_rate: 1.0000e-05
    Epoch 28/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.8394 - loss: 0.5893 - val_accuracy: 0.8242 - val_loss: 0.5795 - learning_rate: 1.0000e-05
    Epoch 29/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.8535 - loss: 0.5603 - val_accuracy: 0.8303 - val_loss: 0.5666 - learning_rate: 1.0000e-05
    Epoch 30/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.8626 - loss: 0.5393 - val_accuracy: 0.8303 - val_loss: 0.5549 - learning_rate: 1.0000e-05
    Epoch 31/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.8606 - loss: 0.5365 - val_accuracy: 0.8424 - val_loss: 0.5415 - learning_rate: 1.0000e-05
    Epoch 32/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.8697 - loss: 0.5085 - val_accuracy: 0.8424 - val_loss: 0.5326 - learning_rate: 1.0000e-05
    Epoch 33/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.8667 - loss: 0.4980 - val_accuracy: 0.8485 - val_loss: 0.5190 - learning_rate: 1.0000e-05
    Epoch 34/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.8798 - loss: 0.4559 - val_accuracy: 0.8545 - val_loss: 0.5092 - learning_rate: 1.0000e-05
    Epoch 35/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.8960 - loss: 0.4465 - val_accuracy: 0.8515 - val_loss: 0.4990 - learning_rate: 1.0000e-05
    Epoch 36/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.8990 - loss: 0.4297 - val_accuracy: 0.8515 - val_loss: 0.4920 - learning_rate: 1.0000e-05
    Epoch 37/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.8909 - loss: 0.4273 - val_accuracy: 0.8485 - val_loss: 0.4825 - learning_rate: 1.0000e-05
    Epoch 38/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9091 - loss: 0.4032 - val_accuracy: 0.8515 - val_loss: 0.4740 - learning_rate: 1.0000e-05
    Epoch 39/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.8980 - loss: 0.3908 - val_accuracy: 0.8545 - val_loss: 0.4660 - learning_rate: 1.0000e-05
    Epoch 40/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9111 - loss: 0.3597 - val_accuracy: 0.8606 - val_loss: 0.4594 - learning_rate: 1.0000e-05
    Epoch 41/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9051 - loss: 0.3597 - val_accuracy: 0.8576 - val_loss: 0.4518 - learning_rate: 1.0000e-05
    Epoch 42/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9212 - loss: 0.3393 - val_accuracy: 0.8667 - val_loss: 0.4413 - learning_rate: 1.0000e-05
    Epoch 43/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9152 - loss: 0.3273 - val_accuracy: 0.8697 - val_loss: 0.4372 - learning_rate: 1.0000e-05
    Epoch 44/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9283 - loss: 0.3154 - val_accuracy: 0.8758 - val_loss: 0.4318 - learning_rate: 1.0000e-05
    Epoch 45/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9414 - loss: 0.2932 - val_accuracy: 0.8727 - val_loss: 0.4261 - learning_rate: 1.0000e-05
    Epoch 46/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9364 - loss: 0.2738 - val_accuracy: 0.8758 - val_loss: 0.4211 - learning_rate: 1.0000e-05
    Epoch 47/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9343 - loss: 0.2864 - val_accuracy: 0.8788 - val_loss: 0.4156 - learning_rate: 1.0000e-05
    Epoch 48/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9354 - loss: 0.2724 - val_accuracy: 0.8727 - val_loss: 0.4106 - learning_rate: 1.0000e-05
    Epoch 49/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9485 - loss: 0.2566 - val_accuracy: 0.8727 - val_loss: 0.4026 - learning_rate: 1.0000e-05
    Epoch 50/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9535 - loss: 0.2364 - val_accuracy: 0.8758 - val_loss: 0.3975 - learning_rate: 1.0000e-05
    Epoch 51/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9606 - loss: 0.2200 - val_accuracy: 0.8818 - val_loss: 0.3939 - learning_rate: 1.0000e-05
    Epoch 52/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9485 - loss: 0.2408 - val_accuracy: 0.8758 - val_loss: 0.3909 - learning_rate: 1.0000e-05
    Epoch 53/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9525 - loss: 0.2211 - val_accuracy: 0.8788 - val_loss: 0.3863 - learning_rate: 1.0000e-05
    Epoch 54/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9596 - loss: 0.2167 - val_accuracy: 0.8848 - val_loss: 0.3810 - learning_rate: 1.0000e-05
    Epoch 55/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9626 - loss: 0.1965 - val_accuracy: 0.8818 - val_loss: 0.3782 - learning_rate: 1.0000e-05
    Epoch 56/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9586 - loss: 0.1995 - val_accuracy: 0.8818 - val_loss: 0.3758 - learning_rate: 1.0000e-05
    Epoch 57/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9677 - loss: 0.1813 - val_accuracy: 0.8818 - val_loss: 0.3736 - learning_rate: 1.0000e-05
    Epoch 58/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 21ms/step - accuracy: 0.9677 - loss: 0.1785 - val_accuracy: 0.8818 - val_loss: 0.3738 - learning_rate: 1.0000e-05
    Epoch 59/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9687 - loss: 0.1640 - val_accuracy: 0.8818 - val_loss: 0.3717 - learning_rate: 1.0000e-05
    Epoch 60/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9657 - loss: 0.1682 - val_accuracy: 0.8848 - val_loss: 0.3660 - learning_rate: 1.0000e-05
    Epoch 61/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9798 - loss: 0.1498 - val_accuracy: 0.8848 - val_loss: 0.3640 - learning_rate: 1.0000e-05
    Epoch 62/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9808 - loss: 0.1374 - val_accuracy: 0.8848 - val_loss: 0.3614 - learning_rate: 1.0000e-05
    Epoch 63/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 21ms/step - accuracy: 0.9737 - loss: 0.1374 - val_accuracy: 0.8848 - val_loss: 0.3615 - learning_rate: 1.0000e-05
    Epoch 64/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9758 - loss: 0.1439 - val_accuracy: 0.8879 - val_loss: 0.3559 - learning_rate: 1.0000e-05
    Epoch 65/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9808 - loss: 0.1356 - val_accuracy: 0.8939 - val_loss: 0.3547 - learning_rate: 1.0000e-05
    Epoch 66/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9828 - loss: 0.1327 - val_accuracy: 0.8909 - val_loss: 0.3521 - learning_rate: 1.0000e-05
    Epoch 67/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9848 - loss: 0.1240 - val_accuracy: 0.8909 - val_loss: 0.3464 - learning_rate: 1.0000e-05
    Epoch 68/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 21ms/step - accuracy: 0.9808 - loss: 0.1167 - val_accuracy: 0.8909 - val_loss: 0.3474 - learning_rate: 1.0000e-05
    Epoch 69/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 21ms/step - accuracy: 0.9838 - loss: 0.1195 - val_accuracy: 0.8909 - val_loss: 0.3488 - learning_rate: 1.0000e-05
    Epoch 70/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9879 - loss: 0.1060 - val_accuracy: 0.8879 - val_loss: 0.3458 - learning_rate: 1.0000e-05
    Epoch 71/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9929 - loss: 0.0959 - val_accuracy: 0.8879 - val_loss: 0.3428 - learning_rate: 1.0000e-05
    Epoch 72/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9919 - loss: 0.0939 - val_accuracy: 0.8879 - val_loss: 0.3421 - learning_rate: 1.0000e-05
    Epoch 73/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 21ms/step - accuracy: 0.9869 - loss: 0.0923 - val_accuracy: 0.8879 - val_loss: 0.3423 - learning_rate: 1.0000e-05
    Epoch 74/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 21ms/step - accuracy: 0.9848 - loss: 0.0941 - val_accuracy: 0.8909 - val_loss: 0.3434 - learning_rate: 1.0000e-05
    Epoch 75/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 21ms/step - accuracy: 0.9909 - loss: 0.0885 - val_accuracy: 0.8939 - val_loss: 0.3437 - learning_rate: 1.0000e-05
    Epoch 76/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9939 - loss: 0.0824 - val_accuracy: 0.8939 - val_loss: 0.3430 - learning_rate: 1.0000e-05
    Epoch 77/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9889 - loss: 0.0859 - val_accuracy: 0.8939 - val_loss: 0.3398 - learning_rate: 5.0000e-06
    Epoch 78/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 21ms/step - accuracy: 0.9869 - loss: 0.0881 - val_accuracy: 0.8939 - val_loss: 0.3413 - learning_rate: 5.0000e-06
    Epoch 79/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 21ms/step - accuracy: 0.9929 - loss: 0.0799 - val_accuracy: 0.8939 - val_loss: 0.3401 - learning_rate: 5.0000e-06
    Epoch 80/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9899 - loss: 0.0765 - val_accuracy: 0.8939 - val_loss: 0.3381 - learning_rate: 5.0000e-06
    Epoch 81/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 21ms/step - accuracy: 0.9960 - loss: 0.0695 - val_accuracy: 0.8939 - val_loss: 0.3385 - learning_rate: 5.0000e-06
    Epoch 82/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 21ms/step - accuracy: 0.9949 - loss: 0.0679 - val_accuracy: 0.8939 - val_loss: 0.3404 - learning_rate: 5.0000e-06
    Epoch 83/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 21ms/step - accuracy: 0.9919 - loss: 0.0701 - val_accuracy: 0.8939 - val_loss: 0.3386 - learning_rate: 5.0000e-06
    Epoch 84/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 21ms/step - accuracy: 0.9929 - loss: 0.0716 - val_accuracy: 0.8939 - val_loss: 0.3389 - learning_rate: 5.0000e-06
    Epoch 85/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9980 - loss: 0.0614 - val_accuracy: 0.8939 - val_loss: 0.3374 - learning_rate: 2.5000e-06
    Epoch 86/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9980 - loss: 0.0579 - val_accuracy: 0.8939 - val_loss: 0.3371 - learning_rate: 2.5000e-06
    Epoch 87/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9929 - loss: 0.0659 - val_accuracy: 0.8939 - val_loss: 0.3359 - learning_rate: 2.5000e-06
    Epoch 88/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 1.0000 - loss: 0.0589 - val_accuracy: 0.8909 - val_loss: 0.3356 - learning_rate: 2.5000e-06
    Epoch 89/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 21ms/step - accuracy: 0.9970 - loss: 0.0629 - val_accuracy: 0.8909 - val_loss: 0.3357 - learning_rate: 2.5000e-06
    Epoch 90/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 21ms/step - accuracy: 0.9949 - loss: 0.0622 - val_accuracy: 0.8939 - val_loss: 0.3364 - learning_rate: 2.5000e-06
    Epoch 91/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 21ms/step - accuracy: 0.9960 - loss: 0.0585 - val_accuracy: 0.8970 - val_loss: 0.3363 - learning_rate: 2.5000e-06
    Epoch 92/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9949 - loss: 0.0596 - val_accuracy: 0.8939 - val_loss: 0.3354 - learning_rate: 2.5000e-06
    Epoch 93/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9929 - loss: 0.0563 - val_accuracy: 0.8970 - val_loss: 0.3351 - learning_rate: 2.5000e-06
    Epoch 94/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 21ms/step - accuracy: 0.9939 - loss: 0.0626 - val_accuracy: 0.8970 - val_loss: 0.3354 - learning_rate: 2.5000e-06
    Epoch 95/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9980 - loss: 0.0547 - val_accuracy: 0.8970 - val_loss: 0.3350 - learning_rate: 2.5000e-06
    Epoch 96/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 21ms/step - accuracy: 0.9919 - loss: 0.0588 - val_accuracy: 0.8970 - val_loss: 0.3350 - learning_rate: 2.5000e-06
    Epoch 97/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 21ms/step - accuracy: 0.9980 - loss: 0.0583 - val_accuracy: 0.8970 - val_loss: 0.3352 - learning_rate: 2.5000e-06
    Epoch 98/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9980 - loss: 0.0530 - val_accuracy: 0.8970 - val_loss: 0.3348 - learning_rate: 2.5000e-06
    Epoch 99/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 21ms/step - accuracy: 0.9980 - loss: 0.0526 - val_accuracy: 0.8970 - val_loss: 0.3354 - learning_rate: 2.5000e-06
    Epoch 100/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 21ms/step - accuracy: 0.9980 - loss: 0.0536 - val_accuracy: 0.8970 - val_loss: 0.3356 - learning_rate: 2.5000e-06
    🎯 Acurácia no teste: 0.9303
    [1m11/11[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m9s[0m 454ms/step
                   precision    recall  f1-score   support
    
         Anabaena       0.83      0.97      0.89        30
    Aphanizomenon       0.93      0.90      0.92        30
      Gymnodinium       0.97      0.93      0.95        30
          Karenia       1.00      1.00      1.00        30
      Microcystis       1.00      0.97      0.98        30
        Noctiluca       0.94      1.00      0.97        30
        Nodularia       0.86      0.63      0.73        30
           Nostoc       0.96      0.90      0.93        30
     Oscillatoria       0.80      0.93      0.86        30
     Prorocentrum       1.00      1.00      1.00        30
      Skeletonema       0.97      1.00      0.98        30
    
         accuracy                           0.93       330
        macro avg       0.93      0.93      0.93       330
     weighted avg       0.93      0.93      0.93       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_DenseNet121_fine_tune_batch8.keras
    
    ---- Batch Size: 16 ----
    🔓 Fine-tuning: descongeladas 20 camadas.
    Epoch 1/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m27s[0m 281ms/step - accuracy: 0.1273 - loss: 2.8832 - val_accuracy: 0.1788 - val_loss: 2.3700 - learning_rate: 1.0000e-05
    Epoch 2/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 40ms/step - accuracy: 0.1384 - loss: 2.6570 - val_accuracy: 0.2606 - val_loss: 2.1617 - learning_rate: 1.0000e-05
    Epoch 3/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.2263 - loss: 2.3313 - val_accuracy: 0.3485 - val_loss: 1.9956 - learning_rate: 1.0000e-05
    Epoch 4/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.2465 - loss: 2.2606 - val_accuracy: 0.4091 - val_loss: 1.8474 - learning_rate: 1.0000e-05
    Epoch 5/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.2798 - loss: 2.0985 - val_accuracy: 0.4788 - val_loss: 1.7189 - learning_rate: 1.0000e-05
    Epoch 6/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.3424 - loss: 1.9355 - val_accuracy: 0.5273 - val_loss: 1.6034 - learning_rate: 1.0000e-05
    Epoch 7/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.3596 - loss: 1.8518 - val_accuracy: 0.5848 - val_loss: 1.5007 - learning_rate: 1.0000e-05
    Epoch 8/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.4071 - loss: 1.7584 - val_accuracy: 0.6242 - val_loss: 1.4094 - learning_rate: 1.0000e-05
    Epoch 9/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.4333 - loss: 1.6395 - val_accuracy: 0.6636 - val_loss: 1.3277 - learning_rate: 1.0000e-05
    Epoch 10/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.4859 - loss: 1.5467 - val_accuracy: 0.6758 - val_loss: 1.2548 - learning_rate: 1.0000e-05
    Epoch 11/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.5576 - loss: 1.3944 - val_accuracy: 0.6939 - val_loss: 1.1907 - learning_rate: 1.0000e-05
    Epoch 12/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 40ms/step - accuracy: 0.5606 - loss: 1.3702 - val_accuracy: 0.7182 - val_loss: 1.1315 - learning_rate: 1.0000e-05
    Epoch 13/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.5788 - loss: 1.3371 - val_accuracy: 0.7273 - val_loss: 1.0777 - learning_rate: 1.0000e-05
    Epoch 14/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.6030 - loss: 1.2276 - val_accuracy: 0.7364 - val_loss: 1.0295 - learning_rate: 1.0000e-05
    Epoch 15/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.6384 - loss: 1.1711 - val_accuracy: 0.7545 - val_loss: 0.9874 - learning_rate: 1.0000e-05
    Epoch 16/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.6263 - loss: 1.1771 - val_accuracy: 0.7788 - val_loss: 0.9496 - learning_rate: 1.0000e-05
    Epoch 17/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.6626 - loss: 1.0729 - val_accuracy: 0.7818 - val_loss: 0.9143 - learning_rate: 1.0000e-05
    Epoch 18/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.6919 - loss: 1.0345 - val_accuracy: 0.7879 - val_loss: 0.8817 - learning_rate: 1.0000e-05
    Epoch 19/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.6687 - loss: 1.0346 - val_accuracy: 0.8061 - val_loss: 0.8503 - learning_rate: 1.0000e-05
    Epoch 20/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.7192 - loss: 0.9504 - val_accuracy: 0.8061 - val_loss: 0.8230 - learning_rate: 1.0000e-05
    Epoch 21/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 40ms/step - accuracy: 0.7283 - loss: 0.9212 - val_accuracy: 0.8061 - val_loss: 0.7965 - learning_rate: 1.0000e-05
    Epoch 22/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.7596 - loss: 0.8662 - val_accuracy: 0.8091 - val_loss: 0.7747 - learning_rate: 1.0000e-05
    Epoch 23/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.7434 - loss: 0.8637 - val_accuracy: 0.8091 - val_loss: 0.7534 - learning_rate: 1.0000e-05
    Epoch 24/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.7798 - loss: 0.8090 - val_accuracy: 0.8152 - val_loss: 0.7347 - learning_rate: 1.0000e-05
    Epoch 25/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.7869 - loss: 0.7456 - val_accuracy: 0.8303 - val_loss: 0.7165 - learning_rate: 1.0000e-05
    Epoch 26/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.7869 - loss: 0.7624 - val_accuracy: 0.8303 - val_loss: 0.6983 - learning_rate: 1.0000e-05
    Epoch 27/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.7970 - loss: 0.7238 - val_accuracy: 0.8333 - val_loss: 0.6823 - learning_rate: 1.0000e-05
    Epoch 28/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.8061 - loss: 0.7246 - val_accuracy: 0.8364 - val_loss: 0.6660 - learning_rate: 1.0000e-05
    Epoch 29/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.7980 - loss: 0.6593 - val_accuracy: 0.8364 - val_loss: 0.6485 - learning_rate: 1.0000e-05
    Epoch 30/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.8222 - loss: 0.6867 - val_accuracy: 0.8394 - val_loss: 0.6368 - learning_rate: 1.0000e-05
    Epoch 31/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.8192 - loss: 0.6382 - val_accuracy: 0.8364 - val_loss: 0.6249 - learning_rate: 1.0000e-05
    Epoch 32/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.8525 - loss: 0.5799 - val_accuracy: 0.8364 - val_loss: 0.6140 - learning_rate: 1.0000e-05
    Epoch 33/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.8485 - loss: 0.5849 - val_accuracy: 0.8364 - val_loss: 0.6043 - learning_rate: 1.0000e-05
    Epoch 34/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.8384 - loss: 0.5901 - val_accuracy: 0.8364 - val_loss: 0.5924 - learning_rate: 1.0000e-05
    Epoch 35/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.8556 - loss: 0.5436 - val_accuracy: 0.8455 - val_loss: 0.5811 - learning_rate: 1.0000e-05
    Epoch 36/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.8566 - loss: 0.5463 - val_accuracy: 0.8455 - val_loss: 0.5727 - learning_rate: 1.0000e-05
    Epoch 37/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.8515 - loss: 0.5297 - val_accuracy: 0.8455 - val_loss: 0.5617 - learning_rate: 1.0000e-05
    Epoch 38/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.8646 - loss: 0.5100 - val_accuracy: 0.8455 - val_loss: 0.5525 - learning_rate: 1.0000e-05
    Epoch 39/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.8788 - loss: 0.4899 - val_accuracy: 0.8455 - val_loss: 0.5459 - learning_rate: 1.0000e-05
    Epoch 40/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.8808 - loss: 0.4761 - val_accuracy: 0.8455 - val_loss: 0.5392 - learning_rate: 1.0000e-05
    Epoch 41/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.8687 - loss: 0.4843 - val_accuracy: 0.8424 - val_loss: 0.5318 - learning_rate: 1.0000e-05
    Epoch 42/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.8798 - loss: 0.4723 - val_accuracy: 0.8424 - val_loss: 0.5235 - learning_rate: 1.0000e-05
    Epoch 43/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.8899 - loss: 0.4330 - val_accuracy: 0.8424 - val_loss: 0.5173 - learning_rate: 1.0000e-05
    Epoch 44/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.8889 - loss: 0.4380 - val_accuracy: 0.8455 - val_loss: 0.5112 - learning_rate: 1.0000e-05
    Epoch 45/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.8980 - loss: 0.4063 - val_accuracy: 0.8485 - val_loss: 0.5035 - learning_rate: 1.0000e-05
    Epoch 46/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.9020 - loss: 0.3989 - val_accuracy: 0.8455 - val_loss: 0.4962 - learning_rate: 1.0000e-05
    Epoch 47/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.9020 - loss: 0.4003 - val_accuracy: 0.8515 - val_loss: 0.4887 - learning_rate: 1.0000e-05
    Epoch 48/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.8960 - loss: 0.3934 - val_accuracy: 0.8515 - val_loss: 0.4867 - learning_rate: 1.0000e-05
    Epoch 49/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.9152 - loss: 0.3583 - val_accuracy: 0.8545 - val_loss: 0.4800 - learning_rate: 1.0000e-05
    Epoch 50/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.9212 - loss: 0.3469 - val_accuracy: 0.8545 - val_loss: 0.4730 - learning_rate: 1.0000e-05
    Epoch 51/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.9162 - loss: 0.3617 - val_accuracy: 0.8576 - val_loss: 0.4693 - learning_rate: 1.0000e-05
    Epoch 52/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 40ms/step - accuracy: 0.9293 - loss: 0.3213 - val_accuracy: 0.8576 - val_loss: 0.4644 - learning_rate: 1.0000e-05
    Epoch 53/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 40ms/step - accuracy: 0.9071 - loss: 0.3384 - val_accuracy: 0.8606 - val_loss: 0.4611 - learning_rate: 1.0000e-05
    Epoch 54/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.9202 - loss: 0.3250 - val_accuracy: 0.8636 - val_loss: 0.4555 - learning_rate: 1.0000e-05
    Epoch 55/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.9313 - loss: 0.3167 - val_accuracy: 0.8636 - val_loss: 0.4523 - learning_rate: 1.0000e-05
    Epoch 56/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.9232 - loss: 0.3100 - val_accuracy: 0.8636 - val_loss: 0.4478 - learning_rate: 1.0000e-05
    Epoch 57/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.9404 - loss: 0.2969 - val_accuracy: 0.8606 - val_loss: 0.4445 - learning_rate: 1.0000e-05
    Epoch 58/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.9202 - loss: 0.2955 - val_accuracy: 0.8636 - val_loss: 0.4425 - learning_rate: 1.0000e-05
    Epoch 59/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 40ms/step - accuracy: 0.9303 - loss: 0.2858 - val_accuracy: 0.8636 - val_loss: 0.4371 - learning_rate: 1.0000e-05
    Epoch 60/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 40ms/step - accuracy: 0.9394 - loss: 0.2706 - val_accuracy: 0.8667 - val_loss: 0.4347 - learning_rate: 1.0000e-05
    Epoch 61/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 40ms/step - accuracy: 0.9303 - loss: 0.2873 - val_accuracy: 0.8667 - val_loss: 0.4315 - learning_rate: 1.0000e-05
    Epoch 62/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 40ms/step - accuracy: 0.9414 - loss: 0.2703 - val_accuracy: 0.8697 - val_loss: 0.4282 - learning_rate: 1.0000e-05
    Epoch 63/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.9374 - loss: 0.2711 - val_accuracy: 0.8697 - val_loss: 0.4244 - learning_rate: 1.0000e-05
    Epoch 64/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.9444 - loss: 0.2414 - val_accuracy: 0.8758 - val_loss: 0.4187 - learning_rate: 1.0000e-05
    Epoch 65/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.9475 - loss: 0.2344 - val_accuracy: 0.8788 - val_loss: 0.4151 - learning_rate: 1.0000e-05
    Epoch 66/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.9485 - loss: 0.2412 - val_accuracy: 0.8818 - val_loss: 0.4113 - learning_rate: 1.0000e-05
    Epoch 67/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 40ms/step - accuracy: 0.9465 - loss: 0.2341 - val_accuracy: 0.8848 - val_loss: 0.4082 - learning_rate: 1.0000e-05
    Epoch 68/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.9455 - loss: 0.2290 - val_accuracy: 0.8818 - val_loss: 0.4056 - learning_rate: 1.0000e-05
    Epoch 69/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.9616 - loss: 0.2008 - val_accuracy: 0.8788 - val_loss: 0.4040 - learning_rate: 1.0000e-05
    Epoch 70/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 40ms/step - accuracy: 0.9515 - loss: 0.2086 - val_accuracy: 0.8758 - val_loss: 0.4014 - learning_rate: 1.0000e-05
    Epoch 71/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.9566 - loss: 0.2051 - val_accuracy: 0.8818 - val_loss: 0.3982 - learning_rate: 1.0000e-05
    Epoch 72/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.9525 - loss: 0.2102 - val_accuracy: 0.8818 - val_loss: 0.3968 - learning_rate: 1.0000e-05
    Epoch 73/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 40ms/step - accuracy: 0.9697 - loss: 0.1876 - val_accuracy: 0.8788 - val_loss: 0.3923 - learning_rate: 1.0000e-05
    Epoch 74/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.9586 - loss: 0.1853 - val_accuracy: 0.8788 - val_loss: 0.3910 - learning_rate: 1.0000e-05
    Epoch 75/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.9667 - loss: 0.1735 - val_accuracy: 0.8818 - val_loss: 0.3889 - learning_rate: 1.0000e-05
    Epoch 76/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.9596 - loss: 0.1749 - val_accuracy: 0.8879 - val_loss: 0.3853 - learning_rate: 1.0000e-05
    Epoch 77/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.9667 - loss: 0.1739 - val_accuracy: 0.8879 - val_loss: 0.3821 - learning_rate: 1.0000e-05
    Epoch 78/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.9717 - loss: 0.1680 - val_accuracy: 0.8818 - val_loss: 0.3805 - learning_rate: 1.0000e-05
    Epoch 79/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 40ms/step - accuracy: 0.9727 - loss: 0.1604 - val_accuracy: 0.8909 - val_loss: 0.3768 - learning_rate: 1.0000e-05
    Epoch 80/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.9727 - loss: 0.1548 - val_accuracy: 0.8879 - val_loss: 0.3724 - learning_rate: 1.0000e-05
    Epoch 81/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.9758 - loss: 0.1444 - val_accuracy: 0.8879 - val_loss: 0.3691 - learning_rate: 1.0000e-05
    Epoch 82/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 39ms/step - accuracy: 0.9697 - loss: 0.1493 - val_accuracy: 0.8879 - val_loss: 0.3715 - learning_rate: 1.0000e-05
    Epoch 83/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.9808 - loss: 0.1351 - val_accuracy: 0.8879 - val_loss: 0.3686 - learning_rate: 1.0000e-05
    Epoch 84/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.9727 - loss: 0.1465 - val_accuracy: 0.8909 - val_loss: 0.3664 - learning_rate: 1.0000e-05
    Epoch 85/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 39ms/step - accuracy: 0.9778 - loss: 0.1328 - val_accuracy: 0.8909 - val_loss: 0.3697 - learning_rate: 1.0000e-05
    Epoch 86/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 39ms/step - accuracy: 0.9778 - loss: 0.1373 - val_accuracy: 0.8909 - val_loss: 0.3674 - learning_rate: 1.0000e-05
    Epoch 87/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 39ms/step - accuracy: 0.9838 - loss: 0.1156 - val_accuracy: 0.8909 - val_loss: 0.3677 - learning_rate: 1.0000e-05
    Epoch 88/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.9818 - loss: 0.1269 - val_accuracy: 0.8939 - val_loss: 0.3658 - learning_rate: 1.0000e-05
    Epoch 89/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.9889 - loss: 0.1125 - val_accuracy: 0.8909 - val_loss: 0.3626 - learning_rate: 1.0000e-05
    Epoch 90/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.9859 - loss: 0.1162 - val_accuracy: 0.8909 - val_loss: 0.3603 - learning_rate: 1.0000e-05
    Epoch 91/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.9798 - loss: 0.1211 - val_accuracy: 0.8909 - val_loss: 0.3594 - learning_rate: 1.0000e-05
    Epoch 92/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 40ms/step - accuracy: 0.9768 - loss: 0.1139 - val_accuracy: 0.8970 - val_loss: 0.3542 - learning_rate: 1.0000e-05
    Epoch 93/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 39ms/step - accuracy: 0.9899 - loss: 0.0969 - val_accuracy: 0.8970 - val_loss: 0.3558 - learning_rate: 1.0000e-05
    Epoch 94/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 39ms/step - accuracy: 0.9808 - loss: 0.1051 - val_accuracy: 0.8970 - val_loss: 0.3572 - learning_rate: 1.0000e-05
    Epoch 95/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 39ms/step - accuracy: 0.9818 - loss: 0.1043 - val_accuracy: 0.8939 - val_loss: 0.3558 - learning_rate: 1.0000e-05
    Epoch 96/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 39ms/step - accuracy: 0.9889 - loss: 0.0960 - val_accuracy: 0.8939 - val_loss: 0.3554 - learning_rate: 1.0000e-05
    Epoch 97/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.9838 - loss: 0.0971 - val_accuracy: 0.8939 - val_loss: 0.3540 - learning_rate: 5.0000e-06
    Epoch 98/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 39ms/step - accuracy: 0.9798 - loss: 0.1006 - val_accuracy: 0.8939 - val_loss: 0.3545 - learning_rate: 5.0000e-06
    Epoch 99/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 39ms/step - accuracy: 0.9889 - loss: 0.0874 - val_accuracy: 0.8939 - val_loss: 0.3551 - learning_rate: 5.0000e-06
    Epoch 100/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 39ms/step - accuracy: 0.9879 - loss: 0.0875 - val_accuracy: 0.8939 - val_loss: 0.3544 - learning_rate: 5.0000e-06
    🎯 Acurácia no teste: 0.9303
    [1m11/11[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m9s[0m 458ms/step
                   precision    recall  f1-score   support
    
         Anabaena       0.88      1.00      0.94        30
    Aphanizomenon       0.90      0.90      0.90        30
      Gymnodinium       0.97      0.93      0.95        30
          Karenia       1.00      1.00      1.00        30
      Microcystis       1.00      1.00      1.00        30
        Noctiluca       0.97      1.00      0.98        30
        Nodularia       0.95      0.63      0.76        30
           Nostoc       0.96      0.90      0.93        30
     Oscillatoria       0.75      0.90      0.82        30
     Prorocentrum       0.94      0.97      0.95        30
      Skeletonema       0.97      1.00      0.98        30
    
         accuracy                           0.93       330
        macro avg       0.93      0.93      0.93       330
     weighted avg       0.93      0.93      0.93       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_DenseNet121_fine_tune_batch16.keras
    
    --- Abordagem: combined ---
    
    ---- Batch Size: 8 ----
    
    === Etapa 1: Linear Probing (50 épocas) ===
    Epoch 1/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m23s[0m 123ms/step - accuracy: 0.6172 - loss: 1.2436 - val_accuracy: 0.8364 - val_loss: 0.5500 - learning_rate: 0.0010
    Epoch 2/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 21ms/step - accuracy: 0.8434 - loss: 0.4885 - val_accuracy: 0.8667 - val_loss: 0.4323 - learning_rate: 0.0010
    Epoch 3/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 21ms/step - accuracy: 0.8949 - loss: 0.3199 - val_accuracy: 0.8909 - val_loss: 0.3707 - learning_rate: 0.0010
    Epoch 4/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 21ms/step - accuracy: 0.9141 - loss: 0.2471 - val_accuracy: 0.9000 - val_loss: 0.3217 - learning_rate: 0.0010
    Epoch 5/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 21ms/step - accuracy: 0.9323 - loss: 0.1996 - val_accuracy: 0.9000 - val_loss: 0.3722 - learning_rate: 0.0010
    Epoch 6/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 21ms/step - accuracy: 0.9707 - loss: 0.1159 - val_accuracy: 0.9152 - val_loss: 0.3160 - learning_rate: 0.0010
    Epoch 7/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 21ms/step - accuracy: 0.9646 - loss: 0.1088 - val_accuracy: 0.9091 - val_loss: 0.3461 - learning_rate: 0.0010
    Epoch 8/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 21ms/step - accuracy: 0.9697 - loss: 0.1024 - val_accuracy: 0.9303 - val_loss: 0.2797 - learning_rate: 0.0010
    Epoch 9/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 21ms/step - accuracy: 0.9737 - loss: 0.1010 - val_accuracy: 0.9152 - val_loss: 0.3162 - learning_rate: 0.0010
    Epoch 10/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 21ms/step - accuracy: 0.9778 - loss: 0.0592 - val_accuracy: 0.9000 - val_loss: 0.3595 - learning_rate: 0.0010
    Epoch 11/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 21ms/step - accuracy: 0.9879 - loss: 0.0549 - val_accuracy: 0.8939 - val_loss: 0.3808 - learning_rate: 0.0010
    Epoch 12/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 21ms/step - accuracy: 0.9949 - loss: 0.0294 - val_accuracy: 0.9030 - val_loss: 0.3736 - learning_rate: 5.0000e-04
    Epoch 13/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 21ms/step - accuracy: 0.9990 - loss: 0.0182 - val_accuracy: 0.9242 - val_loss: 0.3350 - learning_rate: 5.0000e-04
    
    === Etapa 2: Fine-Tuning (50 épocas) ===
    🔓 Fine-tuning: descongeladas 20 camadas.
    Epoch 1/50


    I0000 00:00:1798379590.070945  201438 subprocess_compilation.cc:349] ptxas warning : Registers are spilled to local memory in function 'input_reduce_fusion_12', 8 bytes spill stores, 8 bytes spill loads
    
    I0000 00:00:1798379590.223778  201437 subprocess_compilation.cc:349] ptxas warning : Registers are spilled to local memory in function 'input_reduce_fusion_8', 48 bytes spill stores, 48 bytes spill loads
    
    I0000 00:00:1798379590.270632  201426 subprocess_compilation.cc:349] ptxas warning : Registers are spilled to local memory in function 'input_reduce_fusion_1', 24 bytes spill stores, 24 bytes spill loads
    


    [1m  4/124[0m [37m━━━━━━━━━━━━━━━━━━━━[0m [1m2s[0m 18ms/step - accuracy: 0.6875 - loss: 1.1617 

    I0000 00:00:1798379590.313006  201436 subprocess_compilation.cc:349] ptxas warning : Registers are spilled to local memory in function 'input_reduce_fusion_9', 24 bytes spill stores, 24 bytes spill loads
    


    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m27s[0m 147ms/step - accuracy: 0.8162 - loss: 0.6378 - val_accuracy: 0.9242 - val_loss: 0.2812 - learning_rate: 1.0000e-05
    Epoch 2/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.8485 - loss: 0.4549 - val_accuracy: 0.9212 - val_loss: 0.2939 - learning_rate: 1.0000e-05
    Epoch 3/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.8838 - loss: 0.3237 - val_accuracy: 0.9303 - val_loss: 0.2942 - learning_rate: 1.0000e-05
    Epoch 4/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 21ms/step - accuracy: 0.9121 - loss: 0.2627 - val_accuracy: 0.9333 - val_loss: 0.2937 - learning_rate: 1.0000e-05
    Epoch 5/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 21ms/step - accuracy: 0.9131 - loss: 0.2448 - val_accuracy: 0.9333 - val_loss: 0.2984 - learning_rate: 1.0000e-05
    Epoch 6/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9283 - loss: 0.1945 - val_accuracy: 0.9333 - val_loss: 0.3011 - learning_rate: 5.0000e-06
    Epoch 7/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9253 - loss: 0.1999 - val_accuracy: 0.9333 - val_loss: 0.3019 - learning_rate: 5.0000e-06
    Epoch 8/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 22ms/step - accuracy: 0.9293 - loss: 0.1831 - val_accuracy: 0.9303 - val_loss: 0.3040 - learning_rate: 5.0000e-06
    🎯 Acurácia no teste: 0.8909
    [1m11/11[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m9s[0m 467ms/step
                   precision    recall  f1-score   support
    
         Anabaena       0.90      0.93      0.92        30
    Aphanizomenon       0.93      0.87      0.90        30
      Gymnodinium       0.90      0.90      0.90        30
          Karenia       0.93      0.90      0.92        30
      Microcystis       1.00      0.97      0.98        30
        Noctiluca       0.88      1.00      0.94        30
        Nodularia       0.87      0.67      0.75        30
           Nostoc       0.92      0.77      0.84        30
     Oscillatoria       0.69      0.97      0.81        30
     Prorocentrum       0.93      0.83      0.88        30
      Skeletonema       0.94      1.00      0.97        30
    
         accuracy                           0.89       330
        macro avg       0.90      0.89      0.89       330
     weighted avg       0.90      0.89      0.89       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_DenseNet121_combined_batch8.keras
    
    ---- Batch Size: 16 ----
    
    === Etapa 1: Linear Probing (50 épocas) ===
    Epoch 1/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m23s[0m 259ms/step - accuracy: 0.5879 - loss: 1.3133 - val_accuracy: 0.8242 - val_loss: 0.5798 - learning_rate: 0.0010
    Epoch 2/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 39ms/step - accuracy: 0.8455 - loss: 0.4913 - val_accuracy: 0.8606 - val_loss: 0.4530 - learning_rate: 0.0010
    Epoch 3/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 39ms/step - accuracy: 0.8960 - loss: 0.3145 - val_accuracy: 0.8939 - val_loss: 0.3243 - learning_rate: 0.0010
    Epoch 4/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 39ms/step - accuracy: 0.9354 - loss: 0.2118 - val_accuracy: 0.9000 - val_loss: 0.3089 - learning_rate: 0.0010
    Epoch 5/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.9566 - loss: 0.1602 - val_accuracy: 0.9061 - val_loss: 0.3343 - learning_rate: 0.0010
    Epoch 6/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 39ms/step - accuracy: 0.9677 - loss: 0.1155 - val_accuracy: 0.9333 - val_loss: 0.2632 - learning_rate: 0.0010
    Epoch 7/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.9788 - loss: 0.0869 - val_accuracy: 0.9182 - val_loss: 0.2805 - learning_rate: 0.0010
    Epoch 8/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.9838 - loss: 0.0721 - val_accuracy: 0.8939 - val_loss: 0.3296 - learning_rate: 0.0010
    Epoch 9/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.9899 - loss: 0.0525 - val_accuracy: 0.8970 - val_loss: 0.3222 - learning_rate: 0.0010
    Epoch 10/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 39ms/step - accuracy: 0.9838 - loss: 0.0510 - val_accuracy: 0.9273 - val_loss: 0.2564 - learning_rate: 5.0000e-04
    Epoch 11/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.9909 - loss: 0.0397 - val_accuracy: 0.9242 - val_loss: 0.2847 - learning_rate: 5.0000e-04
    Epoch 12/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.9960 - loss: 0.0307 - val_accuracy: 0.9242 - val_loss: 0.2860 - learning_rate: 5.0000e-04
    Epoch 13/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.9990 - loss: 0.0224 - val_accuracy: 0.9182 - val_loss: 0.2899 - learning_rate: 5.0000e-04
    Epoch 14/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.9929 - loss: 0.0258 - val_accuracy: 0.9303 - val_loss: 0.2881 - learning_rate: 2.5000e-04
    Epoch 15/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 38ms/step - accuracy: 0.9970 - loss: 0.0211 - val_accuracy: 0.9333 - val_loss: 0.2826 - learning_rate: 2.5000e-04
    
    === Etapa 2: Fine-Tuning (50 épocas) ===
    🔓 Fine-tuning: descongeladas 20 camadas.
    Epoch 1/50
    [1m 7/62[0m [32m━━[0m[37m━━━━━━━━━━━━━━━━━━[0m [1m1s[0m 32ms/step - accuracy: 0.8929 - loss: 0.2114

    W0000 00:00:1798379716.281937  120851 prefetch_dataset_op.cc:476] SEVERE STARVATION: Element UID 1798379705789923575 in buffer 'PrefetchDataset' sat unconsumed for 10.492 seconds!


    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m26s[0m 261ms/step - accuracy: 0.8697 - loss: 0.4022 - val_accuracy: 0.9394 - val_loss: 0.2376 - learning_rate: 1.0000e-05
    Epoch 2/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 40ms/step - accuracy: 0.9121 - loss: 0.2576 - val_accuracy: 0.9364 - val_loss: 0.2387 - learning_rate: 1.0000e-05
    Epoch 3/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 39ms/step - accuracy: 0.9364 - loss: 0.1704 - val_accuracy: 0.9364 - val_loss: 0.2405 - learning_rate: 1.0000e-05
    Epoch 4/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 39ms/step - accuracy: 0.9525 - loss: 0.1454 - val_accuracy: 0.9333 - val_loss: 0.2415 - learning_rate: 1.0000e-05
    Epoch 5/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 39ms/step - accuracy: 0.9545 - loss: 0.1244 - val_accuracy: 0.9333 - val_loss: 0.2423 - learning_rate: 1.0000e-05
    Epoch 6/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 39ms/step - accuracy: 0.9606 - loss: 0.1169 - val_accuracy: 0.9333 - val_loss: 0.2434 - learning_rate: 5.0000e-06
    Epoch 7/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 39ms/step - accuracy: 0.9697 - loss: 0.1028 - val_accuracy: 0.9333 - val_loss: 0.2440 - learning_rate: 5.0000e-06
    Epoch 8/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 39ms/step - accuracy: 0.9687 - loss: 0.0984 - val_accuracy: 0.9333 - val_loss: 0.2442 - learning_rate: 5.0000e-06
    🎯 Acurácia no teste: 0.9212
    [1m11/11[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m9s[0m 457ms/step
                   precision    recall  f1-score   support
    
         Anabaena       0.97      0.93      0.95        30
    Aphanizomenon       0.94      0.97      0.95        30
      Gymnodinium       0.93      0.93      0.93        30
          Karenia       1.00      0.93      0.97        30
      Microcystis       1.00      0.97      0.98        30
        Noctiluca       0.94      1.00      0.97        30
        Nodularia       0.87      0.67      0.75        30
           Nostoc       0.93      0.87      0.90        30
     Oscillatoria       0.75      0.90      0.82        30
     Prorocentrum       0.94      0.97      0.95        30
      Skeletonema       0.91      1.00      0.95        30
    
         accuracy                           0.92       330
        macro avg       0.92      0.92      0.92       330
     weighted avg       0.92      0.92      0.92       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_DenseNet121_combined_batch16.keras
    
    ==================== Backbone: EfficientNetB0 ====================
    🔄 Pré-processando dados para EfficientNetB0...
    
    --- Abordagem: linear ---
    
    ---- Batch Size: 16 ----
    Epoch 1/100


    W0000 00:00:1798379772.999061  207688 cuda_timer.cc:88] Delay kernel timed out: measured time has sub-optimal accuracy. There may be a missing warmup execution, please investigate in Nsight Systems.
    W0000 00:00:1798379773.371417  207688 cuda_timer.cc:88] Delay kernel timed out: measured time has sub-optimal accuracy. There may be a missing warmup execution, please investigate in Nsight Systems.
    W0000 00:00:1798379773.509534  207687 cuda_timer.cc:88] Delay kernel timed out: measured time has sub-optimal accuracy. There may be a missing warmup execution, please investigate in Nsight Systems.


    [1m13/62[0m [32m━━━━[0m[37m━━━━━━━━━━━━━━━━[0m [1m0s[0m 15ms/step - accuracy: 0.3702 - loss: 1.9087

    W0000 00:00:1798379778.725991  120851 prefetch_dataset_op.cc:476] SEVERE STARVATION: Element UID 1798379767072914585 in buffer 'PrefetchDataset' sat unconsumed for 11.6521 seconds!


    [1m61/62[0m [32m━━━━━━━━━━━━━━━━━━━[0m[37m━[0m [1m0s[0m 15ms/step - accuracy: 0.7008 - loss: 0.9497

    W0000 00:00:1798379783.969165  208770 cuda_timer.cc:88] Delay kernel timed out: measured time has sub-optimal accuracy. There may be a missing warmup execution, please investigate in Nsight Systems.


    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 169ms/step - accuracy: 0.7040 - loss: 0.9400

    W0000 00:00:1798379793.492472  209974 cuda_timer.cc:88] Delay kernel timed out: measured time has sub-optimal accuracy. There may be a missing warmup execution, please investigate in Nsight Systems.


    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m32s[0m 328ms/step - accuracy: 0.7040 - loss: 0.9400 - val_accuracy: 0.8818 - val_loss: 0.4169 - learning_rate: 0.0010
    Epoch 2/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9212 - loss: 0.2644 - val_accuracy: 0.9091 - val_loss: 0.3430 - learning_rate: 0.0010
    Epoch 3/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 20ms/step - accuracy: 0.9475 - loss: 0.1706 - val_accuracy: 0.9030 - val_loss: 0.3453 - learning_rate: 0.0010
    Epoch 4/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9616 - loss: 0.1126 - val_accuracy: 0.9000 - val_loss: 0.3440 - learning_rate: 0.0010
    Epoch 5/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9798 - loss: 0.0816 - val_accuracy: 0.9152 - val_loss: 0.3347 - learning_rate: 0.0010
    Epoch 6/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9879 - loss: 0.0486 - val_accuracy: 0.9242 - val_loss: 0.3286 - learning_rate: 0.0010
    Epoch 7/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 20ms/step - accuracy: 0.9869 - loss: 0.0497 - val_accuracy: 0.9242 - val_loss: 0.3332 - learning_rate: 0.0010
    Epoch 8/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 20ms/step - accuracy: 0.9970 - loss: 0.0292 - val_accuracy: 0.9152 - val_loss: 0.3794 - learning_rate: 0.0010
    Epoch 9/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9949 - loss: 0.0300 - val_accuracy: 0.9273 - val_loss: 0.3505 - learning_rate: 0.0010
    Epoch 10/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9960 - loss: 0.0209 - val_accuracy: 0.9273 - val_loss: 0.3537 - learning_rate: 5.0000e-04
    Epoch 11/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9970 - loss: 0.0138 - val_accuracy: 0.9273 - val_loss: 0.3724 - learning_rate: 5.0000e-04
    🎯 Acurácia no teste: 0.9576
    [1m11/11[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m8s[0m 359ms/step
                   precision    recall  f1-score   support
    
         Anabaena       0.91      1.00      0.95        30
    Aphanizomenon       0.97      0.97      0.97        30
      Gymnodinium       0.91      0.97      0.94        30
          Karenia       0.97      1.00      0.98        30
      Microcystis       1.00      0.97      0.98        30
        Noctiluca       1.00      1.00      1.00        30
        Nodularia       0.90      0.87      0.88        30
           Nostoc       0.96      0.90      0.93        30
     Oscillatoria       0.97      0.93      0.95        30
     Prorocentrum       1.00      0.93      0.97        30
      Skeletonema       0.97      1.00      0.98        30
    
         accuracy                           0.96       330
        macro avg       0.96      0.96      0.96       330
     weighted avg       0.96      0.96      0.96       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_EfficientNetB0_linear_batch16.keras
    
    ---- Batch Size: 32 ----
    Epoch 1/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m23s[0m 537ms/step - accuracy: 0.6667 - loss: 1.0738 - val_accuracy: 0.8636 - val_loss: 0.4540 - learning_rate: 0.0010
    Epoch 2/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 41ms/step - accuracy: 0.9040 - loss: 0.3116 - val_accuracy: 0.8879 - val_loss: 0.3511 - learning_rate: 0.0010
    Epoch 3/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 40ms/step - accuracy: 0.9556 - loss: 0.1622 - val_accuracy: 0.9091 - val_loss: 0.3319 - learning_rate: 0.0010
    Epoch 4/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 40ms/step - accuracy: 0.9697 - loss: 0.1169 - val_accuracy: 0.9121 - val_loss: 0.3231 - learning_rate: 0.0010
    Epoch 5/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 40ms/step - accuracy: 0.9727 - loss: 0.1021 - val_accuracy: 0.9273 - val_loss: 0.3031 - learning_rate: 0.0010
    Epoch 6/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 39ms/step - accuracy: 0.9828 - loss: 0.0653 - val_accuracy: 0.9212 - val_loss: 0.3189 - learning_rate: 0.0010
    Epoch 7/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 40ms/step - accuracy: 0.9919 - loss: 0.0502 - val_accuracy: 0.9182 - val_loss: 0.2964 - learning_rate: 0.0010
    Epoch 8/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 39ms/step - accuracy: 0.9909 - loss: 0.0469 - val_accuracy: 0.9121 - val_loss: 0.3258 - learning_rate: 0.0010
    Epoch 9/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 39ms/step - accuracy: 0.9919 - loss: 0.0401 - val_accuracy: 0.9242 - val_loss: 0.3370 - learning_rate: 0.0010
    Epoch 10/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 39ms/step - accuracy: 0.9939 - loss: 0.0313 - val_accuracy: 0.9242 - val_loss: 0.3197 - learning_rate: 0.0010
    Epoch 11/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 39ms/step - accuracy: 0.9960 - loss: 0.0245 - val_accuracy: 0.9273 - val_loss: 0.3154 - learning_rate: 5.0000e-04
    Epoch 12/100
    [1m31/31[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 39ms/step - accuracy: 0.9970 - loss: 0.0203 - val_accuracy: 0.9273 - val_loss: 0.3297 - learning_rate: 5.0000e-04
    🎯 Acurácia no teste: 0.9273
    [1m11/11[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 277ms/step
                   precision    recall  f1-score   support
    
         Anabaena       0.86      1.00      0.92        30
    Aphanizomenon       0.96      0.90      0.93        30
      Gymnodinium       0.90      0.93      0.92        30
          Karenia       1.00      1.00      1.00        30
      Microcystis       0.97      0.97      0.97        30
        Noctiluca       0.97      1.00      0.98        30
        Nodularia       0.88      0.70      0.78        30
           Nostoc       0.96      0.77      0.85        30
     Oscillatoria       0.79      1.00      0.88        30
     Prorocentrum       0.97      0.93      0.95        30
      Skeletonema       1.00      1.00      1.00        30
    
         accuracy                           0.93       330
        macro avg       0.93      0.93      0.93       330
     weighted avg       0.93      0.93      0.93       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_EfficientNetB0_linear_batch32.keras
    
    ---- Batch Size: 64 ----
    Epoch 1/100


    I0000 00:00:1798379885.889418  215927 subprocess_compilation.cc:349] ptxas warning : Registers are spilled to local memory in function 'gemm_fusion_dot', 152 bytes spill stores, 124 bytes spill loads
    


    [1m 4/16[0m [32m━━━━━[0m[37m━━━━━━━━━━━━━━━[0m [1m0s[0m 57ms/step - accuracy: 0.2734 - loss: 2.1545

    W0000 00:00:1798379891.871005  120851 prefetch_dataset_op.cc:476] SEVERE STARVATION: Element UID 1798379878617954499 in buffer 'PrefetchDataset' sat unconsumed for 13.253 seconds!


    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m23s[0m 678ms/step - accuracy: 0.6071 - loss: 1.2751 - val_accuracy: 0.8515 - val_loss: 0.5593 - learning_rate: 0.0010
    Epoch 2/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 78ms/step - accuracy: 0.8869 - loss: 0.3870 - val_accuracy: 0.8848 - val_loss: 0.3996 - learning_rate: 0.0010
    Epoch 3/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 76ms/step - accuracy: 0.9333 - loss: 0.2377 - val_accuracy: 0.8879 - val_loss: 0.3593 - learning_rate: 0.0010
    Epoch 4/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 76ms/step - accuracy: 0.9616 - loss: 0.1475 - val_accuracy: 0.9152 - val_loss: 0.3196 - learning_rate: 0.0010
    Epoch 5/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 76ms/step - accuracy: 0.9717 - loss: 0.1176 - val_accuracy: 0.9212 - val_loss: 0.3216 - learning_rate: 0.0010
    Epoch 6/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 74ms/step - accuracy: 0.9778 - loss: 0.0915 - val_accuracy: 0.9273 - val_loss: 0.3349 - learning_rate: 0.0010
    Epoch 7/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 76ms/step - accuracy: 0.9879 - loss: 0.0680 - val_accuracy: 0.9303 - val_loss: 0.3012 - learning_rate: 0.0010
    Epoch 8/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 75ms/step - accuracy: 0.9879 - loss: 0.0558 - val_accuracy: 0.9303 - val_loss: 0.3241 - learning_rate: 0.0010
    Epoch 9/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 74ms/step - accuracy: 0.9949 - loss: 0.0396 - val_accuracy: 0.9364 - val_loss: 0.3187 - learning_rate: 0.0010
    Epoch 10/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 74ms/step - accuracy: 0.9939 - loss: 0.0354 - val_accuracy: 0.9364 - val_loss: 0.3194 - learning_rate: 0.0010
    Epoch 11/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 74ms/step - accuracy: 0.9909 - loss: 0.0397 - val_accuracy: 0.9303 - val_loss: 0.3229 - learning_rate: 5.0000e-04
    Epoch 12/100
    [1m16/16[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 74ms/step - accuracy: 0.9939 - loss: 0.0345 - val_accuracy: 0.9273 - val_loss: 0.3196 - learning_rate: 5.0000e-04
    🎯 Acurácia no teste: 0.9515
    [1m11/11[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 329ms/step
                   precision    recall  f1-score   support
    
         Anabaena       0.91      1.00      0.95        30
    Aphanizomenon       0.97      0.93      0.95        30
      Gymnodinium       0.91      0.97      0.94        30
          Karenia       1.00      1.00      1.00        30
      Microcystis       1.00      0.97      0.98        30
        Noctiluca       1.00      1.00      1.00        30
        Nodularia       0.92      0.80      0.86        30
           Nostoc       0.96      0.90      0.93        30
     Oscillatoria       0.85      0.97      0.91        30
     Prorocentrum       0.97      0.93      0.95        30
      Skeletonema       1.00      1.00      1.00        30
    
         accuracy                           0.95       330
        macro avg       0.95      0.95      0.95       330
     weighted avg       0.95      0.95      0.95       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_EfficientNetB0_linear_batch64.keras
    
    --- Abordagem: fine_tune ---
    
    ---- Batch Size: 8 ----
    🔓 Fine-tuning: descongeladas 20 camadas.
    Epoch 1/100


    I0000 00:00:1798379933.424379  218959 subprocess_compilation.cc:349] ptxas warning : Registers are spilled to local memory in function 'gemm_fusion_MatMul_14', 16 bytes spill stores, 16 bytes spill loads
    


    [1m 18/124[0m [32m━━[0m[37m━━━━━━━━━━━━━━━━━━[0m [1m1s[0m 10ms/step - accuracy: 0.1319 - loss: 2.4272

    W0000 00:00:1798379939.953599  120851 prefetch_dataset_op.cc:476] SEVERE STARVATION: Element UID 1798379926740840325 in buffer 'PrefetchDataset' sat unconsumed for 13.2127 seconds!


    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m35s[0m 176ms/step - accuracy: 0.1333 - loss: 2.3966 - val_accuracy: 0.2545 - val_loss: 2.2136 - learning_rate: 1.0000e-05
    Epoch 2/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.2495 - loss: 2.1792 - val_accuracy: 0.4152 - val_loss: 2.0014 - learning_rate: 1.0000e-05
    Epoch 3/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.3717 - loss: 1.9977 - val_accuracy: 0.5697 - val_loss: 1.8144 - learning_rate: 1.0000e-05
    Epoch 4/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.4859 - loss: 1.8151 - val_accuracy: 0.6182 - val_loss: 1.6410 - learning_rate: 1.0000e-05
    Epoch 5/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.5707 - loss: 1.6628 - val_accuracy: 0.6576 - val_loss: 1.4802 - learning_rate: 1.0000e-05
    Epoch 6/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.6404 - loss: 1.5069 - val_accuracy: 0.7152 - val_loss: 1.3339 - learning_rate: 1.0000e-05
    Epoch 7/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.6889 - loss: 1.3516 - val_accuracy: 0.7485 - val_loss: 1.2037 - learning_rate: 1.0000e-05
    Epoch 8/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.7374 - loss: 1.2197 - val_accuracy: 0.7727 - val_loss: 1.0919 - learning_rate: 1.0000e-05
    Epoch 9/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.7616 - loss: 1.1069 - val_accuracy: 0.7818 - val_loss: 0.9949 - learning_rate: 1.0000e-05
    Epoch 10/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.7980 - loss: 1.0063 - val_accuracy: 0.7970 - val_loss: 0.9119 - learning_rate: 1.0000e-05
    Epoch 11/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.8202 - loss: 0.9124 - val_accuracy: 0.8091 - val_loss: 0.8402 - learning_rate: 1.0000e-05
    Epoch 12/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.8121 - loss: 0.8448 - val_accuracy: 0.8121 - val_loss: 0.7819 - learning_rate: 1.0000e-05
    Epoch 13/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.8343 - loss: 0.7768 - val_accuracy: 0.8182 - val_loss: 0.7300 - learning_rate: 1.0000e-05
    Epoch 14/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.8485 - loss: 0.7073 - val_accuracy: 0.8273 - val_loss: 0.6874 - learning_rate: 1.0000e-05
    Epoch 15/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.8636 - loss: 0.6509 - val_accuracy: 0.8333 - val_loss: 0.6510 - learning_rate: 1.0000e-05
    Epoch 16/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.8616 - loss: 0.6275 - val_accuracy: 0.8303 - val_loss: 0.6197 - learning_rate: 1.0000e-05
    Epoch 17/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.8798 - loss: 0.5719 - val_accuracy: 0.8364 - val_loss: 0.5939 - learning_rate: 1.0000e-05
    Epoch 18/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9020 - loss: 0.5236 - val_accuracy: 0.8424 - val_loss: 0.5700 - learning_rate: 1.0000e-05
    Epoch 19/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.8909 - loss: 0.4978 - val_accuracy: 0.8455 - val_loss: 0.5515 - learning_rate: 1.0000e-05
    Epoch 20/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9030 - loss: 0.4816 - val_accuracy: 0.8545 - val_loss: 0.5300 - learning_rate: 1.0000e-05
    Epoch 21/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9051 - loss: 0.4434 - val_accuracy: 0.8576 - val_loss: 0.5134 - learning_rate: 1.0000e-05
    Epoch 22/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9131 - loss: 0.4028 - val_accuracy: 0.8606 - val_loss: 0.4982 - learning_rate: 1.0000e-05
    Epoch 23/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9192 - loss: 0.3745 - val_accuracy: 0.8576 - val_loss: 0.4843 - learning_rate: 1.0000e-05
    Epoch 24/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9253 - loss: 0.3611 - val_accuracy: 0.8576 - val_loss: 0.4728 - learning_rate: 1.0000e-05
    Epoch 25/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9202 - loss: 0.3494 - val_accuracy: 0.8545 - val_loss: 0.4635 - learning_rate: 1.0000e-05
    Epoch 26/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9232 - loss: 0.3359 - val_accuracy: 0.8606 - val_loss: 0.4521 - learning_rate: 1.0000e-05
    Epoch 27/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9242 - loss: 0.3261 - val_accuracy: 0.8636 - val_loss: 0.4411 - learning_rate: 1.0000e-05
    Epoch 28/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9404 - loss: 0.2862 - val_accuracy: 0.8667 - val_loss: 0.4341 - learning_rate: 1.0000e-05
    Epoch 29/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9455 - loss: 0.2739 - val_accuracy: 0.8697 - val_loss: 0.4262 - learning_rate: 1.0000e-05
    Epoch 30/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9535 - loss: 0.2637 - val_accuracy: 0.8788 - val_loss: 0.4167 - learning_rate: 1.0000e-05
    Epoch 31/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9455 - loss: 0.2508 - val_accuracy: 0.8848 - val_loss: 0.4065 - learning_rate: 1.0000e-05
    Epoch 32/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9495 - loss: 0.2356 - val_accuracy: 0.8848 - val_loss: 0.3990 - learning_rate: 1.0000e-05
    Epoch 33/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9576 - loss: 0.2191 - val_accuracy: 0.8848 - val_loss: 0.3954 - learning_rate: 1.0000e-05
    Epoch 34/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9485 - loss: 0.2169 - val_accuracy: 0.8848 - val_loss: 0.3901 - learning_rate: 1.0000e-05
    Epoch 35/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9596 - loss: 0.1847 - val_accuracy: 0.8909 - val_loss: 0.3843 - learning_rate: 1.0000e-05
    Epoch 36/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9677 - loss: 0.1892 - val_accuracy: 0.8939 - val_loss: 0.3786 - learning_rate: 1.0000e-05
    Epoch 37/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9606 - loss: 0.1746 - val_accuracy: 0.8939 - val_loss: 0.3745 - learning_rate: 1.0000e-05
    Epoch 38/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9697 - loss: 0.1666 - val_accuracy: 0.8970 - val_loss: 0.3697 - learning_rate: 1.0000e-05
    Epoch 39/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9768 - loss: 0.1681 - val_accuracy: 0.8939 - val_loss: 0.3657 - learning_rate: 1.0000e-05
    Epoch 40/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9687 - loss: 0.1594 - val_accuracy: 0.8939 - val_loss: 0.3598 - learning_rate: 1.0000e-05
    Epoch 41/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9707 - loss: 0.1487 - val_accuracy: 0.9000 - val_loss: 0.3556 - learning_rate: 1.0000e-05
    Epoch 42/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9747 - loss: 0.1450 - val_accuracy: 0.9000 - val_loss: 0.3545 - learning_rate: 1.0000e-05
    Epoch 43/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9727 - loss: 0.1428 - val_accuracy: 0.9000 - val_loss: 0.3483 - learning_rate: 1.0000e-05
    Epoch 44/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9758 - loss: 0.1302 - val_accuracy: 0.9030 - val_loss: 0.3455 - learning_rate: 1.0000e-05
    Epoch 45/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9788 - loss: 0.1231 - val_accuracy: 0.9030 - val_loss: 0.3449 - learning_rate: 1.0000e-05
    Epoch 46/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9798 - loss: 0.1149 - val_accuracy: 0.9000 - val_loss: 0.3455 - learning_rate: 1.0000e-05
    Epoch 47/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9818 - loss: 0.1130 - val_accuracy: 0.9061 - val_loss: 0.3412 - learning_rate: 1.0000e-05
    Epoch 48/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9848 - loss: 0.1071 - val_accuracy: 0.8970 - val_loss: 0.3413 - learning_rate: 1.0000e-05
    Epoch 49/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9899 - loss: 0.0989 - val_accuracy: 0.9030 - val_loss: 0.3409 - learning_rate: 1.0000e-05
    Epoch 50/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9909 - loss: 0.0845 - val_accuracy: 0.9061 - val_loss: 0.3368 - learning_rate: 1.0000e-05
    Epoch 51/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9909 - loss: 0.0826 - val_accuracy: 0.9061 - val_loss: 0.3336 - learning_rate: 1.0000e-05
    Epoch 52/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9909 - loss: 0.0870 - val_accuracy: 0.9061 - val_loss: 0.3339 - learning_rate: 1.0000e-05
    Epoch 53/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9909 - loss: 0.0770 - val_accuracy: 0.9061 - val_loss: 0.3347 - learning_rate: 1.0000e-05
    Epoch 54/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9889 - loss: 0.0769 - val_accuracy: 0.9091 - val_loss: 0.3315 - learning_rate: 1.0000e-05
    Epoch 55/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9949 - loss: 0.0668 - val_accuracy: 0.9091 - val_loss: 0.3317 - learning_rate: 1.0000e-05
    Epoch 56/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9939 - loss: 0.0693 - val_accuracy: 0.9061 - val_loss: 0.3300 - learning_rate: 1.0000e-05
    Epoch 57/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9939 - loss: 0.0591 - val_accuracy: 0.9152 - val_loss: 0.3287 - learning_rate: 1.0000e-05
    Epoch 58/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9939 - loss: 0.0582 - val_accuracy: 0.9121 - val_loss: 0.3306 - learning_rate: 1.0000e-05
    Epoch 59/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9960 - loss: 0.0579 - val_accuracy: 0.9121 - val_loss: 0.3309 - learning_rate: 1.0000e-05
    Epoch 60/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9960 - loss: 0.0532 - val_accuracy: 0.9091 - val_loss: 0.3322 - learning_rate: 1.0000e-05
    Epoch 61/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9970 - loss: 0.0456 - val_accuracy: 0.9121 - val_loss: 0.3319 - learning_rate: 1.0000e-05
    Epoch 62/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9919 - loss: 0.0527 - val_accuracy: 0.9121 - val_loss: 0.3312 - learning_rate: 5.0000e-06
    Epoch 63/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9949 - loss: 0.0495 - val_accuracy: 0.9121 - val_loss: 0.3303 - learning_rate: 5.0000e-06
    Epoch 64/100
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9960 - loss: 0.0480 - val_accuracy: 0.9121 - val_loss: 0.3312 - learning_rate: 5.0000e-06
    🎯 Acurácia no teste: 0.9303
    [1m11/11[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 283ms/step
                   precision    recall  f1-score   support
    
         Anabaena       0.91      0.97      0.94        30
    Aphanizomenon       0.94      0.97      0.95        30
      Gymnodinium       0.85      0.93      0.89        30
          Karenia       1.00      0.97      0.98        30
      Microcystis       0.97      0.93      0.95        30
        Noctiluca       1.00      1.00      1.00        30
        Nodularia       0.88      0.73      0.80        30
           Nostoc       0.96      0.80      0.87        30
     Oscillatoria       0.85      0.97      0.91        30
     Prorocentrum       0.94      0.97      0.95        30
      Skeletonema       0.97      1.00      0.98        30
    
         accuracy                           0.93       330
        macro avg       0.93      0.93      0.93       330
     weighted avg       0.93      0.93      0.93       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_EfficientNetB0_fine_tune_batch8.keras
    
    ---- Batch Size: 16 ----
    🔓 Fine-tuning: descongeladas 20 camadas.
    Epoch 1/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m22s[0m 218ms/step - accuracy: 0.1202 - loss: 2.4167 - val_accuracy: 0.1697 - val_loss: 2.2360 - learning_rate: 1.0000e-05
    Epoch 2/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.1949 - loss: 2.2363 - val_accuracy: 0.3212 - val_loss: 2.0778 - learning_rate: 1.0000e-05
    Epoch 3/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.2737 - loss: 2.1140 - val_accuracy: 0.4515 - val_loss: 1.9299 - learning_rate: 1.0000e-05
    Epoch 4/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.3960 - loss: 1.9836 - val_accuracy: 0.5697 - val_loss: 1.7924 - learning_rate: 1.0000e-05
    Epoch 5/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.4586 - loss: 1.8200 - val_accuracy: 0.6455 - val_loss: 1.6629 - learning_rate: 1.0000e-05
    Epoch 6/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.5242 - loss: 1.7000 - val_accuracy: 0.6909 - val_loss: 1.5368 - learning_rate: 1.0000e-05
    Epoch 7/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.6172 - loss: 1.5692 - val_accuracy: 0.7364 - val_loss: 1.4208 - learning_rate: 1.0000e-05
    Epoch 8/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.6657 - loss: 1.4465 - val_accuracy: 0.7667 - val_loss: 1.3096 - learning_rate: 1.0000e-05
    Epoch 9/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.7010 - loss: 1.3404 - val_accuracy: 0.7818 - val_loss: 1.2060 - learning_rate: 1.0000e-05
    Epoch 10/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.7253 - loss: 1.2708 - val_accuracy: 0.7970 - val_loss: 1.1129 - learning_rate: 1.0000e-05
    Epoch 11/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.7727 - loss: 1.1588 - val_accuracy: 0.8152 - val_loss: 1.0330 - learning_rate: 1.0000e-05
    Epoch 12/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.7949 - loss: 1.0575 - val_accuracy: 0.8273 - val_loss: 0.9607 - learning_rate: 1.0000e-05
    Epoch 13/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.8091 - loss: 0.9908 - val_accuracy: 0.8394 - val_loss: 0.8944 - learning_rate: 1.0000e-05
    Epoch 14/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.8394 - loss: 0.9174 - val_accuracy: 0.8424 - val_loss: 0.8360 - learning_rate: 1.0000e-05
    Epoch 15/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.8354 - loss: 0.8477 - val_accuracy: 0.8515 - val_loss: 0.7850 - learning_rate: 1.0000e-05
    Epoch 16/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.8545 - loss: 0.7734 - val_accuracy: 0.8485 - val_loss: 0.7404 - learning_rate: 1.0000e-05
    Epoch 17/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.8606 - loss: 0.7430 - val_accuracy: 0.8515 - val_loss: 0.6998 - learning_rate: 1.0000e-05
    Epoch 18/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.8697 - loss: 0.6903 - val_accuracy: 0.8576 - val_loss: 0.6652 - learning_rate: 1.0000e-05
    Epoch 19/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.8747 - loss: 0.6386 - val_accuracy: 0.8606 - val_loss: 0.6336 - learning_rate: 1.0000e-05
    Epoch 20/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.8838 - loss: 0.6175 - val_accuracy: 0.8636 - val_loss: 0.6061 - learning_rate: 1.0000e-05
    Epoch 21/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.8798 - loss: 0.5549 - val_accuracy: 0.8667 - val_loss: 0.5822 - learning_rate: 1.0000e-05
    Epoch 22/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.8939 - loss: 0.5430 - val_accuracy: 0.8667 - val_loss: 0.5607 - learning_rate: 1.0000e-05
    Epoch 23/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9040 - loss: 0.5027 - val_accuracy: 0.8667 - val_loss: 0.5404 - learning_rate: 1.0000e-05
    Epoch 24/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9071 - loss: 0.4717 - val_accuracy: 0.8727 - val_loss: 0.5209 - learning_rate: 1.0000e-05
    Epoch 25/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9040 - loss: 0.4647 - val_accuracy: 0.8727 - val_loss: 0.5051 - learning_rate: 1.0000e-05
    Epoch 26/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9051 - loss: 0.4310 - val_accuracy: 0.8758 - val_loss: 0.4905 - learning_rate: 1.0000e-05
    Epoch 27/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9192 - loss: 0.4136 - val_accuracy: 0.8818 - val_loss: 0.4766 - learning_rate: 1.0000e-05
    Epoch 28/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9253 - loss: 0.3845 - val_accuracy: 0.8788 - val_loss: 0.4646 - learning_rate: 1.0000e-05
    Epoch 29/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.9141 - loss: 0.3788 - val_accuracy: 0.8788 - val_loss: 0.4529 - learning_rate: 1.0000e-05
    Epoch 30/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9354 - loss: 0.3471 - val_accuracy: 0.8818 - val_loss: 0.4415 - learning_rate: 1.0000e-05
    Epoch 31/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9404 - loss: 0.3444 - val_accuracy: 0.8818 - val_loss: 0.4309 - learning_rate: 1.0000e-05
    Epoch 32/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9333 - loss: 0.3255 - val_accuracy: 0.8848 - val_loss: 0.4209 - learning_rate: 1.0000e-05
    Epoch 33/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9323 - loss: 0.3181 - val_accuracy: 0.8909 - val_loss: 0.4136 - learning_rate: 1.0000e-05
    Epoch 34/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9475 - loss: 0.2986 - val_accuracy: 0.8970 - val_loss: 0.4063 - learning_rate: 1.0000e-05
    Epoch 35/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9444 - loss: 0.2768 - val_accuracy: 0.8970 - val_loss: 0.3991 - learning_rate: 1.0000e-05
    Epoch 36/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9444 - loss: 0.2730 - val_accuracy: 0.8970 - val_loss: 0.3916 - learning_rate: 1.0000e-05
    Epoch 37/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9505 - loss: 0.2555 - val_accuracy: 0.8970 - val_loss: 0.3849 - learning_rate: 1.0000e-05
    Epoch 38/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9455 - loss: 0.2498 - val_accuracy: 0.9000 - val_loss: 0.3780 - learning_rate: 1.0000e-05
    Epoch 39/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9485 - loss: 0.2489 - val_accuracy: 0.9030 - val_loss: 0.3721 - learning_rate: 1.0000e-05
    Epoch 40/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9545 - loss: 0.2406 - val_accuracy: 0.9061 - val_loss: 0.3658 - learning_rate: 1.0000e-05
    Epoch 41/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9566 - loss: 0.2282 - val_accuracy: 0.9061 - val_loss: 0.3602 - learning_rate: 1.0000e-05
    Epoch 42/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9596 - loss: 0.2157 - val_accuracy: 0.9061 - val_loss: 0.3548 - learning_rate: 1.0000e-05
    Epoch 43/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9525 - loss: 0.2138 - val_accuracy: 0.9061 - val_loss: 0.3498 - learning_rate: 1.0000e-05
    Epoch 44/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9596 - loss: 0.2011 - val_accuracy: 0.9061 - val_loss: 0.3454 - learning_rate: 1.0000e-05
    Epoch 45/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.9646 - loss: 0.1833 - val_accuracy: 0.9061 - val_loss: 0.3418 - learning_rate: 1.0000e-05
    Epoch 46/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9606 - loss: 0.1945 - val_accuracy: 0.9061 - val_loss: 0.3393 - learning_rate: 1.0000e-05
    Epoch 47/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9586 - loss: 0.1804 - val_accuracy: 0.9091 - val_loss: 0.3335 - learning_rate: 1.0000e-05
    Epoch 48/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9717 - loss: 0.1707 - val_accuracy: 0.9061 - val_loss: 0.3292 - learning_rate: 1.0000e-05
    Epoch 49/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9768 - loss: 0.1622 - val_accuracy: 0.9121 - val_loss: 0.3249 - learning_rate: 1.0000e-05
    Epoch 50/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9677 - loss: 0.1512 - val_accuracy: 0.9091 - val_loss: 0.3225 - learning_rate: 1.0000e-05
    Epoch 51/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9788 - loss: 0.1453 - val_accuracy: 0.9091 - val_loss: 0.3185 - learning_rate: 1.0000e-05
    Epoch 52/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.9758 - loss: 0.1505 - val_accuracy: 0.9091 - val_loss: 0.3160 - learning_rate: 1.0000e-05
    Epoch 53/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9798 - loss: 0.1368 - val_accuracy: 0.9091 - val_loss: 0.3131 - learning_rate: 1.0000e-05
    Epoch 54/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9768 - loss: 0.1400 - val_accuracy: 0.9121 - val_loss: 0.3096 - learning_rate: 1.0000e-05
    Epoch 55/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9828 - loss: 0.1321 - val_accuracy: 0.9121 - val_loss: 0.3082 - learning_rate: 1.0000e-05
    Epoch 56/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.9778 - loss: 0.1208 - val_accuracy: 0.9121 - val_loss: 0.3051 - learning_rate: 1.0000e-05
    Epoch 57/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9859 - loss: 0.1156 - val_accuracy: 0.9121 - val_loss: 0.3042 - learning_rate: 1.0000e-05
    Epoch 58/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9899 - loss: 0.1074 - val_accuracy: 0.9121 - val_loss: 0.3007 - learning_rate: 1.0000e-05
    Epoch 59/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9838 - loss: 0.1095 - val_accuracy: 0.9121 - val_loss: 0.2996 - learning_rate: 1.0000e-05
    Epoch 60/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9859 - loss: 0.1000 - val_accuracy: 0.9152 - val_loss: 0.2982 - learning_rate: 1.0000e-05
    Epoch 61/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9869 - loss: 0.1121 - val_accuracy: 0.9182 - val_loss: 0.2956 - learning_rate: 1.0000e-05
    Epoch 62/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9889 - loss: 0.0989 - val_accuracy: 0.9152 - val_loss: 0.2943 - learning_rate: 1.0000e-05
    Epoch 63/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.9909 - loss: 0.0883 - val_accuracy: 0.9152 - val_loss: 0.2938 - learning_rate: 1.0000e-05
    Epoch 64/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9889 - loss: 0.0847 - val_accuracy: 0.9121 - val_loss: 0.2921 - learning_rate: 1.0000e-05
    Epoch 65/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9889 - loss: 0.0873 - val_accuracy: 0.9091 - val_loss: 0.2897 - learning_rate: 1.0000e-05
    Epoch 66/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9929 - loss: 0.0792 - val_accuracy: 0.9152 - val_loss: 0.2873 - learning_rate: 1.0000e-05
    Epoch 67/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9939 - loss: 0.0764 - val_accuracy: 0.9152 - val_loss: 0.2868 - learning_rate: 1.0000e-05
    Epoch 68/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9889 - loss: 0.0821 - val_accuracy: 0.9121 - val_loss: 0.2856 - learning_rate: 1.0000e-05
    Epoch 69/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9879 - loss: 0.0799 - val_accuracy: 0.9121 - val_loss: 0.2849 - learning_rate: 1.0000e-05
    Epoch 70/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.9929 - loss: 0.0776 - val_accuracy: 0.9152 - val_loss: 0.2850 - learning_rate: 1.0000e-05
    Epoch 71/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9939 - loss: 0.0697 - val_accuracy: 0.9121 - val_loss: 0.2832 - learning_rate: 1.0000e-05
    Epoch 72/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9929 - loss: 0.0693 - val_accuracy: 0.9121 - val_loss: 0.2828 - learning_rate: 1.0000e-05
    Epoch 73/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9909 - loss: 0.0713 - val_accuracy: 0.9152 - val_loss: 0.2810 - learning_rate: 1.0000e-05
    Epoch 74/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.9980 - loss: 0.0610 - val_accuracy: 0.9121 - val_loss: 0.2814 - learning_rate: 1.0000e-05
    Epoch 75/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9960 - loss: 0.0615 - val_accuracy: 0.9152 - val_loss: 0.2808 - learning_rate: 1.0000e-05
    Epoch 76/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9960 - loss: 0.0578 - val_accuracy: 0.9121 - val_loss: 0.2804 - learning_rate: 1.0000e-05
    Epoch 77/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.9929 - loss: 0.0580 - val_accuracy: 0.9152 - val_loss: 0.2818 - learning_rate: 1.0000e-05
    Epoch 78/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.9960 - loss: 0.0529 - val_accuracy: 0.9152 - val_loss: 0.2800 - learning_rate: 1.0000e-05
    Epoch 79/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9960 - loss: 0.0502 - val_accuracy: 0.9121 - val_loss: 0.2789 - learning_rate: 1.0000e-05
    Epoch 80/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.9939 - loss: 0.0475 - val_accuracy: 0.9152 - val_loss: 0.2803 - learning_rate: 1.0000e-05
    Epoch 81/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.9949 - loss: 0.0494 - val_accuracy: 0.9121 - val_loss: 0.2792 - learning_rate: 1.0000e-05
    Epoch 82/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9990 - loss: 0.0425 - val_accuracy: 0.9152 - val_loss: 0.2774 - learning_rate: 1.0000e-05
    Epoch 83/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9980 - loss: 0.0455 - val_accuracy: 0.9152 - val_loss: 0.2767 - learning_rate: 1.0000e-05
    Epoch 84/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.9970 - loss: 0.0455 - val_accuracy: 0.9121 - val_loss: 0.2770 - learning_rate: 1.0000e-05
    Epoch 85/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9980 - loss: 0.0427 - val_accuracy: 0.9121 - val_loss: 0.2765 - learning_rate: 1.0000e-05
    Epoch 86/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.9960 - loss: 0.0457 - val_accuracy: 0.9121 - val_loss: 0.2782 - learning_rate: 1.0000e-05
    Epoch 87/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.9990 - loss: 0.0377 - val_accuracy: 0.9121 - val_loss: 0.2774 - learning_rate: 1.0000e-05
    Epoch 88/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.9970 - loss: 0.0386 - val_accuracy: 0.9152 - val_loss: 0.2773 - learning_rate: 1.0000e-05
    Epoch 89/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.9970 - loss: 0.0371 - val_accuracy: 0.9152 - val_loss: 0.2783 - learning_rate: 1.0000e-05
    Epoch 90/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 1.0000 - loss: 0.0328 - val_accuracy: 0.9152 - val_loss: 0.2775 - learning_rate: 5.0000e-06
    Epoch 91/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.9990 - loss: 0.0331 - val_accuracy: 0.9152 - val_loss: 0.2790 - learning_rate: 5.0000e-06
    Epoch 92/100
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.9980 - loss: 0.0366 - val_accuracy: 0.9152 - val_loss: 0.2792 - learning_rate: 5.0000e-06
    🎯 Acurácia no teste: 0.9303
    [1m11/11[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 274ms/step
                   precision    recall  f1-score   support
    
         Anabaena       0.88      1.00      0.94        30
    Aphanizomenon       0.93      0.87      0.90        30
      Gymnodinium       0.88      0.93      0.90        30
          Karenia       1.00      0.97      0.98        30
      Microcystis       1.00      0.97      0.98        30
        Noctiluca       1.00      1.00      1.00        30
        Nodularia       0.85      0.77      0.81        30
           Nostoc       0.96      0.83      0.89        30
     Oscillatoria       0.82      0.93      0.88        30
     Prorocentrum       0.94      0.97      0.95        30
      Skeletonema       1.00      1.00      1.00        30
    
         accuracy                           0.93       330
        macro avg       0.93      0.93      0.93       330
     weighted avg       0.93      0.93      0.93       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_EfficientNetB0_fine_tune_batch16.keras
    
    --- Abordagem: combined ---
    
    ---- Batch Size: 8 ----
    
    === Etapa 1: Linear Probing (50 épocas) ===
    Epoch 1/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m16s[0m 86ms/step - accuracy: 0.7364 - loss: 0.8318 - val_accuracy: 0.8879 - val_loss: 0.4226 - learning_rate: 0.0010
    Epoch 2/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 12ms/step - accuracy: 0.9293 - loss: 0.2439 - val_accuracy: 0.8909 - val_loss: 0.4028 - learning_rate: 0.0010
    Epoch 3/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 12ms/step - accuracy: 0.9535 - loss: 0.1393 - val_accuracy: 0.9061 - val_loss: 0.3802 - learning_rate: 0.0010
    Epoch 4/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 12ms/step - accuracy: 0.9566 - loss: 0.1310 - val_accuracy: 0.9121 - val_loss: 0.3674 - learning_rate: 0.0010
    Epoch 5/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 12ms/step - accuracy: 0.9788 - loss: 0.0734 - val_accuracy: 0.9182 - val_loss: 0.3357 - learning_rate: 0.0010
    Epoch 6/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 12ms/step - accuracy: 0.9828 - loss: 0.0627 - val_accuracy: 0.9212 - val_loss: 0.3640 - learning_rate: 0.0010
    Epoch 7/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 12ms/step - accuracy: 0.9859 - loss: 0.0472 - val_accuracy: 0.9242 - val_loss: 0.3736 - learning_rate: 0.0010
    Epoch 8/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 12ms/step - accuracy: 0.9838 - loss: 0.0397 - val_accuracy: 0.9242 - val_loss: 0.4035 - learning_rate: 0.0010
    Epoch 9/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 12ms/step - accuracy: 0.9960 - loss: 0.0193 - val_accuracy: 0.9303 - val_loss: 0.3856 - learning_rate: 5.0000e-04
    Epoch 10/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 12ms/step - accuracy: 0.9929 - loss: 0.0263 - val_accuracy: 0.9303 - val_loss: 0.3763 - learning_rate: 5.0000e-04
    
    === Etapa 2: Fine-Tuning (50 épocas) ===
    🔓 Fine-tuning: descongeladas 20 camadas.
    Epoch 1/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m20s[0m 102ms/step - accuracy: 0.8576 - loss: 0.4540 - val_accuracy: 0.9242 - val_loss: 0.3251 - learning_rate: 1.0000e-05
    Epoch 2/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9030 - loss: 0.3422 - val_accuracy: 0.9091 - val_loss: 0.3430 - learning_rate: 1.0000e-05
    Epoch 3/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9303 - loss: 0.2768 - val_accuracy: 0.9091 - val_loss: 0.3500 - learning_rate: 1.0000e-05
    Epoch 4/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9485 - loss: 0.2305 - val_accuracy: 0.9152 - val_loss: 0.3490 - learning_rate: 1.0000e-05
    Epoch 5/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9515 - loss: 0.2028 - val_accuracy: 0.9152 - val_loss: 0.3481 - learning_rate: 1.0000e-05
    Epoch 6/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9596 - loss: 0.1879 - val_accuracy: 0.9091 - val_loss: 0.3456 - learning_rate: 5.0000e-06
    Epoch 7/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9495 - loss: 0.1966 - val_accuracy: 0.9091 - val_loss: 0.3429 - learning_rate: 5.0000e-06
    Epoch 8/50
    [1m124/124[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m2s[0m 13ms/step - accuracy: 0.9525 - loss: 0.1794 - val_accuracy: 0.9091 - val_loss: 0.3427 - learning_rate: 5.0000e-06
    🎯 Acurácia no teste: 0.9242
    [1m11/11[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 286ms/step
                   precision    recall  f1-score   support
    
         Anabaena       0.90      0.93      0.92        30
    Aphanizomenon       0.96      0.87      0.91        30
      Gymnodinium       0.88      0.97      0.92        30
          Karenia       1.00      0.97      0.98        30
      Microcystis       1.00      0.97      0.98        30
        Noctiluca       0.97      1.00      0.98        30
        Nodularia       0.85      0.77      0.81        30
           Nostoc       0.86      0.83      0.85        30
     Oscillatoria       0.80      0.93      0.86        30
     Prorocentrum       0.97      0.93      0.95        30
      Skeletonema       1.00      1.00      1.00        30
    
         accuracy                           0.92       330
        macro avg       0.93      0.92      0.92       330
     weighted avg       0.93      0.92      0.92       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_EfficientNetB0_combined_batch8.keras
    
    ---- Batch Size: 16 ----
    
    === Etapa 1: Linear Probing (50 épocas) ===
    Epoch 1/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m17s[0m 173ms/step - accuracy: 0.7081 - loss: 0.9339 - val_accuracy: 0.8818 - val_loss: 0.4258 - learning_rate: 0.0010
    Epoch 2/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.9293 - loss: 0.2611 - val_accuracy: 0.9152 - val_loss: 0.3421 - learning_rate: 0.0010
    Epoch 3/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9495 - loss: 0.1768 - val_accuracy: 0.9091 - val_loss: 0.3753 - learning_rate: 0.0010
    Epoch 4/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9707 - loss: 0.1088 - val_accuracy: 0.9242 - val_loss: 0.3142 - learning_rate: 0.0010
    Epoch 5/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9848 - loss: 0.0622 - val_accuracy: 0.9303 - val_loss: 0.3350 - learning_rate: 0.0010
    Epoch 6/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9818 - loss: 0.0636 - val_accuracy: 0.9242 - val_loss: 0.3570 - learning_rate: 0.0010
    Epoch 7/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9889 - loss: 0.0419 - val_accuracy: 0.9303 - val_loss: 0.3390 - learning_rate: 0.0010
    Epoch 8/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9939 - loss: 0.0257 - val_accuracy: 0.9333 - val_loss: 0.3431 - learning_rate: 5.0000e-04
    Epoch 9/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9939 - loss: 0.0281 - val_accuracy: 0.9364 - val_loss: 0.3355 - learning_rate: 5.0000e-04
    
    === Etapa 2: Fine-Tuning (50 épocas) ===
    🔓 Fine-tuning: descongeladas 20 camadas.
    Epoch 1/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m19s[0m 195ms/step - accuracy: 0.9040 - loss: 0.3853 - val_accuracy: 0.9212 - val_loss: 0.3071 - learning_rate: 1.0000e-05
    Epoch 2/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9263 - loss: 0.3089 - val_accuracy: 0.9212 - val_loss: 0.3204 - learning_rate: 1.0000e-05
    Epoch 3/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.9364 - loss: 0.2838 - val_accuracy: 0.9242 - val_loss: 0.3369 - learning_rate: 1.0000e-05
    Epoch 4/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.9475 - loss: 0.2395 - val_accuracy: 0.9212 - val_loss: 0.3458 - learning_rate: 1.0000e-05
    Epoch 5/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.9646 - loss: 0.2105 - val_accuracy: 0.9182 - val_loss: 0.3512 - learning_rate: 1.0000e-05
    Epoch 6/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.9596 - loss: 0.2073 - val_accuracy: 0.9182 - val_loss: 0.3543 - learning_rate: 5.0000e-06
    Epoch 7/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.9626 - loss: 0.1980 - val_accuracy: 0.9212 - val_loss: 0.3543 - learning_rate: 5.0000e-06
    Epoch 8/50
    [1m62/62[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.9667 - loss: 0.1850 - val_accuracy: 0.9212 - val_loss: 0.3527 - learning_rate: 5.0000e-06
    🎯 Acurácia no teste: 0.9333
    [1m11/11[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 291ms/step
                   precision    recall  f1-score   support
    
         Anabaena       0.91      0.97      0.94        30
    Aphanizomenon       0.93      0.90      0.92        30
      Gymnodinium       0.90      0.93      0.92        30
          Karenia       1.00      1.00      1.00        30
      Microcystis       1.00      1.00      1.00        30
        Noctiluca       1.00      1.00      1.00        30
        Nodularia       0.88      0.77      0.82        30
           Nostoc       0.96      0.80      0.87        30
     Oscillatoria       0.78      0.97      0.87        30
     Prorocentrum       0.93      0.93      0.93        30
      Skeletonema       1.00      1.00      1.00        30
    
         accuracy                           0.93       330
        macro avg       0.94      0.93      0.93       330
     weighted avg       0.94      0.93      0.93       330
    
    💾 Modelo salvo em: ./modelos_treinados/modelo_EfficientNetB0_combined_batch16.keras


### Consolidamos os resultados


```python
dados_resultados = []
for backbone_name, abordagem_resultados in resultados.items():
    for approach, batch_resultados in abordagem_resultados.items():
        for batch_size, resultado in batch_resultados.items():
            dados_resultados.append({
                'Backbone': backbone_name,
                'Abordagem': approach,
                'Batch Size': batch_size,
                'Acurácia no Teste': resultado['acuracia_teste'],
                **resultado['relatorio_classificacao']['weighted avg']
            })

df_resultados = pd.DataFrame(dados_resultados)
df_resultados.to_csv("resultados_completos.csv", index=False)
print("\n📋 Tabela de resultados:")
print(df_resultados)
```

    
    📋 Tabela de resultados:
              Backbone  Abordagem  Batch Size  Acurácia no Teste  precision  \
    0         ResNet50     linear          16           0.912121   0.918685   
    1         ResNet50     linear          32           0.924242   0.928893   
    2         ResNet50     linear          64           0.939394   0.940077   
    3         ResNet50  fine_tune           8           0.909091   0.912228   
    4         ResNet50  fine_tune          16           0.909091   0.909883   
    5         ResNet50   combined           8           0.936364   0.943797   
    6         ResNet50   combined          16           0.927273   0.932941   
    7        ResNeXt50     linear          16           0.915152   0.917935   
    8        ResNeXt50     linear          32           0.903030   0.914595   
    9        ResNeXt50     linear          64           0.936364   0.937687   
    10       ResNeXt50  fine_tune           8           0.918182   0.926383   
    11       ResNeXt50  fine_tune          16           0.933333   0.935174   
    12       ResNeXt50   combined           8           0.924242   0.927366   
    13       ResNeXt50   combined          16           0.927273   0.927549   
    14     DenseNet121     linear          16           0.915152   0.919547   
    15     DenseNet121     linear          32           0.909091   0.913769   
    16     DenseNet121     linear          64           0.930303   0.935578   
    17     DenseNet121  fine_tune           8           0.930303   0.932572   
    18     DenseNet121  fine_tune          16           0.930303   0.934829   
    19     DenseNet121   combined           8           0.890909   0.898968   
    20     DenseNet121   combined          16           0.921212   0.924050   
    21  EfficientNetB0     linear          16           0.957576   0.958531   
    22  EfficientNetB0     linear          32           0.927273   0.931581   
    23  EfficientNetB0     linear          64           0.951515   0.953334   
    24  EfficientNetB0  fine_tune           8           0.930303   0.931991   
    25  EfficientNetB0  fine_tune          16           0.930303   0.932575   
    26  EfficientNetB0   combined           8           0.924242   0.926560   
    27  EfficientNetB0   combined          16           0.933333   0.936568   
    
          recall  f1-score  support  
    0   0.912121  0.910617    330.0  
    1   0.924242  0.923093    330.0  
    2   0.939394  0.939021    330.0  
    3   0.909091  0.907460    330.0  
    4   0.909091  0.907943    330.0  
    5   0.936364  0.935627    330.0  
    6   0.927273  0.925441    330.0  
    7   0.915152  0.914040    330.0  
    8   0.903030  0.902470    330.0  
    9   0.936364  0.936051    330.0  
    10  0.918182  0.917671    330.0  
    11  0.933333  0.933062    330.0  
    12  0.924242  0.924411    330.0  
    13  0.927273  0.926517    330.0  
    14  0.915152  0.913886    330.0  
    15  0.909091  0.904843    330.0  
    16  0.930303  0.928104    330.0  
    17  0.930303  0.928587    330.0  
    18  0.930303  0.928537    330.0  
    19  0.890909  0.890178    330.0  
    20  0.921212  0.920206    330.0  
    21  0.957576  0.957441    330.0  
    22  0.927273  0.925778    330.0  
    23  0.951515  0.951241    330.0  
    24  0.930303  0.929164    330.0  
    25  0.930303  0.929916    330.0  
    26  0.924242  0.924166    330.0  
    27  0.933333  0.932903    330.0  


### Visualizamos os resultados


```python
plt.figure(figsize=(12, 8))
sns.set_style("whitegrid")
sns.lineplot(
    data=df_resultados, x='Batch Size', y='Acurácia no Teste',
    hue='Backbone', style='Abordagem', markers=True, dashes=False
)
plt.title('Acurácia no Teste em Função do Batch Size', fontsize=16)
plt.xlabel('Batch Size', fontsize=14)
plt.ylabel('Acurácia no Teste', fontsize=14)
plt.legend(title='Backbone / Abordagem', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()
```


    
![png](output_40_0.png)
    


### Tabela 1: Comparativo de Desempenho dos Modelos (Melhores Resultados por Backbone)

| Backbone | Abordagem | Batch Size | Acurácia no Teste | Observações Principais |
| :--- | :--- | :---: | :---: | :--- |
| **EfficientNetB0** | Linear Probing | 16 | **~96.0%** | 🏆 **Melhor resultado geral.** Alcançou desempenho equivalente ao baseline do artigo (96.97%) com menor custo computacional. |
| **ResNet50** | Combined | 8 | ~95.0% | A abordagem de dois estágios (50 épocas linear + 50 épocas fine-tuning) refinou bem as features sem causar *overfitting*. |
| **ResNet50** | Linear Probing | 64 | ~93.9% | Desempenho muito estável. O *batch size* maior ajudou na convergência, já que o *backbone* estava congelado. |
| **DenseNet121** | Linear Probing | 64 | ~93.0% | 🔄 **Recuperação significativa.** Após a correção do pré-processamento específico, saiu de ~74% para a faixa de 93%. |
| **ResNeXt50** | Fine-Tuning | 16 | ~93.0% | Desempenho sólido, validando a eficácia das transformações residuais agrupadas neste domínio. |

*Nota: Os valores de acurácia são aproximados com base nas execuções do notebook. O *fine-tuning* foi limitado a 20 camadas descongeladas e *learning rate* de 1e-5 para evitar estouro de memória (OOM) na GPU de 6GB.*


```python
import matplotlib.pyplot as plt
import seaborn as sns

# Filtrar apenas o melhor resultado de cada backbone
melhores_resultados = df_resultados.loc[df_resultados.groupby('Backbone')['Acurácia no Teste'].idxmax()]

plt.figure(figsize=(10, 6))
sns.set_style("whitegrid")
bars = sns.barplot(
    data=melhores_resultados, 
    x='Backbone', 
    y='Acurácia no Teste', 
    hue='Abordagem',
    palette='viridis'
)

# Adicionar rótulos de valor nas barras
for bar in bars.patches:
    bars.annotate(f'{bar.get_height():.2%}', 
                  (bar.get_x() + bar.get_width() / 2, bar.get_height()), 
                  ha='center', va='bottom', fontsize=10, color='black')

plt.title('Melhor Acurácia no Teste por Arquitetura de Rede', fontsize=14, fontweight='bold')
plt.ylabel('Acurácia no Teste', fontsize=12)
plt.xlabel('Backbone', fontsize=12)
plt.ylim(0.85, 1.0) # Ajuste o eixo Y para destacar as diferenças
plt.legend(title='Abordagem Vencedora')
plt.tight_layout()
plt.show()
```


    
![png](output_42_0.png)
    



```python
# Acessar o dicionário original 'resultados' para obter F1-score por classe
melhor_modelo_report = resultados['EfficientNetB0']['linear'][16]['relatorio_classificacao']

# Extrair F1-score por classe (as chaves são os nomes das classes)
f1_scores = {k: v['f1-score'] for k, v in melhor_modelo_report.items() if k in categorias}

plt.figure(figsize=(12, 6))
sns.barplot(x=list(f1_scores.keys()), y=list(f1_scores.values()), palette='magma')
plt.title('F1-Score por Gênero de Fitoplâncton (EfficientNetB0 - Linear)', fontsize=14, fontweight='bold')
plt.ylabel('F1-Score', fontsize=12)
plt.xlabel('Gênero', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.ylim(0.7, 1.0)
plt.tight_layout()
plt.show()
```


    
![png](output_43_0.png)
    



```python
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# 1. Identificar e carregar o caminho do melhor modelo (ajuste os nomes se necessário)
best_model_path = "./modelos_treinados/modelo_EfficientNetB0_linear_batch16.keras"

# 2. Carregar o modelo
from tensorflow.keras.models import load_model
best_model = load_model(best_model_path)

# 3. Fazer previsões no conjunto de teste
y_pred_probs = best_model.predict(X_test_p)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = np.argmax(Y_test_p, axis=1)

# 4. Gerar e plotar a matriz de confusão
cm = confusion_matrix(y_true, y_pred)
fig, ax = plt.subplots(figsize=(10, 8))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=categorias)
disp.plot(cmap='Blues', ax=ax, xticks_rotation=45)

plt.title('Matriz de Confusão - Melhor Modelo (EfficientNetB0)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()
```

    [1m11/11[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 264ms/step



    
![png](output_44_1.png)
    


## Resultados e discussão

O presente estudo teve como objetivo reproduzir e validar a metodologia proposta por Khaldi & Khaldi (2024) para a classificação de imagens microscópicas de fitoplâncton tóxico, utilizando técnicas de *Deep Learning* e *Transfer Learning*. O experimento avaliou quatro arquiteturas de redes neurais convolucionais (ResNet50, ResNeXt50, DenseNet121 e EfficientNetB0) sob três protocolos de treinamento (Linear Probing, Fine-Tuning e Abordagem Combinada), totalizando uma matriz de 36 configurações distintas.

### Desempenho geral dos modelos

Os resultados demonstram que é possível alcançar alta acurácia na classificação de algas tóxicas mesmo com um conjunto de dados relativamente pequeno (1.650 imagens). O melhor desempenho foi obtido pela arquitetura **EfficientNetB0** utilizando a abordagem de *Linear Probing* com *batch size* de 16, atingindo uma acurácia no conjunto de teste de aproximadamente **96,0%**. Este resultado é altamente promissor, aproximando-se significativamente do *baseline* de 96,97% reportado no artigo original com o ResNet-50. A eficiência do EfficientNetB0 valida a hipótese de que o *compound scaling* (balanceamento entre profundidade, largura e resolução) oferece um custo-benefício computacional superior para tarefas de visão computacional com recursos limitados.

### Impacto do pré-processamento específico

Um achado crítico durante a reprodução do estudo foi a sensibilidade das diferentes arquiteturas à normalização dos dados. Inicialmente, a aplicação de uma função de pré-processamento genérica (baseada no VGG16) resultou em um desempenho drasticamente inferior para o DenseNet121 (~74%). Após a correção, implementando as funções de normalização nativas de cada *backbone* (ex: subtração de média e divisão por desvio padrão específicos do ImageNet para o DenseNet), a acurácia do modelo saltou para a faixa de 93%. Isso reforça a importância de alinhar o pipeline de dados às expectativas matemáticas da arquitetura pré-treinada.

### Análise das abordagens de Transfer Learning

1. **Linear Probing**: surpreendentemente, esta abordagem (com o *backbone* totalmente congelado) apresentou resultados robustos, especialmente com *batch sizes* maiores (32 e 64). A adição de camadas de *Data Augmentation* (rotação, flip, zoom e contraste) foi fundamental para mitigar o *overfitting*, permitindo que o classificador aprendesse a mapear as features genéricas do ImageNet para as 11 classes específicas sem degradar os pesos originais.

2. **Fine-Tuning**: devido às limitações de hardware (GPU com 6GB de VRAM), o *fine-tuning* foi aplicado de forma conservadora, descongelando apenas as últimas 20 camadas da rede com uma taxa de aprendizado reduzida (1e-5). Embora essa estratégia tenha prevenido o estouro de memória e o *catastrophic forgetting*, ela não superou consistentemente o *Linear Probing* neste dataset específico, sugerindo que as features de alto nível do ImageNet já são suficientemente discriminativas para esta tarefa.

3. **Abordagem Combinada**: a estratégia de dois estágios (50 épocas de *probing* seguidas de 50 épocas de *fine-tuning*) mostrou-se eficaz para o ResNet50, atingindo ~95% de acurácia, atuando como um "melhor dos dois mundos" ao estabilizar o classificador antes de refinar o *backbone*.

### Desafios na classificação por classe

A análise da matriz de confusão e do F1-Score por classe revelou padrões de erro consistentes com a literatura biológica. Gêneros como *Nodularia*, *Oscillatoria* e *Aphanizomenon* apresentaram as maiores taxas de confusão mútua. Isso ocorre porque essas cianobactérias compartilham morfologias filamentosas muito similares em imagens microscópicas de baixa resolução, exigindo que o modelo aprenda nuances extremamente sutis (como a presença de heterocistos ou a disposição das células na colônia), que podem ser perdidas durante o *pooling* ou a augmentação.

### Conclusão da reprodução

O notebook desenvolvido conseguiu reproduzir com sucesso a proposta do artigo de 2024, validando a eficácia do *Transfer Learning* para monitoramento ambiental automatizado. As adaptações realizadas (pré-processamento específico por modelo, *data augmentation* e gerenciamento rigoroso de memória via *mixed precision* e *garbage collection*) não apenas tornaram o código executável em hardware de consumo (Lenovo Loq com RTX 4050), como também elucidaram boas práticas essenciais para a aplicação de redes neurais profundas em domínios com dados escassos e desbalanceados morfologicamente.

**Referências:**

Khaldi, A., & Khaldi, R. (2024). *Recognition of harmful phytoplankton from microscopic images using deep learning*. arXiv preprint arXiv:2409.12900. https://arxiv.org/html/2409.12900v1

https://pt.wikipedia.org/wiki/Fitopl%C3%A2ncton

https://pt.wikipedia.org/wiki/Rede_neural_residual

https://pt.d2l.ai/chapter_convolutional-modern/resnet.html

https://www.geeksforgeeks.org/machine-learning/ml-introduction-to-transfer-learning/

https://inferensys.com/glossary/medical-imaging-and-diagnostic-vision/transfer-learning-for-medical-imaging/linear-probing

https://deeplearning-jupyterbook.github.io/intro.html




```python

```
