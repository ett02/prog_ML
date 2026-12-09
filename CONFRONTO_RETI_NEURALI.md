# Confronto delle Reti Neurali Presenti nel Progetto: Architettura, Pro, Contro e Impatto su BADGE

> Guida tecnica di riferimento su tutte le architetture neurali presenti nella repository (`mlpMod`, `ResNet`, `VGG`, `linMod` e le CNN legacy `Net1`/`Net2`/`Net3`), con analisi dei parametri, compatibilità coi dataset, vantaggi, limiti e influenza diretta sul funzionamento di **BADGE**.

---

## 1. Il Contratto Comune delle Reti in BADGE

A differenza di un normale classificatore PyTorch (che restituisce solo i `logits`), in questo progetto **tutte le reti neurali devono esporre due elementi fondamentali** richiesti dalla classe `Strategy`:

1. **`forward(x) -> (logits, emb)`**: restituisce sia le predizioni pre-softmax (`logits` $\in \mathbb{R}^{B \times C}$), sia il vettore delle attivazioni del **penultimo strato** (`emb` $= z(x) \in \mathbb{R}^{B \times d}$).
2. **`get_embedding_dim() -> d`**: restituisce la dimensione $d$ di `emb`.

**Perché `emb` è così importante per BADGE?**  
BADGE non calcola il gradiente sull'intera rete (che per VGG16 avrebbe 14.7 milioni di componenti!), ma **solo rispetto ai pesi dell'ultimo strato lineare** che mappa $z(x) \to \text{logits}$:
$$g_x = \tilde{p}(x) \otimes z(x) \in \mathbb{R}^{C \cdot d}$$
Di conseguenza, l'architettura scelta influenza BADGE su **due fronti**:
- **Qualità della rappresentazione $z(x)$ e calibrazione delle probabilità $p(x)$** (determina quanto i punti scelti siano davvero informativi e diversi);
- **Dimensione $d = \text{embDim}$** (determina la dimensionalità $C \cdot d$ dello spazio in cui opera `k-means++`, impattando tempi di query e memoria).

---

## 2. Tabella Comparativa Generale

*(Conteggi parametri calcolati per $C = 10$ classi.)*

| Modello | Flag CLI | Definito in | Input richiesto | Parametri totali | `embDim` ($d$) | Spazio BADGE ($C \cdot d$) | `BatchNorm` / `Dropout` | Velocità Training | Stato in `run.py` vs Estensioni |
|---|---|---|---|---:|---:|---:|---|---|---|
| **`mlpMod`** | `--model mlp` | [`run.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/run.py#L185-L200) | Qualsiasi (flatten) | **101.760** *(MNIST)*<br>**394.624** *(CIFAR)* | `128` *(configurabile via `--nEmb`)* | `1.280` | Nessuno / Nessuno | Molto alta | Funziona ovunque |
| **`ResNet18`** *(CIFAR-slim)* | `--model resnet` | [`resnet.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/resnet.py#L69-L104) | Immagini RGB `3×32×32` | **701.466** *(~0.70M)* | `128` | `1.280` | Sì (20 layer) / No | Alta | Funziona ovunque |
| **`VGG16`** *(CIFAR-BN)* | `--model vgg` | [`vgg.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/vgg.py#L13-L40) | Immagini RGB `3×32×32` | **14.728.266** *(~14.73M)* | `512` | `5.120` | Sì (13 layer) / No | Lenta (3–5× ResNet) | Bug con BADGE in `run.py`; **risolto** in `cosine_badge` e `warmstart_aug_badge` |
| **`linMod`** | `--model lin` | [`run.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/run.py#L172-L182) | Qualsiasi (flatten) | **7.850** *(MNIST)*<br>**30.730** *(CIFAR)* | `784` *(MNIST)*<br>`3.072` *(CIFAR)* | `7.840` / `30.720` | Nessuno / Nessuno | Istantanea (ma fatica a convergere al 99%) | Bug con BADGE e loop infinito in `run.py`; **risolto** nelle estensioni |
| **`Net1` / `Net2` / `Net3`** | *(Nessuno)* | [`model.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/model.py#L14-L80) | `1×28×28` (`Net1`)<br>`3×32×32` (`Net2/3`) | **21.840** / **501.152** / **131.088** | `50` | `500` | No / **Sì** (`Dropout` + `Dropout2d`) | Molto alta | *Legacy*: importate ma mai usate da `run.py` |

*(Nota: [`resnet.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/resnet.py#L106-L116) e [`vgg.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/vgg.py#L5-L10) definiscono anche `ResNet34`, `ResNet50`, `ResNet101`, `ResNet152` e `VGG11`, `VGG13`, `VGG19`, ma gli script CLI istanziano di default `ResNet18()` e `VGG('VGG16')`.)*

---

## 3. Analisi Dettagliata di Ciascuna Rete: Pro e Contro

### 3.1 `mlpMod` — Multi-Layer Perceptron (`--model mlp`)
- **Struttura** ([`run.py:185-200`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/run.py#L185-L200)): appiattisce l'input in un vettore 1D e applica un singolo hidden layer fully-connected seguito da ReLU e da un classificatore lineare **senza bias** (`Flatten -> Linear(dim, nEmb) -> ReLU -> Linear(nEmb, nClasses, bias=False)`).
- **Dataset compatibili**: **Tutti** (`MNIST`, `FashionMNIST`, `SVHN`, `CIFAR10` ed è l'**unico modello compatibile con i dataset tabulari OpenML** `--did > 0`).

**Pro:**
- **Estrema rapidità e leggerezza**: ~100k parametri su `28×28`; permette di fare ablation study completi (es. 6 valori di $\alpha$ × 2 batch size × più repliche) in pochi minuti.
- **Versatilità totale**: non fa assunzioni sulla forma spaziale dell'input e permette di variare facilmente la dimensione dell'embedding tramite `--nEmb` (utile per studiare come la dimensione di $z(x)$ impatta BADGE).
- **Nessuna instabilità su batch minuscoli**: non avendo `BatchNorm`, funziona stabilmente anche partendo da pochissime etichette (`nStart = 20` o `100`).

**Contro:**
- **Assenza di invarianza spaziale**: appiattendo i pixel perde la struttura 2D delle immagini; su immagini RGB complesse (`CIFAR10`, `SVHN`) raggiunge accuratezze molto inferiori rispetto alle CNN (`ResNet`/`VGG`).
- **Capacità limitata (1 solo hidden layer)**: su dataset più ambigui (es. `FashionMNIST` oltre 1.500–2.500 campioni) fatica a raggiungere il criterio originale del 99% di training accuracy senza `patience`/`max_epochs`.

---

### 3.2 `ResNet18` — Residual Network "CIFAR-slim" (`--model resnet`)
- **Struttura** ([`resnet.py:69-104`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/resnet.py#L69-L104)): versione adattata specificamente per immagini piccole `32×32`:
  - **Differenza importante rispetto alla ResNet-18 standard di ImageNet**: invece dei canali `[64, 128, 256, 512]` (~11.2M parametri, `embDim=512`), usa canali ridotti di 4× **`[16, 32, 64, 128]`** (**~0.70M parametri**, **16× più leggera**!) e sostituisce la convoluzione iniziale `7×7 stride 2 + MaxPool` con una convoluzione `3×3 stride 1` per non distruggere subito la risoluzione `32×32`.
  - Composta da 4 stage di 2 `BasicBlock` con **connessioni residuali (*skip connections*)** e `BatchNorm2d`, seguiti da `avg_pool2d(4)` che produce `emb` $\in \mathbb{R}^{128}$ e `Linear(128, 10)`.
- **Dataset compatibili**: `CIFAR10` e `SVHN` (`3×32×32`). *Incompatibile out-of-the-box con `MNIST`/`FashionMNIST` (`1×28×28`).*

**Pro:**
- **Miglior equilibrio assoluto qualità/velocità per Computer Vision nel progetto**: cattura feature gerarchiche spaziali con appena ~701k parametri (21× più leggera di `VGG16`!), addestrandosi rapidamente su GPU T4.
- **Ottimizzazione stabile grazie alle skip connections**: i collegamenti residuali $F(x) + x$ evitano la scomparsa del gradiente nei 18 strati, rendendo sia il *Cold-Start* sia il *Warm-Start* molto più fluidi rispetto a `VGG16`.
- **Embedding compatto (`embDim = 128`)**: genera uno spazio dei gradienti BADGE di dimensione `1.280` (4× più piccolo di `VGG16`), rendendo la fase `query()` di BADGE rapidissima e poco esosa di RAM.

**Contro:**
- **Sensibilità di `BatchNorm2d` ai pool iniziali molto piccoli**: con `nStart = 100` e `batch_size = 128` (1 solo batch per epoca), la rete memorizza il batch in poche iterazioni prima che `running_mean` e `running_var` dei 20 layer `BatchNorm2d` convergano, causando collasso delle predizioni in `.eval()` al Round 0 (risolvibile partendo con `nStart = 1000`).
- **Tendenza all'overfitting senza Data Augmentation**: non avendo `Dropout` e venendo addestrata con `weight_decay=0` nel codice originale, senza `--aug 1` memorizza rapidamente i pixel di CIFAR-10 fermandosi intorno al ~43% a 10k etichette (mentre sale oltre il ~65–72% attivando `RandomCrop` + `HorizontalFlip`).

---

### 3.3 `VGG16` — Deep CNN Sequenziale con BatchNorm (`--model vgg`)
- **Struttura** ([`vgg.py:13-40`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/vgg.py#L13-L40)): 13 strati convoluzionali `3×3` impilati sequenzialmente (senza skip connections), ciascuno seguito da `BatchNorm2d` e `ReLU`, alternati a 5 `MaxPool2d(2, 2)` che dimezzano l'immagine da `32×32` fino a `1×1` con `512` canali. A differenza della VGG-16 classica di ImageNet, **elimina i 3 enormi layer densi da 4096 neuroni**, collegando direttamente l'embedding `512`-dimensionale a `self.classifier = nn.Linear(512, 10)`.
- **Dataset compatibili**: `CIFAR10` e `SVHN` (`3×32×32`).

**Pro:**
- **Alta capacità espressiva (~14.73M parametri, `embDim = 512`)**: utile nel paper originale per dimostrare che BADGE funziona anche su reti molto sovra-parametrizzate e con spazi di embedding ad alta dimensionalità ($C \cdot d = 5.120$).
- **Architettura puramente feed-forward**: utile come benchmark di controllo per confrontare CNN con e senza connessioni residuali.

**Contro:**
- **Molto pesante e lenta (3–5× più lenta di `ResNet18`)**: ~21 volte più parametri di `ResNet18`; allunga notevolmente le campagne multi-replica su Kaggle.
- **Query BADGE (e soprattutto BAIT) più costose**: `embDim = 512` quadruplica la dimensione dei prodotti scalari in `k-means++` (e manda `BAIT` in *Out-Of-Memory* sulle GPU da 16 GB).
- **Assenza di skip connections + forte overfitting**: più lenta a convergere da zero con `Adam(lr=1e-4)` e molto soggetta a memorizzazione sui piccoli pool dei primi round.
- **Bug nel codice originale**: chiamando l'ultimo layer `self.classifier` invece di `self.linear`, mandava in crash `BadgeSampling` in `strategy.py:308` *(già corretto nei nostri moduli `cosine_badge/` e `warmstart_aug_badge/`)*.

---

### 3.4 `linMod` — Modello Lineare / Regressione Logistica Multinomiale (`--model lin`)
- **Struttura** ([`run.py:172-182`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/run.py#L172-L182)): nessun hidden layer; un unico `nn.Linear(dim, nClasses)`. Restituisce come "embedding" `emb` direttamente **l'input grezzo appiattito $x$**!
- **Dataset compatibili**: tutti i dataset vision (`MNIST`, `FashionMNIST`, `SVHN`, `CIFAR10`).

**Pro:**
- **Modello convesso e interpretabile**: la cross-entropy rispetto a un modello lineare è un problema convesso! È quindi il banco di prova teorico più pulito (senza non-convessità o minimi locali), in cui il gradient embedding di BADGE coincide con il **gradiente dell'intero modello**, non solo dell'ultimo layer.
- **Forward/backward istantanei**: pochissimi parametri (7.850 su MNIST, 30.730 su CIFAR-10).

**Contro:**
- **Capacità predittiva molto bassa (underfitting)**: su CIFAR-10 un classificatore lineare sui pixel grezzi non supera ~35–40% neanche con tutto il dataset; inoltre non può quasi mai raggiungere il 99% di training accuracy (nel codice originale questo causava un loop infinito per il typo `'lin'` vs `'linear'` in `strategy.py:80`, risolto nelle nostre estensioni).
- **Paradosso dell'`embDim` elevatissimo e fisso**: poiché `emb = x`, su CIFAR-10 ha `embDim = 3.072` ($C \cdot d = 30.720$, **24× più grande di ResNet18**!), rendendo la fase `query()` di `k-means++` paradossalmente più lenta di una CNN profonda, con rappresentazioni $z(x) = x$ statiche che non migliorano mai di round in round.

---

### 3.5 `Net1`, `Net2`, `Net3` — Piccole CNN Legacy con Dropout ([`model.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/model.py))
- **Struttura**: tre piccole CNN a 2–3 strati convoluzionali (`Net1` per `MNIST`/`FashionMNIST` da ~22k param., `Net2` per `SVHN` da ~501k param., `Net3` per `CIFAR10` da ~131k param.), tutte con `embDim = 50` e strati di **`Dropout2d` e `F.dropout`**.
- **Stato**: ereditate dal repository `deep-active-learning` di Kuan-Hao Huang; `get_net` è importato in `run.py` ma **non è collegato all'argomento `--model`**.

**Pro:**
- **Uniche reti del progetto dotate di `Dropout`**: sono le sole architetture su cui le strategie bayesiane MC-Dropout presenti in `query_strategies/` (`BALDDropout`, `EntropySamplingDropout`, `LeastConfidenceDropout`, `MarginSamplingDropout`) funzionano realmente (sulle altre reti 10 passaggi con dropout producono 10 output identici!).
- **Embedding ultra-compatto (`embDim = 50`)** e CNN nativa per `1×28×28` (`Net1`).

**Contro:**
- Non selezionabili da CLI senza modificare `run.py` e incompatibili con `BadgeSampling` originale per via del nome dell'ultimo layer (`self.fc2` / `self.fc3`).

---

## 4. Effetto Geometrico delle Reti sulle Nostre Modifiche (`cosine_badge` e `warmstart_aug_badge`)

1. **Cono positivo degli embedding post-ReLU (`mlpMod`, `ResNet18`, `VGG16`) vs spazio intero (`linMod`)**:
   - In `mlpMod`, `ResNet18` e `VGG16`, l'embedding $z(x)$ esce sempre da una `ReLU` (o `ReLU + AvgPool`), quindi ha **tutte le coordinate non negative** ($z(x) \in \mathbb{R}_{\ge 0}^d$). Di conseguenza il coseno spaziale $\cos\theta(z_x, z_c)$ è sempre $\in [0, 1]$, e i segni negativi in $\cos\theta(g_x, c) = \cos\theta(\tilde{p}_x, \tilde{p}_c)\cdot\cos\theta(z_x, z_c)$ derivano unicamente dall'opposizione tra le classi predette in $\tilde{p}$! In `linMod` invece $z(x) = x$ contiene pixel normalizzati sia positivi sia negativi.
2. **Quale rete usare e perché nella relazione**:
   - **`mlpMod` su `FashionMNIST` / `MNIST`**: scelta ideale per **studi estensivi di iperparametri** (come lo sweep completo su 6 valori di $\alpha$ e 2 batch size in `cosine_badge/`), grazie all'alta velocità e all'assenza di `BatchNorm`.
   - **`ResNet18` su `CIFAR10`**: scelta ideale per **validare il comportamento Deep Learning realistico** (sia per `cosine_badge/` su immagini naturali, sia soprattutto per `warmstart_aug_badge/`, dove `RandomCrop + Flip`, `BatchNorm2d` e i 18 strati profondi mostrano chiaramente la differenza tra *Cold-Start*, *Warm-Start* e regolarizzazione).
   - **`VGG16`**: utile citarla nella relazione per spiegare la scalabilità di BADGE a `embDim = 512` (~14.7M parametri) e il bug `self.classifier` individuato nella codebase originale, evitando però di usarla per sweep multi-replica su Kaggle dato il costo 4–5× superiore a `ResNet18` a parità di dataset.
