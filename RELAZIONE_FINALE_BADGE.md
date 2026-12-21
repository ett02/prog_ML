# Analisi Teorica, Ingegnerizzazione ed Estensioni Sperimentali dell'Algoritmo BADGE per il Deep Batch Active Learning

> **Studio della Geometria dei Gradient Embeddings (Weighted Cosine BADGE), del Protocollo di Addestramento (Warm-Starting & Data Augmentation) e della Riduzione Dimensionale su CIFAR-100 (Top-$m$ e Matrix-Free PCA)**

| Campo | Dettaglio |
| :--- | :--- |
| **Corso di Laurea** | Informatica / Ingegneria Informatica — Relazione del Progetto di Machine Learning |
| **Studente** | [Nome e Cognome] — Matricola [Numero Matricola] |
| **Docente** | Prof. [Nome e Cognome del Docente] |
| **Paper di Riferimento** | J. T. Ash, C. Zhang, A. Krishnamurthy, J. Langford, A. Agarwal, *"Deep Batch Active Learning by Diverse, Uncertain Gradient Lower Bounds"*, **ICLR 2020** (`arXiv:1906.03671v2`) |
| **Ambiente di Calcolo** | PyTorch · Kaggle 2× NVIDIA Tesla T4 (16 GB VRAM) · Repository `prog_ML` (architettura *Zero-Touch*) |
| **Versione Impaginata PDF** | [`RELAZIONE_FINALE_BADGE.pdf`](RELAZIONE_FINALE_BADGE.pdf) (20 pagine A4 con tutte le figure ad alta risoluzione) |

---

## Sommario (Abstract)

L'apprendimento attivo (*Active Learning*) riduce drasticamente il costo di etichettatura nel Deep Learning selezionando in modo adattivo i campioni più informativi per il modello. In questa relazione analizziamo **BADGE** (*Batch Active learning by Diverse Gradient Embeddings*, Ash et al., ICLR 2020), algoritmo di riferimento nel *Deep Batch Active Learning* che combina incertezza predittiva e diversità intra-batch senza iperparametri tramite il seeding *k*-MEANS++ sui gradient embeddings dell'ultimo strato.

Partendo dalla trattazione teorica del paper originale e dall'audit ingegneristico della repository ufficiale — preservata inalterata con approccio *Zero-Touch* e affiancata dal pacchetto condiviso `badge_common/` — presentiamo **tre campagne sperimentali originali** mirate a indagare i limiti teorici, applicativi e di scalabilità di BADGE:

1. **Weighted Cosine BADGE ($\alpha$-BADGE)** su FashionMNIST (MLP, `nQuery` $\in \{100, 500\}$), che separa direzione e norma disegnando una curva a campana con ottimo in $\alpha = 2$, dominando BADGE Euclideo in senso di Pareto (+0,31 pp AULC, +0,46 pp accuracy, −25% punti quasi-collineari) a costo computazionale nullo;
2. **Studio fattoriale 2×2 Warm-Starting × Data Augmentation** su CIFAR-10 (ResNet-18), che verifica empiricamente la *Loss of Plasticity* del fine-tuning puro (−11,44 pp), l'enorme efficienza della data augmentation (62,60% → 81,53%) e il ruolo "curativo" dell'augmentation su `Warm_Aug` (74,84% con speedup 2,0×);
3. **Riduzione Dimensionale su CIFAR-100** ($K = 100$ classi, $g_x \in \mathbb{R}^{12.800}$), dove dimostriamo la bassa dimensionalità intrinseca dei gradienti (66,1% di varianza già in 128 componenti) e mostriamo come una **Matrix-Free Randomized PCA** su GPU ($p = 64$) comprima di 200× tagliando la RAM di 102× (2.344 MB → 23 MB) e i tempi di ~30× rispetto al BADGE 2020 senza perdita di AULC (+0,16 pp), mentre `Top-1` supera persino la baseline esatta (+0,49 pp Top-1, +0,56 pp Top-5).

---

## Indice Generale

1. [Introduzione e Contesto del Deep Batch Active Learning](#1-introduzione-e-contesto-del-deep-batch-active-learning)
2. [Il Lavoro Originale: Analisi del Paper BADGE (Ash et al., ICLR 2020)](#2-il-lavoro-originale-analisi-del-paper-badge-ash-et-al-iclr-2020)
3. [Architettura Software, Reti Neurali e Workflow Sperimentale](#3-architettura-software-reti-neurali-e-workflow-sperimentale)
4. [Esperimento 1: Distanza Euclidea vs Weighted Cosine BADGE ($\alpha$-BADGE)](#4-esperimento-1-distanza-euclidea-vs-weighted-cosine-badge-alpha-badge)
5. [Esperimento 2: Warm-Starting e Data Augmentation su BADGE (2×2)](#5-esperimento-2-warm-starting-e-data-augmentation-su-badge-2x2)
6. [Esperimento 3: Riduzione Dimensionale del Gradient Embedding su CIFAR-100](#6-esperimento-3-riduzione-dimensionale-del-gradient-embedding-su-cifar-100)
7. [Sintesi Integrata, Conclusioni, Bibliografia e Mappa Repository](#7-sintesi-integrata-conclusioni-bibliografia-e-mappa-repository)

---

## 1. Introduzione e Contesto del Deep Batch Active Learning

### 1.1 Il collo di bottiglia dell'etichettatura nel Deep Learning

Le reti neurali profonde (*Deep Neural Networks*) raggiungono prestazioni allo stato dell'arte nella visione artificiale, nell'elaborazione del linguaggio e nella diagnostica automatizzata, ma restano vincolate alla disponibilità di grandi volumi di dati annotati. Se raccogliere dati grezzi è oggi rapido ed economico, l'etichettatura manuale ad opera di esperti di dominio costituisce il principale collo di bottiglia economico e operativo nei sistemi reali.

L'**Active Learning** (Settles, 2010) supera questo limite interrogando iterativamente un oracolo sui soli esempi giudicati più informativi per il classificatore corrente, massimizzando la generalizzazione a parità di budget di etichettatura.

### 1.2 Formulazione del Pool-Based Batch Active Learning

Operiamo nello scenario del **Pool-Based Batch Active Learning**: dato un pool fisso di esempi non etichettati $U = \{x_1, \dots, x_N\}$ estratti da una distribuzione ignota $\mathcal{D}$ su $\mathcal{X} \times \mathcal{Y}$, con $\mathcal{Y} = \{1, \dots, K\}$:

1. **Inizializzazione (Round 0):** si estrae uniformemente un seed iniziale $S_0 \subset U$ di taglia $M$ (`nStart`), si richiedono le etichette e si addestra $\theta_1$ minimizzando la cross-entropy empirica su $S_0$.
2. **Ciclo di acquisizione (Round $t = 1, \dots, T$):** una strategia di query valuta il pool residuo $U \setminus S_{t-1}$ tramite $\theta_t$ e seleziona un intero **batch** $S_t$ di $B$ campioni (`nQuery`); acquisite le etichette, si aggiorna $S \leftarrow S \cup S_t$ e si riaddestra ottenendo $\theta_{t+1}$.
3. **Valutazione quantitativa:** oltre all'accuratezza a fine budget (`nEnd`), misuriamo l'**AULC** (*Area Under the Learning Curve*), integrale normalizzato (regola dei trapezi) della Test Accuracy tra `nStart` e `nEnd`, che premia i metodi capaci di salire più rapidamente nei primi round.

Operare a batch ($B > 1$) è necessario nel Deep Learning sia per ammortizzare il costo di riaddestramento su GPU sia per consentire l'etichettatura parallela, ma rende inefficaci le strategie miopi progettate per $B = 1$.

### 1.3 Il dilemma Incertezza vs Diversità

Le strategie classiche si polarizzano su due principi in tensione nel regime a batch:

- **Incertezza** (*Least Confidence*, *Margin*, *Entropy*): interroga i punti vicini al confine decisionale. Con $B > 1$ i $B$ campioni più incerti si ammassano nella stessa piccola regione ambigua, generando un batch altamente **ridondante**.
- **Diversità / Rappresentatività** (*CoreSet*, *k*-Means, *k*-Center): distribuisce il batch nello spazio delle rappresentazioni $z(x)$, ma ignorando la confidenza spreca etichette su regioni già risolte e degrada quando le feature iniziali (es. MLP) non sono ancora semantiche.

Nell'Active Learning reale non è neppure possibile tarare iperparametri di bilanciamento su un validation set separato senza consumare nuove etichette (Ash et al., 2020): serve un criterio ibrido intrinsecamente robusto.

### 1.4 Obiettivi del progetto e struttura delle tre estensioni

Muovendo dall'analisi teorica e ingegneristica di **BADGE** (`1906.03671v2.pdf` e codebase ufficiale), sviluppiamo e valutiamo **tre estensioni originali** rivolte ai suoi principali limiti aperti:

1. **Esperimento 1 (`cosine_badge/`) — Geometria del campionamento:** introduzione di **Weighted Cosine BADGE ($\alpha$-BADGE)** per disaccoppiare direzione angolare e norma, verificando l'ottimalità dell'esponente implicito e l'abbattimento della collinearità.
2. **Esperimento 2 (`warmstart_aug_badge/`) — Protocollo di training:** studio fattoriale **2×2 (Cold/Warm × NoAug/Aug)** su CIFAR-10 + ResNet-18 su efficienza campionaria, speedup GPU e *Loss of Plasticity*.
3. **Esperimento 3 (`dimred_cifar100_badge/`) — Riduzione dimensionale su molte classi:** test su **CIFAR-100** ($K = 100$, $\mathbb{R}^{12.800}$) tra fattorizzazione esatta, **Top-$m$** e **Matrix-Free Randomized PCA su GPU** in termini di dimensionalità intrinseca, RAM, tempi e accuratezza.

---

## 2. Il Lavoro Originale: Analisi del Paper BADGE (Ash et al., ICLR 2020)

Il lavoro di riferimento è *"Deep Batch Active Learning by Diverse, Uncertain Gradient Lower Bounds"* di Jordan T. Ash, Chicheng Zhang, Akshay Krishnamurthy, John Langford e Alekh Agarwal (**ICLR 2020**, `arXiv:1906.03671v2`). L'idea centrale dell'articolo è formulare la selezione del batch nello **spazio dei gradienti ipotetici dell'ultimo strato**, unificando in un solo vettore l'informazione sull'incertezza (magnitudine) e quella sulla diversità degli aggiornamenti (direzione).

### 2.1 Il Gradient Embedding con pseudo-etichetta ipotetica

Si consideri una rete neurale $f(x; \theta)$ per classificazione su $K$ classi con attivazione softmax finale. I parametri $\theta = (W, V)$ si scompongono nei pesi di tutti gli strati precedenti $V$, che producono la rappresentazione del penultimo strato $z(x; V) \in \mathbb{R}^d$, e nella matrice dell'ultimo strato lineare $\theta_{\text{out}} = W = (W_1^\top, \dots, W_K^\top)^\top \in \mathbb{R}^{K \times d}$. Il vettore di probabilità predetto è $p(x) = \sigma(W z(x; V))$, con $p_i = \exp(W_i \cdot z) / \sum_{j=1}^K \exp(W_j \cdot z)$.

Poiché la rete apprende per discesa del gradiente, un esempio $x$ porta molta informazione nuova se la sua etichetta genera un grande gradiente sui pesi. Non conoscendo la vera etichetta di un punto nel pool $U$, BADGE assume come **pseudo-etichetta ipotetica** (*hallucinated label*) la classe più probabile secondo il modello corrente, $\hat{y}(x) = \arg\max_{i \in [K]} p_i$, e calcola il gradiente della cross-entropy loss $\ell_{\text{CE}}(f(x;\theta), \hat{y})$ rispetto all'ultimo strato $W$. L'$i$-esimo blocco del **gradient embedding** $g_x \in \mathbb{R}^{K \cdot d}$ assume la forma chiusa (Equazione 1 del paper):

$$(g_x)_i = \frac{\partial}{\partial W_i}\,\ell_{\text{CE}}\!\big(f(x;\theta), \hat{y}\big) = \big(p_i - \mathbb{I}(\hat{y} = i)\big)\, z(x; V), \qquad i = 1, \dots, K. \tag{1}$$

Definendo il vettore dei residui $r(x) = p(x) - e_{\hat{y}} \in \mathbb{R}^K$, il vettore $g_x$ è esattamente il **prodotto di Kronecker** $g_x = r(x) \otimes z(x; V)$. Esso eredita tre proprietà fondamentali: (i) ogni blocco è un multiplo dell'embedding $z(x; V)$, catturando la geometria delle feature come in CoreSet; (ii) se il modello è molto sicuro ($p_{\hat{y}} \to 1$), allora $r(x) \to 0$ e $\|g_x\|_2 \to 0$, mentre sui punti incerti $\|g_x\|_2$ è grande; (iii) due esempi con gradienti orientati in direzioni diverse spingono i pesi in direzioni complementari.

### 2.2 Proposizione 1: il Lower Bound garantito sulla norma del gradiente

Un punto teorico cruciale dimostrato nel paper (**Proposizione 1**) garantisce che l'uso della pseudo-etichetta $\hat{y}$ fornisce una stima **conservativa** dell'incertezza: la norma di $g_x$ è un *lower bound* sulla norma del gradiente reale indotto da qualunque vera etichetta $y^*$.

> **Proposizione 1 — Gradient Norm Lower Bound (Ash et al., ICLR 2020)**
>
> Per ogni possibile etichetta $y \in \{1, \dots, K\}$, sia $g_x^y = \frac{\partial}{\partial W}\ell_{\text{CE}}(f(x;\theta), y)$. Poiché i $K$ blocchi di $g_x^y$ sono ortogonali nella concatenazione in $\mathbb{R}^{K \cdot d}$, la sua norma euclidea al quadrato vale:
>
> $$\|g_x^y\|_2^2 = \sum_{i=1}^K \big(p_i - \mathbb{I}(y = i)\big)^2 \|z(x; V)\|_2^2 = \left(\sum_{i=1}^K p_i^2 + 1 - 2p_y\right)\|z(x; V)\|_2^2.$$
>
> Poiché $\left(\sum_i p_i^2 + 1\right)$ non dipende da $y$, la quantità è **minimizzata esattamente quando $p_y$ è massimo**, ossia per $y = \hat{y} = \arg\max_y p_y$. Pertanto **$\|g_x\|_2 \le \|g_x^{y^*}\|_2$** per qualsiasi etichetta reale $y^*$: se un punto ha un gradient embedding grande già sotto la classe più probabile, produrrà un aggiornamento almeno altrettanto grande sotto la sua vera etichetta.

### 2.3 Selezione del batch: dai *k*-DPP al seeding *k*-MEANS++

Nello spazio $\{g_x\}_{x \in U \setminus S}$, lo strumento probabilistico ideale privo di iperparametri per estrarre un batch di $B$ vettori lunghi e linearmente indipendenti sarebbe un ***k*-Determinantal Point Process (*k*-DPP)** (Kulesza & Taskar, 2011), che campiona $S_t$ proporzionalmente a $\det(G_{S_t} G_{S_t}^\top)$. Per $B$ piccolo il determinante premia la lunghezza (incertezza); per $B$ grande impone l'indipendenza lineare (diversità) affinché il determinante non si annulli. Tuttavia il campionamento esatto o MCMC da un *k*-DPP è computazionalmente troppo oneroso in alta dimensionalità.

Ash et al. sostituiscono dunque il *k*-DPP con lo schema di seeding ***k*-MEANS++** (Arthur & Vassilvitskii, 2007): dopo il primo centro, ogni centro successivo è campionato proporzionalmente al quadrato della distanza euclidea dal centro già scelto più vicino:

$$P(x) = \frac{D(x)^2}{\sum_{x' \in U \setminus S} D(x')^2}, \qquad \text{con} \quad D(x) = \min_{c \in S_t} \|g_x - c\|_2. \tag{2}$$

Le Figure 1 e 2 del paper dimostrano che *k*-MEANS++ produce learning curve indistinguibili da *k*-DPP con tempi inferiori di ordini di grandezza, raggiungendo anzi un log-determinante e una norma media superiori.

> **Algoritmo 1 — BADGE: Batch Active learning by Diverse Gradient Embeddings (Ash et al., ICLR 2020)**
>
> - **Input:** Rete neurale $f(x;\theta)$, pool non etichettato $U$, campioni iniziali $M$, iterazioni $T$, batch size $B$.
> - **1.** Estrai uniformemente a caso $M$ campioni da $U$, richiedi le etichette e inizializza $S$.
> - **2.** Addestra il modello iniziale $\theta_1$ su $S$ minimizzando la cross-entropy empirica fino a convergenza (train acc $\ge 99\%$).
> - **3.** **Per** $t = 1, 2, \dots, T$:
>   - (a) per ogni $x \in U \setminus S$ calcola $\hat{y}(x) = \arg\max_i f(x;\theta_t)_i$ e $g_x = (p(x) - e_{\hat{y}}) \otimes z(x; V_t)$;
>   - (b) estrai il batch $S_t$ di taglia $B$ mediante seeding *k*-MEANS++ su $\{g_x\}$;
>   - (c) interroga l'oracolo su $S_t$ e aggiorna $S \leftarrow S \cup S_t$;
>   - (d) re-inizializza da zero i pesi e addestra $\theta_{t+1}$ su $S$.
> - **Output:** Modello finale $\theta_{T+1}$.

### 2.4 Esperimenti nel paper originale e limiti aperti

Gli autori confrontano BADGE con 6 baseline (**CORESET**, **CONF**, **MARG**, **ENTROPY**, **ALBL** e **RAND**) su 3 architetture (MLP, ResNet-18, VGG-11), 7 dataset (MNIST, SVHN, CIFAR-10 e 4 dataset tabulari OpenML #6, #155, #156, #184) e 3 batch size ($B \in \{100, 1.000, 10.000\}$), per 33 combinazioni $(D, B, A)$ e 231 esperimenti ripetuti 5 volte. Mediante una matrice di penalità a coppie basata su *t*-test bilaterali ($|t| > 2{,}776$, $p < 0{,}05$) e la CDF dell'errore normalizzato rispetto a RAND, **BADGE risulta nettamente il miglior algoritmo complessivo** con penalità media di colonna pari a **0,66** (contro MARG 1,56, CONF 3,08, ALBL 4,08, CORESET 5,93, RAND 6,01, ENTROPY 8,01).

Proprio dall'analisi critica del paper emergono però **tre questioni aperte** che motivano i nostri tre esperimenti:

1. **Accoppiamento implicito norma/angolo:** $\|g_x - c\|_2^2$ fonde incertezza e diversità senza verificare se l'esponente quadratico sia ottimo né impedire la collinearità (→ *Sezione 4*).
2. **Protocollo puramente accademico:** a pag. 7 gli autori dichiarano esplicitamente di disabilitare sia il *warm-starting* sia ogni forma di *data augmentation*; resta da quantificare l'effetto del passaggio a un training moderno applicativo (→ *Sezione 5*).
3. **Scalabilità a poche classi:** tutti i test vision del paper usano $K = 10$ classi; al crescere di $K$ (es. CIFAR-100, $K = 100$), la dimensione $K \cdot d$ esplode in memoria e complessità (→ *Sezione 6*).

---

## 3. Architettura Software, Reti Neurali e Workflow Sperimentale

### 3.1 Audit della repository originale e principio Zero-Touch

Un'ispezione approfondita della repository ufficiale `badge` (che include anche BAIT di NeurIPS 2021 e la fattorizzazione di Kronecker di Zhang et al., 2023) su ambiente moderno (Kaggle Python 3.13 / PyTorch 2.x) ha rivelato diverse criticità bloccanti: (i) import di librerie obsolete e mai usate (`torchfile`, simboli interni rimossi di `sklearn`) in `query_strategies/badge_sampling.py` e `bait_sampling.py`; (ii) bug di `Strategy.get_embedding` su `VGG16` e `linMod` (accesso hardcoded a `self.clf.linear.out_features`); (iii) bug `x.numpy()` in `DataHandler1` su FashionMNIST; (iv) reset pesi incompleto senza `BatchNorm2d` e chiamate `.cuda()` hardcoded; (v) ricostruzione di `scipy.stats.rv_discrete` a ogni step in *k*-means++ e decodifica PIL ripetuta a ogni epoca/query; (vi) assenza del modulo `param_utils.py` in `scripts/agg_results.py`.

Per mantenere inalterata la repository originale come riferimento invariante, abbiamo seguito rigorosamente il principio **Zero-Touch**: nessun file originale è stato modificato. Tutto il nostro software vive nelle tre cartelle sperimentali isolate (`cosine_badge/`, `warmstart_aug_badge/`, `dimred_cifar100_badge/`) appoggiate sul pacchetto condiviso **`badge_common/`** (~930 LOC totali), frutto di un refactoring mirato che ha eliminato **1.428 righe duplicate** tra le cartelle fissando in un solo punto tutte le incoerenze.

### 3.2 Il pacchetto `badge_common/` e il flusso di esecuzione

Ogni esperimento segue un flusso software uniforme orchestrato dai quattro moduli di `badge_common/`:

- **`base_strategy.py` (`UnifiedBadgeBase`):** carica la classe `Strategy` originale direttamente da `query_strategies/strategy.py` tramite `importlib.util` (evitando `query_strategies/__init__.py` e `torchfile`); implementa `full_weight_reset()` (reset completo di `Conv2d`, `Linear` e `BatchNorm1d/2d/3d`); gestisce `train_round()` sia in modalità `cold` sia `warm` (Adam con gradient clamping $[-0{,}1, +0{,}1]$, `patience` e soglia minima `patience_min_acc` configurabile: 0,90 in Exp 1, 0,85 in Exp 2, 0,75 in Exp 3); espone `_extract_unlabeled_factors()` e `_compute_batch_stats()` per la diagnostica interna di ogni batch.
- **`kmeans_pp.py`:** implementa in forma vettorizzata e in-place i motori `kmeanspp_kronecker`, `kmeanspp_cosine` e `kmeanspp_dense`, lavorando direttamente su `min_dist_sq` e sfruttando la fattorizzazione esatta di Kronecker (Zhang et al., 2023):

$$\|g_i - g_j\|_2^2 = \|r_i\|_2^2 \|z_i\|_2^2 + \|r_j\|_2^2 \|z_j\|_2^2 - 2\,(r_i^\top r_j)(z_i^\top z_j), \tag{3}$$

che riduce il costo di ogni iterazione di *k*-MEANS++ da $O(m \cdot K \cdot d)$ a $O(m \cdot (K + d))$ senza mai allocare la matrice $m \times (K \cdot d)$.

- **`data_models.py`:** carica MNIST, FashionMNIST, SVHN, CIFAR-10 e CIFAR-100 direttamente da `torchvision.datasets` senza warning; pre-calcola **sempre** in RAM i tensori normalizzati `X_tr_eval` e `X_te_eval` (accelerando di ~15–20× l'estrazione embedding e il test anche quando `aug=1` è attivo nel training); applica **seed accoppiati** (`1000 + rep`).
- **`analysis_utils.py`:** aggrega i `metrics.csv`, calcola AULC e errore standard SE, genera grafici PDF vettoriali + PNG a 160 dpi e confeziona lo `.zip` scaricabile (senza importare PyTorch, per girare istantaneamente su CPU).

### 3.3 Reti neurali e pipeline parallela 2× Tesla T4 su Kaggle

Tutte le reti del progetto espongono l'interfaccia `forward(x) -> (logits, emb)` e `get_embedding_dim() -> d`. La Tabella 3.1 riassume le architetture presenti nel codice e motiva la scelta del modello per ciascun esperimento.

**Tabella 3.1** — *Confronto delle architetture neurali nella repository (parametri calcolati per $K = 10$; su CIFAR-100 ResNet-18 aggiunge 11.610 parametri sul solo strato lineare finale).*

| Modello | CLI | Input | Parametri | embDim ($d$) | $K \cdot d$ ($K=10$) | BatchNorm | Ruolo negli Esperimenti |
| :--- | :---: | :--- | ---: | ---: | ---: | :---: | :--- |
| **mlpMod** | `mlp` | Flatten 28×28 | 101.760 | 128 | 1.280 | No | **Exp 1 (FashionMNIST):** rapidissimo, privo di BN, ideale per sweep su 6 $\alpha$ × 2 batch size. |
| **ResNet18 (CIFAR-slim)** | `resnet` | RGB 3×32×32 | **701.466** | **128** | **1.280** | Sì (20) | **Exp 2 (CIFAR-10) & Exp 3 (CIFAR-100):** canali `[16, 32, 64, 128]`, 16× più leggera della ResNet-18 standard ($d=512$). |
| **VGG16 (CIFAR-BN)** | `vgg` | RGB 3×32×32 | 14.728.266 | 512 | 5.120 | Sì (13) | Benchmark pesante (21× parametri di ResNet-18, 4× dimensione gradienti; bug `classifier` risolto). |
| **linMod** | `lin` | Flatten | 7.850 / 30.730 | 784 / 3.072 | 7.840 / 30.720 | No | Modello lineare convesso di controllo; su RGB ha `embDim=3072` statico. |

Va sottolineato che la `ResNet18` di `resnet.py` è la variante **CIFAR-slim** (convoluzione iniziale 3×3 stride 1 e canali `[16, 32, 64, 128]`, ~701k parametri, **$d = 128$**) invece della ResNet-18 standard per ImageNet (canali `[64, 128, 256, 512]`, ~11,2M parametri, $d = 512$): per questo motivo su CIFAR-100 il gradient embedding vive in $100 \times 128 = \mathbf{12.800}$ dimensioni. Tutte le run sono state eseguite su **Kaggle (2× Tesla T4)** con uno scheduler parallelo a 2 processi (`CUDA_VISIBLE_DEVICES=0/1`), dataset in `/tmp/badge_data` e salvataggio incrementale (`flush()`) di `metrics.csv`, `config.json` e artefatti diagnostici in `/kaggle/working/*_results/`.

### 3.4 Protocollo di valutazione, seed accoppiati e metriche diagnostiche

Per garantire confronti scientificamente equi anche con budget GPU limitato (`REPS = 2` repliche per configurazione), ogni runner in `badge_common/data_models.py` applica **seed accoppiati (*paired seeds*)**: a parità di indice di replica `rep`, il seme deterministico `seed = 1000 + rep` fissa identicamente i `nStart` punti estratti al Round 0 e l'inizializzazione iniziale della rete neurale per tutte le varianti confrontate. Oltre alle metriche predittive globali, `UnifiedBadgeBase` registra a ogni round le metriche diagnostiche interne in Tabella 3.2.

**Tabella 3.2** — *Principali metriche diagnostiche interne registrate a ogni round in `metrics.csv` dalla classe condivisa `UnifiedBadgeBase`.*

| Metrica | Definizione Operativa | Interpretazione Scientifica |
| :--- | :--- | :--- |
| **`AULC`** | Integrale normalizzato (trapezi) della Test Accuracy tra `nStart` e `nEnd`. | Sintetizza l'efficienza lungo l'intera learning curve, premiando i guadagni nei primi round. |
| **`u_gain`** | Rapporto tra la norma media $\|g_x\|_2$ del batch scelto e quella media dell'intero pool. | Misura l'effettiva selettività verso campioni ad alta incertezza (1× = scelta casuale). |
| **`mean_cos_dist` / `max_nb_cos_sim`** | Distanza coseno media tra coppie nel batch e max similarità col vicino più prossimo. | Quantificano la diversità angolare media e la ridondanza locale (punti quasi-collineari $\cos\theta > 0{,}9$). |
| **`batch_class_balance`** | Entropia normalizzata $[0, 1]$ della distribuzione delle classi reali nel batch selezionato. | Indica l'equilibrio della copertura fra classi (1,0 = batch perfettamente uniforme su tutte le $K$ classi). |
| **`query_error_rate`** | Frazione di campioni del batch scelto che il modello classificava in modo errato prima del retrain. | Verifica se BADGE scova davvero gli errori del modello (tipicamente 1,5×–3× l'errore medio sul test set). |
| **`spearman_dist_corr` / `pca_var`** | Correlazione di Spearman delle distanze approssimate vs esatte e varianza spiegata PCA. | Valutano la fedeltà geometrica delle proiezioni (`Top-m` e `Matrix-Free PCA`) nello spazio $\mathbb{R}^{12.800}$. |

---

## 4. Esperimento 1: Distanza Euclidea vs Weighted Cosine BADGE ($\alpha$-BADGE)

### 4.1 Motivazione teorica e formulazione matematica

Sviluppando il quadrato della distanza euclidea di BADGE originale nel seeding *k*-MEANS++,

$$\|g_x - c\|_2^2 = \|g_x\|_2^2 + \|c\|_2^2 - 2\,\|g_x\|_2 \|c\|_2 \cos(g_x, c), \tag{4}$$

si osserva che la distanza euclidea mescola implicitamente l'intensità dell'incertezza ($\|g_x\|_2$) e la direzione dell'aggiornamento ($\cos(g_x, c)$). In particolare, due gradienti perfettamente **collineari** ($\cos(g_x, c) = 1$, quindi direzionalmente ridondanti) ma con norme diverse mantengono distanza $(\|g_x\|_2 - \|c\|_2)^2 > 0$ e possono essere scelti entrambi nello stesso batch; inoltre il termine $\|c\|_2^2$ introduce un bias legato alla norma dei centri già estratti.

In `cosine_badge/samplers.py` abbiamo quindi implementato **`CosineBadgeSampling` ($\alpha$-BADGE)** a fianco della baseline strumentata `EuclideanBadgeInstrumented`. La nostra variante disaccoppia esplicitamente angolo e norma tramite un esponente $\alpha \ge 0$, campionando proporzionalmente a:

$$w_\alpha(x) = \min_{c \in S} \big(1 - \cos(g_x, c)\big) \cdot \|g_x\|_2^\alpha, \qquad \text{con} \quad \cos(g_i, g_j) = (\hat{p}_i^\top \hat{p}_j)(\hat{z}_i^\top \hat{z}_j). \tag{5}$$

La fattorizzazione di Kronecker si estende in modo esatto anche al prodotto coseno (preservando la complessità $O(n \cdot m \cdot (K + d))$), mentre la normalizzazione preventiva delle norme per $\max_j \|g_j\|_2$ previene overflow/underflow per grandi $\alpha$ lasciando immutata la distribuzione $w_\alpha / \sum w_\alpha$. Per **$\alpha = 0$** si ottiene pura diversità direzionale (*spherical k-means++*); per **$\alpha \in \{1, 2\}$** si bilanciano incertezza e diversità annullando esattamente ogni punto collineare ($1 - \cos = 0$); per **$\alpha \in \{4, 8\}$** prevale l'incertezza estrema.

### 4.2 Setup sperimentale e risultati quantitativi su FashionMNIST

La campagna sistematica di ablation è stata condotta su **FashionMNIST** + **`MLP` (`nEmb=128`)** con `nStart=100`, `nEnd=2.600`, `lr=1e-3`, `aug=0`, `max_epochs=300`, `patience=50`, `first_center='prob'`, confrontando `BADGE_Euclidean` con 6 valori di $\alpha \in \{0, 0.5, 1, 2, 4, 8\}$ sia in regime di **batch piccolo (`nQuery = 100`, 25 round)** sia di **batch grande (`nQuery = 500`, 5 round)**, su `REPS = 2` repliche accoppiate (28 job complessivi). Le Tabelle 4.1 e 4.2 riportano integralmente le metriche esatte da `summary_table.csv`.

**Tabella 4.1** — *Risultati Esperimento 1 su FashionMNIST + MLP con batch piccolo (`nQuery = 100`, 25 round, budget finale 2.600 etichette, media su 2 repliche accoppiate).*

| Variante | Acc Fin. | Δ Acc | F1 Fin. | AULC | Δ AULC | Cos Dist (↑) | Max Sim (↓) | `u_gain` | Cls Bal. | Query (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BADGE_Euclidean** | 85,09% | 0,00 pp | 0,8497 | 0,8227 | 0,00 pp | 1,0019 | 0,8281 | 5,23× | 0,9320 | 10,66 |
| Cosine ($\alpha=0$) | 83,60% | −1,49 pp | 0,8353 | 0,8082 | −1,45 pp | 0,9920 | 0,8480 | 1,12× | **0,9698** | 10,80 |
| Cosine ($\alpha=0.5$) | 84,86% | −0,23 pp | 0,8479 | 0,8184 | −0,43 pp | 1,0006 | 0,8178 | 2,75× | 0,9431 | 10,77 |
| Cosine ($\alpha=1$) | 85,48% | +0,39 pp | 0,8546 | 0,8255 | +0,28 pp | 1,0029 | 0,8069 | 4,07× | 0,9330 | 11,13 |
| **Cosine ($\alpha=2$)** | **85,55%** | **+0,46 pp** | **0,8558** | **0,8258** | **+0,31 pp** | 1,0033 | **0,8021** | 5,33× | 0,9299 | 10,85 |
| Cosine ($\alpha=4$) | 85,33% | +0,24 pp | 0,8532 | 0,8191 | −0,36 pp | 1,0033 | 0,8038 | 6,80× | 0,9295 | 11,02 |
| Cosine ($\alpha=8$) | 84,83% | −0,26 pp | 0,8474 | 0,8062 | −1,65 pp | **1,0036** | 0,8091 | **8,24×** | 0,9328 | 10,65 |

**Tabella 4.2** — *Risultati Esperimento 1 su FashionMNIST + MLP con batch grande (`nQuery = 500`, 5 round, budget finale 2.600 etichette, media su 2 repliche accoppiate).*

| Variante | Acc Fin. | Δ Acc | F1 Fin. | AULC | Δ AULC | Cos Dist (↑) | Max Sim (↓) | `u_gain` | Cls Bal. | Query (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BADGE_Euclidean** | **85,03%** | 0,00 pp | **0,8495** | 0,8131 | 0,00 pp | 0,9999 | 0,9112 | 4,27× | 0,9375 | 14,64 |
| Cosine ($\alpha=0$) | 83,16% | −1,87 pp | 0,8316 | 0,8010 | −1,21 pp | 0,9905 | 0,9234 | 1,14× | **0,9775** | 14,56 |
| Cosine ($\alpha=0.5$) | 84,34% | −0,69 pp | 0,8422 | 0,8087 | −0,44 pp | 0,9976 | 0,9077 | 2,44× | 0,9511 | 14,35 |
| Cosine ($\alpha=1$) | 84,61% | −0,42 pp | 0,8445 | 0,8134 | +0,03 pp | 0,9991 | 0,9045 | 3,45× | 0,9400 | 14,27 |
| **Cosine ($\alpha=2$)** | 84,88% | −0,15 pp | 0,8480 | **0,8155** | **+0,24 pp** | 0,9999 | 0,9009 | 4,60× | 0,9307 | 14,17 |
| Cosine ($\alpha=4$) | 84,78% | −0,25 pp | 0,8475 | 0,8102 | −0,29 pp | 0,9999 | **0,8953** | 5,60× | 0,9340 | 14,87 |
| Cosine ($\alpha=8$) | 84,44% | −0,59 pp | 0,8432 | 0,8007 | −1,24 pp | 0,9993 | 0,9089 | **7,03×** | 0,9391 | 13,94 |

### 4.3 Analisi delle evidenze sperimentali

![Frontiera di Pareto q=100](relazione_figures/exp1_fig1_pareto_q100.png)
![Frontiera di Pareto q=500](relazione_figures/exp1_fig2_pareto_q500.png)
*Figura 4.1 — Frontiere 2D Incertezza (`u_gain`) vs Diversità Angolare (`mean_cos_dist`) su FashionMNIST + MLP per `nQuery = 100` (sopra) e `nQuery = 500` (sotto). In entrambi i regimi `Cosine (α=2)` domina in senso di Pareto `BADGE Base` (stella rossa).*

#### 1. La curva a campana su $\alpha$, l'ottimo globale in $\alpha = 2$ e il dominio di Pareto

Le **Figure 4.1 e 4.2** restituiscono un verdetto teorico ed empirico cristallino: tanto per `nQuery = 100` quanto per `nQuery = 500`, sia l'AULC sia la Test Accuracy finale disegnano una **curva a campana (*inverted-U*) netta e coerente**, il cui picco cade esattamente in **$\alpha = 2$** (con $\alpha = 1$ subito dietro). Entrambi gli estremi risultano nettamente subottimali: senza incertezza ($\alpha = 0$) l'AULC cala di −1,45 pp (`q=100`) e −1,21 pp (`q=500`); con incertezza eccessiva ($\alpha = 8$) l'AULC crolla persino di più (−1,65 pp e −1,24 pp).

Il fatto che l'ottimo cada proprio in $\alpha = 2$ ha una profonda spiegazione matematica: nella distanza euclidea di BADGE (Eq. 4), la norma $\|g_x\|_2$ entra al quadrato, dimostrando che l'esponente implicito del paper era già prossimo all'ottimo empirico. Tuttavia, separando l'angolo con $(1 - \cos(g_x, c)) \cdot \|g_x\|_2^2$ si elimina il termine spurio $\|c\|_2^2$ e si annullano i punti collineari: di conseguenza **`Cosine (α=2)` domina in senso di Pareto `BADGE Base`** (su `q=100` è contemporaneamente più incerto, 5,33× vs 5,23×, e più diverso angolarmente, 1,0033 vs 1,0019) e lo supera in AULC in entrambi i regimi (**+0,31 pp** su `q=100`, **+0,24 pp** su `q=500`) oltre che in accuracy finale (**85,55%**, +0,46 pp) e Macro-F1 (+0,61 pp) su `q=100`.

![Curva di ablation su alpha](relazione_figures/exp1_fig5_alpha_ablation.png)
*Figura 4.2 — Curva di ablation su $\alpha$ (FashionMNIST + MLP): AULC media (sinistra) e Test Accuracy finale (destra) per `nQuery = 100` (blu) e `nQuery = 500` (grigio) rispetto alle baseline tratteggiate di BADGE Euclideo.*

#### 2. Taglio della ridondanza collineare e il paradosso geometrico di $\alpha = 0$

La **Figura 4.3** quantifica la ridondanza direzionale interna ai batch per `nQuery = 100`: in `BADGE Base (Euclidea)` ben il **~41%** dei punti scelti ha un vicino nel batch quasi-collineare ($\cos\theta > 0{,}9$, con `max_nb_cos_sim = 0,8281`). Con `Cosine (α=2)` questa quota crolla al **~31%** (**−25% relativo**, oltre 10 pp in meno!) e `max_nb_cos_sim` scende al minimo assoluto di **0,8021** (su `q=500` scende da 0,9112 a 0,9009 in $\alpha=2$ e 0,8953 in $\alpha=4$).

![Analisi geometrica del batch](relazione_figures/exp1_fig3_collinearity_q100.png)
*Figura 4.3 — Analisi geometrica del batch (`FashionMNIST, mlp, nQuery=100`): massima similarità coseno col vicino, % punti quasi-collineari $\cos\theta > 0{,}9$, bilanciamento classi e Query Error Rate pre-retraining.*

Colpisce l'apparente paradosso di **`Cosine (α=0)`**: pur ottimizzando solo la distanza coseno, registra la diversità media più bassa (0,9920) e la collinearità più alta di tutte (~42% su `q=100`, ~75% su `q=500`). Il motivo è geometrico: ignorando $\|g_x\|_2$, $\alpha=0$ attribuisce peso pieno ai punti "facili" nel cuore delle classi, come confermano `u_gain = 1,12×` e il crollo del **Query Error Rate al ~23%** (3 campioni su 4 erano già classificati bene!). Due punti sicuri della stessa classe attivano quasi un solo blocco di $r(x)$ e possiedono feature post-ReLU $z(x) \ge 0$ molto allineate, generando coseni alti; al contrario, i punti incerti scelti da $\alpha \in \{1, 2, 4\}$ dividono la probabilità tra più classi generando componenti di segno opposto e persino coseni negativi (`mean_cos_dist > 1,000`). Per la stessa ragione $\alpha=0$ ottiene il `class_balance` più alto (0,9698): campiona uniformemente anche classi già facili invece di concentrare il budget sulle classi ambigue di FashionMNIST.

#### 3. Instabilità da outlier per $\alpha = 8$, confronto batch size e zero overhead

![Learning curves q=100](relazione_figures/exp1_fig4a_lc_q100.png)
*Figura 4.4 — Learning Curves su FashionMNIST + MLP con `nQuery = 100` (25 round): Test Accuracy, Macro-F1 e Test Cross-Entropy Loss.*

![Learning curves q=500](relazione_figures/exp1_fig4b_lc_q500.png)
*Figura 4.5 — Learning Curves su FashionMNIST + MLP con `nQuery = 500` (5 round).*

All'estremo opposto, **`Cosine (α=8)`** raggiunge il massimo `u_gain` (8,24×) e il massimo Query Error Rate (~57,5%), ma subisce la peggiore AULC (−1,65 pp) e un netto **innalzamento della Test Loss** visibile nelle **Figure 4.4 e 4.5** (~0,72–0,80 vs ~0,62–0,65 di $\alpha=2$): la potenza ottava seleziona quasi deterministicamente outlier patologici che degradano la calibrazione e fanno risalire la collinearità (~31% → ~39%). Confrontando i due batch size, `nQuery = 100` batte `nQuery = 500` di ~1,0 pp di AULC (25 aggiornamenti adattivi contro 5), confermando tuttavia in entrambi i regimi l'ottimo in $\alpha=2$. Infine, la **Figura 4.6** dimostra che i tempi di query di tutte le varianti Cosine sono sovrapponibili a BADGE Euclideo (10,85 s vs 10,66 s su `q=100`; 14,17 s vs 14,64 s su `q=500`): **il vantaggio di $\alpha = 2$ è a costo computazionale zero**.

![Tempi di query per round q=100](relazione_figures/exp1_fig6_query_times_q100.png)
*Figura 4.6 — Tempo medio di query per round (`FashionMNIST, mlp, nQuery=100`). Nessuna variante introduce overhead rispetto a BADGE Euclideo (~10,6–11,1 s/round).*

---

## 5. Esperimento 2: Warm-Starting e Data Augmentation su BADGE (2×2)

### 5.1 Motivazione applicativa e fenomeno della *Loss of Plasticity*

Nel paper ICLR 2020 gli autori impongono il riaddestramento integrale da zero a ogni round (*cold-starting*) e disabilitano ogni trasformazione di *data augmentation* per isolare il contributo puro dell'acquisizione. In un contesto applicativo reale, invece, la data augmentation è lo standard imprescindibile della Computer Vision e riutilizzare i pesi del round precedente (*warm-starting* / fine-tuning) è la scelta naturale per ridurre i costi GPU. Tuttavia, Ash & Adams (NeurIPS 2020) hanno mostrato che il warm-starting può innescare una **perdita di plasticità (*Loss of Plasticity*)**: una rete che converge su un piccolo dataset iniziale può cristallizzare le proprie feature in un minimo locale povero, generalizzando peggio di una rete riaddestrata da zero man mano che arrivano nuovi dati.

Nell'Esperimento 2 (`warmstart_aug_badge/`) abbiamo quindi studiato **esclusivamente su BADGE** l'intera matrice fattoriale **2×2** — `BADGE_Cold_NoAug` (baseline paper), `BADGE_Warm_NoAug` (solo fine-tuning), `BADGE_Cold_Aug` (solo data augmentation) e `BADGE_Warm_Aug` (applicativo completo) — su **CIFAR-10** con **`ResNet18`** (CIFAR-slim).

### 5.2 Protocollo sperimentale e riepilogo quantitativo

A seguito della diagnosi preliminare sull'instabilità dei 20 layer `BatchNorm2d` con pool iniziali troppo piccoli (`nStart = 100 < batch_size = 128`), tutti e 4 i regimi sono stati avviati con **`nStart = 1.000`** (8 batch/epoca), **`nQuery = 1.000`**, **`nEnd = 10.000`** (9 round, dal 2% al 20% di CIFAR-10), `lr = 1e-3`, `warm_lr_factor = 0.5` (LR dimezzato a `5e-4` nei round $\ge 1$ di fine-tuning), `max_epochs_cold = 120`, `min_epochs_warm = 20`, `max_epochs_warm = 60`, `patience = 25` (`patience_min_acc = 0.85`), augmentation standard `RandomCrop(32, padding=4) + RandomHorizontalFlip()` e `REPS = 2` repliche accoppiate (8 job totali). La Tabella 5.1 riassume l'esito complessivo.

**Tabella 5.1** — *Confronto quantitativo dei 4 regimi su CIFAR-10 + ResNet-18 a fine budget (10.000 etichette = 20%). Accuratezze finali esatte dalla somma delle diagonali delle 4 Confusion Matrix (10.000 immagini di test).*

| Regime | Reset | Aug | Acc Fin. | Δ Acc | AULC | Δ AULC | Loss | Tr−Te | Epoche | Tempo | Speedup |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Cold_NoAug** (Base) | Sì | No | **62,60%** | 0,00 pp | ~0,502 | 0,0 pp | ~1,73 | ~0,36 | ~190 | ~4,1 min | 1,0× |
| **Warm_NoAug** | No | No | **51,16%** | **−11,44 pp** | ~0,432 | **−7,0 pp** | ~2,67 | ~0,48 | ~200 | ~4,3 min | 1,0× |
| **Cold_Aug** | Sì | Sì | **81,53%** | **+18,93 pp** | **~0,722** | **+22,0 pp** | **~0,91** | **~0,14** | ~1.200 | ~61,3 min | 1,0× |
| **Warm_Aug** (Applic.) | No | Sì | **74,84%** | **+12,24 pp** | **~0,648** | **+14,6 pp** | ~1,54 | ~0,23 | ~650 | **~30,8 min** | **2,0×** |

### 5.3 Discussione dei risultati scientifici

![Learning curves 4 regimi CIFAR-10](relazione_figures/exp2_fig1_learning_curves.png)
*Figura 5.1 — Learning Curves dei 4 regimi su CIFAR-10 + ResNet-18 (`nQuery = 1.000`): Test Accuracy, Macro-F1 e Test Cross-Entropy Loss.*

#### 1. Efficienza campionaria della Data Augmentation (>70% di etichette risparmiate)

La **Figura 5.1** mostra l'impatto radicale della data augmentation: usando solo 10.000 immagini etichettate (il 20% di CIFAR-10) su una mini-ResNet18 da 701k parametri, `Cold_Aug` porta l'accuratezza dal **62,60%** all'**81,53%** (**+18,93 pp**, e **+22,0 pp** di AULC). Ancor più significativo è il risparmio di annotazione: la soglia finale del protocollo accademico base (62,60% a 10.000 etichette) viene superata da `Cold_Aug` già intorno a **~2.300 etichette** (**risparmio del ~77% del budget**) e da `Warm_Aug` già a **~3.000 etichette** (risparmio del 70%).

#### 2. Dimostrazione della *Loss of Plasticity* e ruolo "curativo" della Data Augmentation

Il pannello destro della **Figura 5.2** (*Warm-Start Gap: Cold − Warm*) isola esattamente la perdita di plasticità:

- **Senza Augmentation (curva rossa, `Cold_NoAug − Warm_NoAug`):** il warm-starting puro è distruttivo. La penalità diverge fino a **+11,44 pp** (62,60% vs 51,16%), mentre la Test Cross-Entropy Loss di `Warm_NoAug` (Figura 5.1 destra) **peggiora fino a ~2,67** — peggio del tiro a caso uniforme ($\ln 10 \approx 2{,}30$)! Nove round di fine-tuning sullo stesso insieme fisso gonfiano la norma dei pesi e rendono la rete patologicamente sovraconfidente quando sbaglia.
- **Con Augmentation (curva verde, `Cold_Aug − Warm_Aug`):** dopo un picco iniziale di ~9,8 pp a 3.000 etichette (effetto del LR dimezzato e delle 60 epoche max contro 120), **il trend si inverte**: da 3.000 a 10.000 etichette il gap **scende costantemente round dopo round** fino a **6,69 pp** (−42% rispetto a `NoAug`). Le trasformazioni stocastiche mantengono attivi i gradienti anche sulle vecchie immagini $S_{t-1}$, contrastando il congelamento dei pesi.

![Delta e Warm-Start Gap](relazione_figures/exp2_fig2_delta_plasticity.png)
*Figura 5.2 — Differenza per round, variazioni globali di AULC/Final Acc rispetto a `Cold_NoAug` e Warm-Start Gap (`Cold − Warm`).*

#### 3. Speedup computazionale reale e frontiera applicativa Tempo vs AULC

La **Figura 5.3** quantifica il costo computazionale effettivo. Senza augmentation, `Cold_NoAug` memorizza i pixel e raggiunge il 99% di training accuracy in ~18–20 epoche/round (~190 epoche totali, ~4,1 min); poiché `Warm_NoAug` impone `min_epochs_warm = 20` (~200 epoche, ~4,3 min), lo speedup è appena **1,0×** a fronte di un crollo di −11,44 pp: scelta del tutto perdente. Con **Data Augmentation**, invece, `Cold_Aug` richiede ~1.200 epoche cumulative (~61,3 min), mentre `Warm_Aug` si ferma a ~650 epoche (~30,8 min), dimezzando esattamente il costo GPU (**speedup 2,0×**) e guadagnando comunque **+12,24 pp di accuracy e +14,6 pp di AULC** rispetto al BADGE base del paper.

![Speedup e frontiera Tempo vs AULC](relazione_figures/exp2_fig3_speedup_tradeoff.png)
*Figura 5.3 — Epoche cumulative, costo totale di training in minuti con speedup annotato e frontiera applicativa Tempo Totale vs AULC.*

#### 4. Dinamica interna di BADGE e analisi per classe

La **Figura 5.4** mette in luce un fenomeno non ovvio: con Data Augmentation, il gap `Train − Test` crolla da ~0,36–0,48 a ~0,14–0,23 e l'**Entropia di Shannon** dei punti scelti da BADGE è nettamente **più bassa** (~0,94 → 0,77 contro ~1,40 → 0,94), ma la **Norma L2 media dei gradient embeddings selezionati $\|g_x\|_2$ è molto PIÙ ALTA** (~7,7–8,9 vs ~6,6–7,4)! Un'entropia di $\sim 1{,}4 \approx \ln(4)$ in `NoAug` riflette confusione dispersa su 4–5 classi, mentre $\sim 0{,}75 \approx \ln(2)$ in `Aug` indica un **conflitto netto tra 2 sole classi semanticamente simili** (es. gatto 52% vs cane 45%), in cui $\|r(x)\|_2 \approx 0{,}71$ si moltiplica per feature $z(x)$ più intense e strutturate. Anche a fine budget di `Cold_Aug` (errore sul test set ormai 18,5%), il **Query Error Rate** sui 1.000 campioni scelti resta al **~56,5%** (oltre **3×** il tasso d'errore medio del modello!).

![Dinamica interna di BADGE nei 4 regimi](relazione_figures/exp2_fig4_internal_dynamics.png)
*Figura 5.4 — Dinamica interna di BADGE nei 4 regimi: Gap di overfitting, Norma media $\|g_x\|_2$ dei punti scelti, Entropia di Shannon e Query Error Rate.*

![Matrici di confusione dei 4 regimi](relazione_figures/exp2_fig5_confusion_matrices.png)
*Figura 5.5 — Griglia delle 4 Matrici di Confusione finali (10.000 immagini di test, 1.000 per classe).*

**Tabella 5.2** — *Accuratezza per classe (%) su CIFAR-10 a 10.000 etichette estratta dalle diagonali delle 4 Confusion Matrix.*

| Regime | 0:Aereo | 1:Auto | 2:Ucc. | 3:Gatto | 4:Cervo | 5:Cane | 6:Rana | 7:Cav. | 8:Nave | 9:Cam. | Media |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Cold_NoAug** | 66,0 | 75,2 | 48,6 | 53,0 | 56,4 | 50,8 | 69,6 | 56,5 | 76,6 | 73,3 | **62,60%** |
| **Warm_NoAug** | 59,5 | 62,2 | 42,0 | 33,6 | 41,4 | 40,4 | 54,5 | 53,4 | 65,2 | 59,4 | **51,16%** |
| **Cold_Aug** | **83,0** | **92,6** | **78,4** | **71,8** | **73,6** | 68,2 | **83,9** | **85,0** | **92,0** | **86,8** | **81,53%** |
| **Warm_Aug** | 72,4 | 88,2 | 64,0 | 60,4 | 73,0 | **68,4** | 77,1 | 77,0 | 81,7 | 86,2 | **74,84%** |

#### 5. Analisi diagnostica per classe e lezione metodologica su `BatchNorm2d`

La Tabella 5.2 chiarisce la struttura fine degli errori: con `Cold_Aug` i veicoli sfiorano o superano il 90% (*auto* 92,6%, *nave* 92,0%, *camion* 86,8%), mentre la confusione residua si concentra sullo scambio *gatto ↔ cane*. Confrontando `Warm_Aug` con `Cold_Aug`, su classi con pattern rigidi (*camion* 86,2% vs 86,8%, *cervo* 73,0% vs 73,6%, *cane* 68,4% vs 68,2%) il fine-tuning eguaglia già il cold-start; il divario residuo resta concentrato sulle 3 classi ad alta variabilità di posa/sfondo (*uccello* −14,4 pp, *gatto* −11,4 pp, *aereo* −10,6 pp).

Inoltre, i test preliminari con `nStart = 100 < batch_size = 128` hanno evidenziato una **lezione metodologica fondamentale**: con un solo mini-batch per epoca al Round 0, le statistiche mobili dei 20 layer `BatchNorm2d` collassavano al ~10% bloccando l'intera curva (~42% finale). Portare `nStart = 1.000` (8 mini-batch/epoca) + data augmentation ha sbloccato i filtri fino all'**81,53%**: garantire `nStart >> batch_size` è un prerequisito critico con reti dotate di Batch Normalization.

---

## 6. Esperimento 3: Riduzione Dimensionale del Gradient Embedding su CIFAR-100

### 6.1 Il problema della scalabilità in $\mathbb{R}^{12.800}$ e metodologie confrontate

Passando a **CIFAR-100 ($K = 100$ classi)** con ResNet-18 CIFAR-slim ($d = 128$), ogni gradient embedding $g_x$ raggiunge **$D = K \cdot d = 12.800$ dimensioni**. Nell'implementazione esplicita originale del 2020 (`BADGE_Naive_2020`), la matrice $G \in \mathbb{R}^{48.000 \times 12.800}$ occupa **2.344 MB (~2,34 GB)** in `float32` per un solo round e richiede ~290 s su CPU per `nQuery = 2.000`. L'Esperimento 3 (`dimred_cifar100_badge/`) confronta 6 configurazioni (+ `BADGE_Naive_2020` nel micro-benchmark):

1. **`ExactBadgeSampler` (`BADGE_Exact`, 12.800 dim):** baseline esatta fattorizzata via Kronecker (Eq. 3, 84 MB in RAM).
2. **`TopMBadgeSampler` (`Top-1`, `Top-5`, `Top-10`):** tronca $g_x$ ai soli blocchi delle $m$ classi più probabili (`np.argpartition` in $O(m \cdot K)$), azzerando le altre $K - m$ classi ma **conservando gli indici originali** per preservare l'ortogonalità tra classi disgiunte (dimensioni attive: 128, 640, 1.280 — compressioni 100×, 20×, 10×).
3. **`PCABadgeSampler` (`PCA p=64`, `PCA p=256`):** comprime globalmente $\mathbb{R}^{12.800} \to \mathbb{R}^p$ (compressione **200×** o **50×**) a ogni round tramite **Matrix-Free Randomized PCA su GPU**, seguita da `kmeanspp_dense`.

### 6.2 L'algoritmo di Matrix-Free Randomized PCA su GPU

La nostra funzione `_matrix_free_randomized_pca` adatta la **Randomized SVD** di Halko–Martinsson–Tropp (2011) alla struttura di Kronecker di $G = (P_i \otimes Z_i)$, girando interamente su GPU in **~0,4–0,5 s** con picco di soli ~90 MB di VRAM:

1. **Media e varianza totale esatte senza costruire $G$:** $\mu = \frac{1}{m} P^\top Z \in \mathbb{R}^{100 \times 128}$ (50 KB) e $\|G - \mathbf{1}\mu^\top\|_F^2 = \sum_i \|P_i\|_2^2 \|Z_i\|_2^2 - m\|\mu\|_F^2$.
2. **Range Finder a mini-batch ($b = 512$):** fissato $r = p + 20$ (*oversampling*, es. $r = 84$ per $p = 64$), si genera $\Omega \sim \mathcal{N}(0, 1)$ di shape $(100, 128, 84)$ (~4,3 MB) e si calcola $Y = (G - \mathbf{1}\mu^\top)\Omega \in \mathbb{R}^{m \times 84}$ contraendo prima $P_b$ su $K$ e poi $Z_b$ su $d$ via `torch.einsum('bd,bdr->br', Zb, T)`; si estrae quindi una base ortonormale $Q \in \mathbb{R}^{m \times 84}$ tramite QR ridotta.
3. **Compressione in $B$ + 1 Power Iteration:** si calcola a mini-batch $B = Q^\top (G - \mathbf{1}\mu^\top) \in \mathbb{R}^{84 \times 100 \times 128}$ (~4,3 MB) e si ripete una volta il ciclo usando $B^\top$ al posto di $\Omega$, amplificando i valori singolari da $\sigma_j$ a $\sigma_j^3$ per schiacciare il rumore.
4. **SVD esatta sulla matrice minuscola $B$ ($84 \times 12.800$):** `torch.linalg.svd(B_flat)` impiega pochi millisecondi su Tesla T4 e restituisce $\tilde{U}, S, V^\top$ insieme allo spettro esatto della varianza spiegata $S^2 / \text{total\_var}$.
5. **Coordinate finali + ripristino media:** ricostruiti i vettori singolari sinistri normalizzati nello spazio dei campioni $U_p = Q\tilde{U}_p \in \mathbb{R}^{m \times p}$, le coordinate proiettate sono $\Phi_{\text{proj}} = (Q\tilde{U}_p)S_p + \mu V_p^\top$. Ri-sommare $\mu V_p^\top$ lascia invariate tutte le distanze tra coppie e preserva la norma dall'origine $\|g_x\|_2$ per il primo centro di *k*-MEANS++.

### 6.3 Risultati sperimentali su CIFAR-100

La campagna completa su **CIFAR-100** (`ResNet18` con 100 classi, `cold` + `aug=1`, `lr=1e-3`, `max_epochs=100`, `patience=20`, `nStart=2.000`, `nQuery=2.000`, `nEnd=20.000`, `REPS=2`, 12 job completati in 9h 45m su 2× Tesla T4) è sintetizzata nella Tabella 6.1 e nelle Figure 6.1–6.5.

**Tabella 6.1** — *Risultati Esperimento 3 su CIFAR-100 (20.000 etichette = 40%) e micro-benchmark di RAM/tempi su 48.000 punti (`nQuery = 2.000`). Su `rep=1`: `Exact` 53,02% / 80,94%, `Top-1` 53,26% / 81,29%.*

| Metodo | Dim. | Compr. | RAM bm | T bm | `proj+km` | Q Tot. | Spearm. | Err.Rel. | Δ AULC | Δ Top-1 | Δ Top-5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Naive_2020** (bm) | 12.800 | 1× | **2.344 MB** | ~290 s | — | — | 1,000 | 0,000 | — | — | — |
| **BADGE_Exact** | 12.800 | 1× | 84 MB | ~10,5 s | ~19,3 s | ~23,0 s | 1,000 | 0,000 | 0,00 pp | 0,00 pp | 0,00 pp |
| **BADGE_Top1** | 128 | 100× | 84 MB* | ~10,7 s* | ~19,3 s* | ~23,1 s | ~0,990 | ~0,173 | **+0,11 pp** | **+0,49 pp** | **+0,56 pp** |
| **BADGE_Top5** | 640 | 20× | 84 MB* | ~10,7 s* | ~17,0 s* | ~20,6 s | ~0,999 | ~0,005 | **+0,25 pp** | −0,84 pp | −1,14 pp |
| **BADGE_Top10** | 1.280 | 10× | 84 MB* | ~10,7 s* | ~16,9 s* | ~20,6 s | ~1,000 | <0,002 | −0,09 pp | −0,37 pp | −0,19 pp |
| **BADGE_PCA_64** | 64 | **200×** | **23 MB** | **~4,9 s** | **~7,3 s** | **~11,0 s** | ~0,955 | ~0,298 | **+0,16 pp** | −0,35 pp | −0,01 pp |
| **BADGE_PCA_256** | 256 | 50× | 94 MB | ~11,2 s | ~14,8 s | ~18,4 s | ~0,982 | ~0,163 | −0,21 pp | −0,86 pp | −0,73 pp |

![Learning curves CIFAR-100](relazione_figures/exp3_fig1_learning_curves.png)
*Figura 6.1 — Learning Curves su CIFAR-100 (`ResNet18, nQuery = 2.000`): Top-1 Accuracy, Top-5 Accuracy e Macro F1-Score da 2.000 a 20.000 etichette.*

![Delta rispetto a BADGE Exact](relazione_figures/exp3_fig2_delta_vs_exact.png)
*Figura 6.2 — Differenze round-per-round rispetto a `BADGE Exact` e variazioni globali di AULC, Final Top-1 e Final Top-5.*

### 6.4 Analisi critica e scoperte principali

#### 1. Dimensionalità intrinseca bassissima e gomito PCA

Vedere tutte e 6 le curve di **Figura 6.1** sovrapposte dimostra che **comprimere fino a 200× non comporta alcuna perdita predittiva**. Lo spettro PCA in **Figura 6.3 (sinistra)** svela il perché: nello spazio nominale $\mathbb{R}^{12.800}$, appena **$p = 64$ componenti** (0,5% degli assi) catturano già il **51,7%** della varianza totale, e **$p = 128$** (1%) arriva al **66,1%**; raddoppiare fino a **$p = 256$** mostra un **gomito nettissimo (*elbow*)** con appena **+4,0%** aggiuntivo (**70,1%**). I gradienti vivono su un sottospazio di rango intrinseco bassissimo.

![Spettro PCA e fedeltà geometrica](relazione_figures/exp3_fig3_pca_fidelity.png)
*Figura 6.3 — Varianza spiegata cumulativa PCA nello spazio $\mathbb{R}^{12.800}$ (sinistra, gomito a $p \approx 100\text{–}128$) e fedeltà geometrica delle distanze rispetto allo spazio esatto (destra).*

#### 2. Effetto *denoising* di `Top-1` e invarianza di scala di *k*-MEANS++

Sorprendentemente, **`BADGE_Top1`** (che scarta 99 classi su 100!) supera leggermente `BADGE Exact` su tutte e 3 le metriche di **Figura 6.2** (**+0,11 pp** AULC, **+0,49 pp** Top-1, **+0,56 pp** Top-5) con Spearman **~0,990**. Con $K = 100$, se un punto difficile ha $p_{\hat{y}} = 0{,}30$ e il restante 0,70 diffuso sulle altre 99 classi ($p_c \approx 0{,}007$), il blocco $\hat{y}$ contribuisce alla norma quadratica con $(0{,}30 - 1)^2 = \mathbf{0{,}49}$, mentre le altre 99 classi insieme pesano appena $99 \times 0{,}007^2 \approx \mathbf{0{,}005}$ (100× meno!). Analogamente, `PCA (p=64)` ottiene +0,16 pp di AULC pur con errore relativo ~29,8%, perché mantiene Spearman **~95,5%** e *k*-MEANS++ (Eq. 2) è invariante a riscalamenti globali delle distanze.

#### 3. Regola $p \ll K + d$, nota critica su `Top-m` e copertura 100/100 delle classi

La **Figura 6.4** mostra che **`PCA (p=64)` è il dominatore assoluto di Pareto**: occupa appena **23 MB** (**102× meno** di `Naive 2020` e **3,65× meno** di `Exact`), completa `proj + k-means++` in **~7,3 s** (~11,0 s totali, oltre **2× più veloce di `Exact`** e **~30–50× più veloce di `Naive 2020`**) e supera nettamente `PCA (p=256)`. Da notare che `PCA (p=256)` usa **94 MB — più degli 84 MB di `Exact`**, sancendo la regola strutturale **$p < K + d$** ($256 > 100 + 128 = 228$). Osserviamo con onestà critica che nei tempi reali `Top-1/5/10` impiegano quanto `Exact` (~17–19 s, 84 MB) perché `res_probs_m` resta allocata in formato denso (`m × 100`); una versione sparsa sulle sole $m$ colonne attive taglierebbe ~45% del costo su $P$, ma restando vincolata a $Z \in \mathbb{R}^{m \times 128}$ sarebbe comunque più lenta di `PCA (p=64)`. Infine, la **Figura 6.5** certifica l'assenza di effetti collaterali: **tutti i 6 metodi coprono esattamente 100 classi su 100 a ogni round**, con bilanciamento **0,987–0,993** e Query Error Rate sovrapposto dal **~90% → ~73%**.

![Scalabilità RAM e tempi CIFAR-100](relazione_figures/exp3_fig4_scalability_ram.png)
*Figura 6.4 — Scalabilità computazionale su CIFAR-100: scomposizione tempi reali, micro-benchmark logaritmico tempi e RAM rispetto a `BADGE_Naive_2020` e frontiera Tempo Query Totale vs AULC Top-1.*

![Copertura e bilanciamento 100 classi](relazione_figures/exp3_fig5_class_coverage.png)
*Figura 6.5 — Qualità interna dei batch su CIFAR-100: copertura perfetta 100/100 classi, entropia di bilanciamento ~0,990 e Query Error Rate pre-retraining.*

#### 4. Implicazioni asintotiche ($K = 1.000$) e scelta operativa tra Matrix-Free PCA e Top-$m$

La regola $p \ll K + d$ diventa ancora più determinante scalando verso scenari su larga scala come **ImageNet-1K** ($K = 1.000$, ResNet-50 con $d = 2.048$, $m = 100.000$ immagini, $K \cdot d = \mathbf{2.048.000}$).

**Tabella 6.2** — *Scalabilità asintotica dell'impronta di memoria pura in `float32` per un pool al crescere di $K$ e $d$ (nel micro-benchmark di Tabella 6.1 sono inclusi anche i buffer temporanei di lavoro del seeding, fattore ~2×).*

| Scenario | Pool ($m$) | Dim. $K \cdot d$ | Naive 2020 | Kronecker | Top-1 (sp.) | PCA ($p=64$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **CIFAR-10** (ResNet18-slim, $d=128$) | 48.000 | 1.280 | 234 MB | 25,2 MB | 23,6 MB | **11,7 MB** (20×) |
| **CIFAR-100** (ResNet18-slim, $d=128$) | 48.000 | 12.800 | **2.344 MB** | 41,7 MB | 23,6 MB | **11,7 MB** (200×) |
| **ImageNet-1K** (ResNet50, $d=2.048$) | 100.000 | **2.048.000** | **763 GB (OOM)** | 1,14 GB | 782 MB | **24,4 MB** (31k×) |

La **Matrix-Free Randomized PCA ($p = 64$)** è l'unica metodologia la cui memoria e il cui costo di *k*-MEANS++ sono **completamente indipendenti sia da $K$ sia da $d$**: su ImageNet-1K riduce il requisito da 763 GB (impossibile) a soli 24,4 MB.

---

## 7. Sintesi Integrata, Conclusioni, Bibliografia e Mappa Repository

### 7.1 Visione d'insieme dei tre esperimenti

**Tabella 7.1** — *Sintesi sinottica dei tre esperimenti realizzati e del loro contributo rispetto al lavoro originale.*

| Esperimento | Dataset & Rete | Domanda Scientifica | Evidenza Quantitativa Chiave | Apporto al Progetto |
| :--- | :--- | :--- | :--- | :--- |
| **Exp 1** (`cosine_badge/`) | FashionMNIST, MLP ($d=128$), $q \in \{100, 500\}$ | Separare angolo (coseno) e norma ($\|g_x\|^\alpha$) migliora *k*-MEANS++? | Curva a campana con ottimo in **$\alpha=2$**: **+0,31 pp** AULC, **+0,46 pp** Acc (85,55%), **−25%** quasi-collineari, **zero overhead**. | Valida la scala quadratica ma elimina ridondanza collineare e bias dei centri; domina Pareto sulla baseline. |
| **Exp 2** (`warmstart_aug_badge/`) | CIFAR-10, ResNet-18, $q = 1.000$ | Come incidono Warm-Start e Data Augmentation su accuracy, tempi e plasticità? | `Warm_NoAug`: **−11,44 pp** (51,16%); `Cold_Aug`: **+18,93 pp** (81,53%); `Warm_Aug`: **+12,24 pp** (74,84%) con speedup **2,0×**. | Verifica la *Loss of Plasticity*; dimostra risparmio >75% etichette con Aug e recupero di plasticità in `Warm_Aug`. |
| **Exp 3** (`dimred_cifar100_badge/`) | CIFAR-100, ResNet-18, $K=100$, $q=2.000$ | Si può comprimere $g_x \in \mathbb{R}^{12.800}$ tagliando RAM/tempi senza perdere accuracy? | **PCA ($p=64$):** compr. **200×**, RAM **23 MB** (−102× vs Naive), ~30× più rapido, **+0,16 pp** AULC. **Top-1:** +0,49 pp Top-1. | Dimostra bassa dimensionalità intrinseca (66,1% in 128 dim), formula la regola $p \ll K+d$ e abilita BADGE su grandi $K$. |

### 7.2 Raccomandazioni operative per l'impiego reale di BADGE

1. **Adottare `Weighted Cosine BADGE (α = 2)` al posto della distanza euclidea:** a parità esatta di tempo di esecuzione, riduce la ridondanza collineare del ~25% e domina BADGE base sulla frontiera Incertezza–Diversità; evitare gli estremi $\alpha = 0$ (campiona punti facili) e $\alpha \ge 8$ (outlier instabili).
2. **Attivare sempre la Data Augmentation e mai usare Warm-Start puro senza augmentation:** con pool iniziale adeguato a `BatchNorm2d` (`nStart >> batch_size`), l'augmentation trasforma le prestazioni di BADGE (+18,93 pp su CIFAR-10) e consente a `Warm_Aug` di dimezzare i tempi GPU (2,0×) recuperando gran parte della plasticità.
3. **Su problemi a molte classi ($K \ge 100$), usare `Matrix-Free PCA` con $p \approx 64$ (rispettando $p \ll K + d$):** abbatte memoria (102× vs Naive 2020) e tempi di query (~30×) senza degradare né AULC né copertura di classe (100/100); in alternativa, `Top-1` sparso offre compressione 100× priva di SVD e sorprendente effetto *denoising*.
4. **Separare i tensori di valutazione/query da quelli di training augmentato** (architettura `badge_common/`) per eliminare il collo di bottiglia CPU di `PIL.Image` sul pool non etichettato.

### 7.3 Limiti dello studio e sviluppi futuri

Tra i limiti principali e gli sviluppi più promettenti segnaliamo: (i) l'estensione da `REPS = 2` a 5 repliche per test di significatività statistica ancora più stringenti sui margini sub-percentuali; (ii) l'implementazione effettivamente sparsa di `Top-m` sulle sole $m$ colonne attive e il porting del seeding `k-means++` su GPU in `float32`; (iii) la valutazione di tecniche di *Shrink-and-Perturb* (Ash & Adams, 2020) per azzerare il gap residuo tra `Warm_Aug` e `Cold_Aug`; (iv) l'applicazione combinata di `Cosine (α=2) + Matrix-Free PCA (p=64) + Warm_Aug` su backbone moderni pre-addestrati (es. Vision Transformers) e su dataset a 1.000 classi.

### Riferimenti Bibliografici

1. **Ash, J. T., Zhang, C., Krishnamurthy, A., Langford, J., & Agarwal, A. (2020).** *Deep Batch Active Learning by Diverse, Uncertain Gradient Lower Bounds.* ICLR 2020, `arXiv:1906.03671v2`.
2. **Ash, J. T., & Adams, R. P. (2020).** *On Warm-Starting Neural Network Training.* NeurIPS 2020, `arXiv:1910.08475`.
3. **Ash, J. T., Goel, S., Krishnamurthy, A., & Kakade, S. (2021).** *Gone Fishing: Neural Active Learning with Fisher Embeddings (BAIT).* NeurIPS 2021, `arXiv:2106.09675`.
4. **Arthur, D., & Vassilvitskii, S. (2007).** *k-means++: The Advantages of Careful Seeding.* ACM-SIAM SODA 2007.
5. **Kulesza, A., & Taskar, B. (2011).** *k-DPPs: Fixed-Size Determinantal Point Processes.* ICML 2011.
6. **Sener, O., & Savarese, S. (2018).** *Active Learning for Convolutional Neural Networks: A Core-Set Approach.* ICLR 2018.
7. **Halko, N., Martinsson, P. G., & Tropp, J. A. (2011).** *Finding Structure with Randomness: Probabilistic Algorithms for Constructing Approximate Matrix Decompositions.* SIAM Review, 53(2), 217–288.
8. **Zhang, C., et al. (2023).** *Fast Kronecker-Factored Gradient Embeddings for BADGE* (Appendix D, `arXiv:2306.09910`).
9. **He, K., Zhang, X., Ren, S., & Sun, J. (2016).** *Deep Residual Learning for Image Recognition.* IEEE CVPR 2016.
10. **Settles, B. (2010).** *Active Learning Literature Survey.* Computer Sciences Technical Report 1648, University of Wisconsin–Madison.

### Appendice — Mappa della Repository e Riproducibilità

| Percorso / Cartella | Componenti Principali | Scopo nel Progetto |
| :--- | :--- | :--- |
| **`badge_common/`** | `base_strategy.py`, `kmeans_pp.py`, `data_models.py`, `analysis_utils.py` | Libreria condivisa (*Zero-Touch*): training cold/warm, reset completo BN, motori *k*-MEANS++ vettorizzati, loader veloce e analisi. |
| **`cosine_badge/`** | `samplers.py`, `run_cosine_experiment.py`, `analyze_cosine_results.py`, `ANALISI_RISULTATI_ESPERIMENTO_1.md` | Esperimento 1: Weighted Cosine BADGE ($\alpha$-BADGE) vs Euclideo su FashionMNIST ($q \in \{100, 500\}$) + risultati e grafici. |
| **`warmstart_aug_badge/`** | `warmstart_strategy.py`, `run_warmstart_badge.py`, `analyze_warmstart_badge.py`, `ANALISI_RISULTATI_ESPERIMENTO_2.md` | Esperimento 2: studio fattoriale 2×2 Cold/Warm × NoAug/Aug su CIFAR-10 + ResNet-18 + analisi della *Loss of Plasticity*. |
| **`dimred_cifar100_badge/`** | `dimred_samplers.py`, `run_dimred_cifar100.py`, `analyze_dimred_cifar100.py`, `SPIEGAZIONE_MATRIX_FREE_PCA.md`, `ANALISI_RISULTATI_ESPERIMENTO_3.md` | Esperimento 3: `Exact` vs `Top-m` vs `Matrix-Free PCA` su CIFAR-100 ($\mathbb{R}^{12.800}$), micro-benchmark RAM/tempi e guida matematica SVD. |
| **Documentazione root** | `ANALISI_REPOSITORY.md`, `CONFRONTO_RETI_NEURALI.md`, `GUIDA_COMPLETA_PROGETTO_E_WORKFLOW.md`, `RELAZIONE_FINALE_BADGE.pdf/.md` | Audit codebase, confronto architetture, guida end-to-end del workflow e relazione finale completa (20 pagine, 16 figure). |
