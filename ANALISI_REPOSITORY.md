# Analisi Dettagliata della Repository `badge`

> Documento di riferimento completo sull'architettura, la teoria, i moduli, l'esecuzione e le criticità tecniche della repository **BADGE** (*Batch Active learning by Diverse Gradient Embeddings*).

---

## 1. Panoramica Generale e Contesto Scientifico

Questa repository è l'implementazione ufficiale di **BADGE**, un algoritmo di **Deep Batch Active Learning** in scenario *pool-based* (pool fisso di dati non etichettati).

### Riferimenti bibliografici e origine
- **Paper principale (BADGE)**: *Deep Batch Active Learning by Diverse, Uncertain Gradient Lower Bounds* — Jordan T. Ash, Chicheng Zhang, Akshay Krishnamurthy, John Langford, Alekh Agarwal (**ICLR 2020**, [arXiv:1906.03671](https://arxiv.org/abs/1906.03671)).
- **Estensione inclusa (BAIT)**: *Batch Active Learning via Information maTrices* — Jordan T. Ash, Surbhi Goel, Akshay Krishnamurthy, Sham Kakade (**NeurIPS 2021**, [arXiv:2106.09675](https://arxiv.org/abs/2106.09675)). Gli autori hanno aggiunto alla repository la variante per classificazione di BAIT, che generalizza BADGE tramite matrici di informazione di Fisher.
- **Ottimizzazione integrata**: il calcolo di BADGE in [`badge_sampling.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/badge_sampling.py) adotta la velocizzazione di Zhang et al. (2023, Appendice D di [arXiv:2306.09910](https://arxiv.org/abs/2306.09910)).
- **Codebase di partenza**: il progetto nasce come estensione del repository [`deep-active-learning`](https://github.com/ej0cl6/deep-active-learning) di Kuan-Hao Huang (da cui eredita la classe base `Strategy`, i DataHandler, `model.py` e molte strategie baseline non tutte collegate a `run.py`).
- **Nota sul setting**: il codice tratta il solo **fixed-pool batch active learning**. Nel [`README.md`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/README.md) gli autori rimandano a `vessal` (ICML 2023) per l'estensione al setting *streaming*.

### Stack tecnologico
- **Python**: testato dagli autori su Python 3.8.
- **Core ML**: PyTorch (dichiarato 1.11.0), `torchvision`, `scikit-learn`, `scipy`, `numpy`.
- **Analisi risultati** (`scripts/`): `pandas`, `matplotlib`, `seaborn`, `statsmodels`.
- **Opzionali / legacy**: `OpenML` (per scaricare dataset tabulari, anche se in `run.py` il caricamento avviene da file `.pk` locali), `gurobipy` (solo per lo script standalone `core_set_solve.py`).

---

## 2. Fondamenti Teorici degli Algoritmi Principali

### Il problema del Pool-Based Batch Active Learning
Si dispone di:
- un piccolo sottoinsieme iniziale di esempi etichettati $\mathcal{L}$ (`nStart`),
- un ampio pool di esempi non etichettati $\mathcal{U}$ (nel codice le etichette reali `Y_tr` sono note ma nascoste al modello tramite la maschera booleana `idxs_lb`).

A ogni round di Active Learning, la strategia di acquisizione seleziona un **batch** di $B$ esempi (`nQuery`) da $\mathcal{U}$ da etichettare e aggiungere a $\mathcal{L}$, dopo di che la rete neurale viene ri-addestrata. L'obiettivo è raggiungere la massima accuratezza sul test set con il minor numero di etichette.

Nel caso *batch* ($B > 1$), emergono due esigenze contrastanti:
1. **Incertezza**: scegliere punti su cui il modello è indeciso (es. *Least Confidence*, *Margin*, *Entropy*). Se usata da sola, porta a selezionare nel batch molti esempi ridondanti/quasi identici.
2. **Diversità**: scegliere punti che coprano bene lo spazio delle rappresentazioni (es. *CoreSet*, *k-Means*). Se usata da sola, può sprecare budget etichettando regioni già ben classificate.

---

### Come funziona BADGE
BADGE combina **incertezza** e **diversità** in modo naturale e **senza iperparametri aggiuntivi**, operando in due passi:

#### Passo 1 — Costruzione dei Gradient Embeddings (ipotetici)
Sia $z(x) \in \mathbb{R}^d$ l'embedding del penultimo strato della rete neurale per un esempio non etichettato $x$, e sia $p(x) = \text{softmax}(W z(x)) \in \mathbb{R}^C$ la distribuzione di probabilità predetta sulle $C$ classi.

Poiché la vera etichetta $y$ di $x$ è ignota, BADGE assume come **pseudo-etichetta** la classe più probabile secondo il modello corrente:
$$\hat{y}(x) = \arg\max_{c \in \{1, \dots, C\}} p_c(x)$$

Calcola quindi il gradiente della *cross-entropy loss* rispetto ai pesi $W \in \mathbb{R}^{C \times d}$ dell'ultimo strato lineare, ottenendo un vettore a blocchi $g_x \in \mathbb{R}^{C \cdot d}$ il cui blocco per la classe $c$ è (a meno del segno):
$$g_x^{(c)} = \left(\mathbf{1}[c = \hat{y}(x)] - p_c(x)\right) \cdot z(x)$$

- **Norma di $g_x \Rightarrow$ Incertezza**: se il modello è sicuro ($p_{\hat{y}} \approx 1$), allora $1 - p_{\hat{y}} \approx 0$ e $p_{c \neq \hat{y}} \approx 0$, quindi $\|g_x\|_2 \approx 0$. Se il modello è incerto, $\|g_x\|_2$ è grande. Teoricamente, la norma del gradiente con pseudo-etichetta $\hat{y}$ costituisce un *lower bound* sulla norma del gradiente indotto da qualsiasi altra etichetta.
- **Direzione di $g_x \Rightarrow$ Diversità**: due esempi con gradienti puntati in direzioni diverse nello spazio dei parametri apportano informazione complementare all'aggiornamento dei pesi.

#### Passo 2 — Selezione del batch tramite `k-means++` seeding
Sui vettori $\{g_x\}_{x \in \mathcal{U}}$ viene eseguita l'inizializzazione di **`k-means++`**:
1. Il primo centro selezionato (nell'implementazione corrente) è il punto con norma del gradient embedding massima (`argmax`).
2. Ogni centro successivo viene campionato con probabilità proporzionale al quadrato della distanza euclidea dal centro già scelto più vicino:
   $$P(x) \propto D(x)^2 = \min_{\mu \in S} \|g_x - \mu\|_2^2$$

Questo favorisce congiuntamente punti lontani da quelli già scelti (diversità) e punti con norma elevata (incertezza).

#### Ottimizzazione di Zhang et al. (2023) nel codice
Poiché $g_x = \tilde{p}(x) \otimes z(x)$ è il prodotto di Kronecker (prodotto esterno) tra il vettore residuo $\tilde{p}_c(x) = \mathbf{1}[c = \hat{y}(x)] - p_c(x) \in \mathbb{R}^C$ e l'embedding $z(x) \in \mathbb{R}^d$, il prodotto scalare tra due gradient embeddings si fattorizza esattamente:
$$\langle g_x, g_y \rangle = \langle \tilde{p}(x), \tilde{p}(y) \rangle \cdot \langle z(x), z(y) \rangle$$
e quindi la distanza euclidea al quadrato si calcola senza mai allocare la matrice $N \times (C \cdot d)$:
$$\|g_x - g_y\|_2^2 = \|\tilde{p}(x)\|_2^2 \|z(x)\|_2^2 + \|\tilde{p}(y)\|_2^2 \|z(y)\|_2^2 - 2\,(\tilde{p}(x)^\top \tilde{p}(y))\,(z(x)^\top z(y))$$

Questa formula è implementata direttamente nella funzione `distance()` di [`query_strategies/badge_sampling.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/badge_sampling.py#L46-L56).

---

### Come funziona BAIT
**BAIT** ([`query_strategies/bait_sampling.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/bait_sampling.py)) inquadra il Batch Active Learning come ottimizzazione del **rischio di Bayes** tramite la **matrice di informazione di Fisher** sull'ultimo strato:

1. **Fisher attesa per punto** (`Strategy.get_exp_grad_embedding`): invece di usare la sola pseudo-etichetta $\hat{y}$, per ogni esempio $x$ e per **ogni** possibile classe $k \in \{1,\dots,C\}$ calcola il gradiente ipotetico pesato per $\sqrt{p_k(x)}$, costruendo una matrice low-rank $V_x \in \mathbb{R}^{C \times (C \cdot d)}$. Il prodotto $V_x^\top V_x$ è esattamente la matrice di Fisher attesa di $x$.
2. **Obiettivo**: minimizzare $\operatorname{Tr}\!\left( \left(\lambda I + I_{\mathcal{L} \cup S}\right)^{-1} I_{\text{all}} \right)$, dove $I_{\text{all}}$ è la Fisher media sull'intero pool (`fisher`) e $I_{\mathcal{L}}$ quella sui campioni già etichettati (`init`).
3. **Selezione greedy a due fasi con identità di Woodbury** (`select()`):
   - **Forward selection (oversampling $2K$)**: seleziona iterativamente $2K$ campioni non etichettati che massimizzano la riduzione della traccia, aggiornando l'inversa `currentInv` con aggiornamenti low-rank di Woodbury (evitando inversioni complete di matrici $(C\cdot d) \times (C\cdot d)$).
   - **Backward pruning (da $2K$ a $K$)**: rimuove iterativamente $K$ campioni tra i $2K$ selezionati, eliminando di volta in volta quello che causa il minor peggioramento della traccia.

---

## 3. Architettura e Flusso di Esecuzione

```mermaid
flowchart TD
    CLI["CLI Arguments (run.py)"] --> LOAD{"opts.did > 0 ?"}
    LOAD -- "Sì (OpenML)" --> OML["Carica oml/data_did.pk + LabelEncoder + split 90/10"]
    LOAD -- "No (Vision)" --> VIS["dataset.get_dataset() + get_handler()"]
    OML --> MODEL["Istanzia Rete: mlpMod / ResNet18 / VGG16 / linMod"]
    VIS --> MODEL
    MODEL --> STRAT["Istanzia Strategy (badge, bait, coreset, rand, ...)"]
    STRAT --> R0["Round 0: strategy.train() su nStart punti casuali"]
    R0 --> EVAL0["strategy.predict(X_te) -> Stampa Test Accuracy"]
    EVAL0 --> LOOP["Inizio Round rd = 1..NUM_ROUND"]
    LOOP --> QUERY["q_idxs = strategy.query(nQuery)"]
    QUERY --> UPD["idxs_lb[q_idxs] = True; strategy.update(idxs_lb)"]
    UPD --> RETRAIN["strategy.train(reset=True) fino a train acc >= 0.99"]
    RETRAIN --> EVAL["strategy.predict(X_te) -> Stampa Test Accuracy"]
    EVAL --> STOP{"Pool esaurito o rounds raggiunti?"}
    STOP -- "No" --> LOOP
    STOP -- "Sì" --> END["Fine Esperimento (stdout -> scripts/agg_results.py)"]
```

### Dettaglio del ciclo di addestramento (`Strategy.train`)
Un aspetto fondamentale di questa codebase — diverso da molti altri framework — è il protocollo di addestramento in [`query_strategies/strategy.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/strategy.py#L48-L85):
- **Reset completo a ogni round**: `reset=True` ri-inizializza i pesi di tutti i layer `nn.Conv2d` e `nn.Linear` prima di ogni addestramento, così da evitare bias da warm-starting tra round.
- **Ottimizzatore fisso**: utilizza sempre `torch.optim.Adam(lr=args['lr'], weight_decay=0)`.
- **Gradient clamping**: in `_train()` ogni gradiente viene tagliato nell'intervallo `[-0.1, 0.1]` (`p.grad.data.clamp_(min=-.1, max=.1)`).
- **Criterio di arresto a soglia di accuracy**: non usa un numero fisso di epoche (`n_epoch` in `args_pool` viene letto ma mai usato!), bensì addestra in un ciclo `while accCurrent < 0.99` fino a raggiungere almeno il **99% di accuratezza sul training set**.
- **Meccanismo di recovery**: se al multiplo della 1000ª epoca `accCurrent < 0.2`, resetta i pesi della rete e l'ottimizzatore per uscire da eventuali stalli.

---

## 4. Mappa Completa di Tutti i File della Repository

### Indice rapido

| File | Ruolo principale | Stato in `run.py` |
|---|---|---|
| [`README.md`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/README.md) | Panoramica, paper, dipendenze e comandi base | Documentazione |
| [`run.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/run.py) | Entry point CLI, caricamento dati/modelli, loop di Active Learning | **Attivo (Core)** |
| [`dataset.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dataset.py) | Download/caricamento dataset vision e classi `DataHandler1..4` | **Attivo (Core)** |
| [`resnet.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/resnet.py) | Architetture ResNet (CIFAR-style, canali 16-32-64-128) | **Attivo (`--model resnet`)** |
| [`vgg.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/vgg.py) | Architetture VGG11/13/16/19 con BatchNorm | **Attivo (`--model vgg`)** |
| [`model.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/model.py) | Piccole CNN (`Net1`, `Net2`, `Net3`) con Dropout | *Legacy (importato ma non usato)* |
| [`query_strategies/__init__.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/__init__.py) | Esporta 17 classi di strategia | **Attivo (Core)** |
| [`query_strategies/strategy.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/strategy.py) | Classe base `Strategy`: train, predict, embedding, gradienti, SWAG | **Attivo (Core)** |
| [`query_strategies/badge_sampling.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/badge_sampling.py) | Algoritmo **BADGE** (ottimizzato Zhang et al.) | **Attivo (`--alg badge`)** |
| [`query_strategies/bait_sampling.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/bait_sampling.py) | Algoritmo **BAIT** (Fisher + Woodbury) | **Attivo (`--alg bait`)** |
| [`query_strategies/baseline_sampling.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/baseline_sampling.py) | BADGE con campionamento **k-DPP** via MCMC (CPU/NumPy) | **Attivo (`--alg baseline`)** |
| [`query_strategies/random_sampling.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/random_sampling.py) | Campionamento casuale uniforme | **Attivo (`--alg rand`)** |
| [`query_strategies/least_confidence.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/least_confidence.py) | Incertezza: Least Confidence | **Attivo (`--alg conf`)** |
| [`query_strategies/margin_sampling.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/margin_sampling.py) | Incertezza: Margin Sampling | **Attivo (`--alg marg`)** |
| [`query_strategies/entropy_sampling.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/entropy_sampling.py) | Incertezza: Entropy Sampling | **Attivo (`--alg entropy`)** |
| [`query_strategies/core_set.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/core_set.py) | Diversità: CoreSet (k-center greedy *furthest-first*) | **Attivo (`--alg coreset`)** |
| [`query_strategies/active_learning_by_learning.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/active_learning_by_learning.py) | Meta-algoritmo bandit EXP4.P (LeastConfidence + CoreSet) | **Attivo (`--alg albl`)** |
| [`query_strategies/least_confidence_dropout.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/least_confidence_dropout.py) | Least Confidence con MC-Dropout | *Esportato, non collegato a `run.py`* |
| [`query_strategies/margin_sampling_dropout.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/margin_sampling_dropout.py) | Margin Sampling con MC-Dropout | *Esportato, non collegato a `run.py`* |
| [`query_strategies/entropy_sampling_dropout.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/entropy_sampling_dropout.py) | Entropy Sampling con MC-Dropout | *Esportato, non collegato a `run.py`* |
| [`query_strategies/bayesian_active_learning_disagreement_dropout.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/bayesian_active_learning_disagreement_dropout.py) | **BALD** con MC-Dropout | *Esportato, non collegato a `run.py`* |
| [`query_strategies/kmeans_sampling.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/kmeans_sampling.py) | Diversità via k-Means sugli embedding | *Esportato, non collegato a `run.py`* |
| [`query_strategies/kcenter_greedy.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/kcenter_greedy.py) | k-Center greedy con matrice distanze completa | *Esportato, non collegato a `run.py`* |
| [`query_strategies/adversarial_bim.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/adversarial_bim.py) | Distanza dal boundary tramite attacco BIM | *Esportato, non collegato a `run.py`* |
| [`query_strategies/adversarial_deepfool.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/adversarial_deepfool.py) | Distanza dal boundary tramite attacco DeepFool | *Esportato, non collegato a `run.py`* |
| [`query_strategies/baseline_sampling_det.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/baseline_sampling_det.py) | Variante GPU (PyTorch) di `BaselineSampling` (k-DPP) | *Non importato* |
| [`query_strategies/core_set_solve.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/core_set_solve.py) | Solver MIP esatto per CoreSet via Gurobi | *Script standalone legacy* |
| [`query_strategies/cpu_dist.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/cpu_dist.py) | Calcolo distanze euclidee CPU via BLAS (`sgemm`/`dgemm`) | *Utility inutilizzata* |
| [`query_strategies/util.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/util.py) | Salvataggio/caricamento DataFrame pandas in `.npy` | *Utility inutilizzata* |
| [`scripts/agg_results.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/scripts/agg_results.py) | Parsing dei log e generazione plot (learning curve, matrici, CDF) | **Analisi offline** |
| [`scripts/readme.md`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/scripts/readme.md) | Istruzioni d'uso di `agg_results.py` | Documentazione |

---

### 4.1 Entry Point: `run.py`
Parametri da riga di comando definiti in [`run.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/run.py#L30-L45):

| Flag | Tipo | Default | Descrizione |
|---|---|---|---|
| `--alg` | `str` | `'rand'` | Algoritmo di acquisizione: `rand`, `badge`, `bait`, `conf`, `marg`, `entropy`, `coreset`, `albl`, `baseline` |
| `--data` | `str` | `''` | Dataset vision (quando `--did 0`): `MNIST`, `FashionMNIST`, `SVHN`, `CIFAR10` |
| `--did` | `int` | `0` | ID numerico di un dataset OpenML pre-salvato in `oml/data_<did>.pk` |
| `--model` | `str` | `'mlp'` | Architettura: `mlp`, `resnet`, `vgg`, `lin` |
| `--lr` | `float` | `1e-4` | Learning rate per l'ottimizzatore Adam |
| `--path` | `str` | `'data'` | Directory dove scaricare/leggere i dataset `torchvision` |
| `--nStart` | `int` | `100` | Numero di campioni iniziali etichettati casualmente (Round 0) |
| `--nQuery` | `int` | `100` | Dimensione del batch da interrogare a ogni round |
| `--nEnd` | `int` | `50000` | Budget massimo totale di campioni etichettati (determina `NUM_ROUND = int((nEnd - nStart) / nQuery)`) |
| `--nEmb` | `int` | `128` | Dimensione dello strato nascosto / embedding per `--model mlp` |
| `--rounds` | `int` | `0` | Limite massimo di round (`0` = fino a `nEnd` o esaurimento pool; se `> 0` si arresta quando `rd == rounds - 1`) |
| `--trunc` | `int` | `-1` | Se `!= -1`, tronca casualmente il training set a `trunc` esempi e mantiene solo le classi `< 10` |
| `--aug` | `int` | `0` | Se `!= 0`, abilita data augmentation (`RandomCrop(32, padding=4)` + `RandomHorizontalFlip`) per `CIFAR10` |
| `--dummy` | `int` | `1` | Argomento segnaposto usato per distinguere repliche di esperimenti nei job cluster |

Impostazione automatica della regolarizzazione BAIT (`run.py:55-56`):
- `opts.lamb = 1` di default;
- `opts.lamb = 1e-2` se `'CIFAR'` è contenuto in `opts.data`.

---

### 4.2 Gestione Dataset: `dataset.py` e OpenML
In [`dataset.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dataset.py):
- **`get_dataset(name, path)`**: scarica automaticamente via `torchvision.datasets` uno tra `MNIST`, `FashionMNIST`, `SVHN`, `CIFAR10` nella sottocartella `<path>/<name>`.
- **Contratto dei `DataHandler`**: tutte le classi `Dataset` restituiscono la tripla `(x, y, index)`. L'indice `index` consente ai metodi di `Strategy` (`predict`, `predict_prob`, `get_embedding`, ecc.) di scrivere i risultati nelle posizioni esatte del tensore di output indipendentemente dall'ordine o dai batch.
  - `DataHandler1` (`FashionMNIST`): converte `x.numpy()` in `PIL.Image` in scala di grigi (`mode='L'`) e applica `transform`. *(Vedi Sezione 6 per un bug con `run.py`.)*
  - `DataHandler2` (`SVHN`): traspone l'array `(C, H, W)` in `(H, W, C)` per `PIL.Image`.
  - `DataHandler3` (`MNIST`, `CIFAR10`): applica direttamente `Image.fromarray(x)`.
  - `DataHandler4` (`other` / OpenML): restituisce direttamente i tensori `(x, y, index)` senza trasformazioni immagine.
- **Dataset OpenML (`run.py:99-136`)**: legge un dizionario pickle da `oml/data_<did>.pk` (`data['data'] = [X, y]`), codifica le classi con `LabelEncoder`, effettua uno split casuale 90% train / 10% test, limita `X_tr` a un massimo di 50.000 campioni e ripete il campionamento finché tutte le classi non sono presenti nel training set. Nel paper gli ID OpenML citati anche in `agg_results.py` sono `6` (letter), `155` (pokerhand), `156`, `184` (covertype).

---

### 4.3 Architetture Neurali
Tutte le reti nella repository seguono una convenzione comune:
- `forward(x)` restituisce `(logits, emb)`, dove `emb` è l'attivazione del penultimo strato.
- `get_embedding_dim()` restituisce la dimensione di `emb`.

| Modello | Definito in | Struttura | Input atteso | `embDim` | Classificatore finale |
|---|---|---|---|---|---|
| `mlpMod` (`--model mlp`) | [`run.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/run.py#L185-L200) | `Flatten -> Linear(dim, nEmb) -> ReLU -> Linear(nEmb, nClasses, bias=False)` | Qualsiasi (appiattito) | `nEmb` (default 128) | `self.linear` |
| `linMod` (`--model lin`) | [`run.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/run.py#L172-L182) | `Flatten -> Linear(dim, nClasses)` | Qualsiasi (appiattito) | `dim` | `self.lm` |
| `ResNet18` (`--model resnet`) | [`resnet.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/resnet.py#L69-L104) | ResNet-18 leggera (canali `16-32-64-128`, `conv1` 3×3, `avg_pool2d(4)`) | `3×32×32` (10 classi) | `128` | `self.linear` |
| `VGG16` (`--model vgg`) | [`vgg.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/vgg.py#L13-L40) | VGG-16 con `BatchNorm2d` + `Linear(512, 10)` | `3×32×32` (10 classi) | `512` | `self.classifier` |
| `Net1`, `Net2`, `Net3` | [`model.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/model.py#L14-L80) | CNN 2–3 layer conv con `Dropout2d` e `Dropout` | 1×28×28 / 3×32×32 (10 classi) | `50` | `self.fc2` / `self.fc3` |

---

### 4.4 Classe Base `Strategy` (`query_strategies/strategy.py`)
[`strategy.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/strategy.py) gestisce tutto ciò che è condiviso tra le strategie:
- **Stato**: `self.X`, `self.Y`, `self.idxs_lb` (maschera booleana dei campioni etichettati), `self.net`, `self.clf` (istanza allenata su GPU), `self.handler`, `self.args`, `self.n_pool`.
- **Addestramento**: `_train()`, `train()` (fino a 99% accuracy), `train_val()` (early stopping su 10% validation set — non usata in `run.py`).
- **Stima bayesiana / SWAG (non usata in `run.py`)**: `get_dist()`, `getNet()`, `fitBatchnorm()`, `sampleNet()`, `getPosterior()` implementano il campionamento della distribuzione a posteriori dei pesi raccogliendo medie mobili degli iterati durante il training e ricalcolando le statistiche di BatchNorm.
- **Inferenza**: `predict()`, `predict_prob()`, `predict_prob_dropout()`, `predict_prob_dropout_split()`.
- **Rappresentazioni**:
  - `get_embedding(X, Y, return_probs=False)`: estrae `emb` del penultimo strato (e opzionalmente le probabilità softmax).
  - `get_grad_embedding(X, Y)`: calcola esplicitamente la matrice dei gradient embeddings BADGE `(N, embDim * nLab)` — usata da `BaselineSampling` (k-DPP).
  - `get_exp_grad_embedding(X, Y)`: calcola i fattori low-rank di Fisher `(N, nLab, embDim * nLab)` — usata da `BaitSampling`.

---

### 4.5 Catalogo delle Strategie di Acquisizione (`query_strategies/`)

#### A. Strategie attivabili da `run.py` (`--alg`)

| Flag `--alg` | Classe | Categoria | Criterio di selezione del batch |
|---|---|---|---|
| `badge` | `BadgeSampling` | Ibrida (Incertezza + Diversità) | `k-means++` seeding sui gradient embeddings ipotetici (con fattorizzazione veloce di Zhang et al.) |
| `bait` | `BaitSampling` | Ibrida (Information Matrix / Fisher) | Minimizzazione di $\operatorname{Tr}((\lambda I + I_{\mathcal{L}\cup S})^{-1} I_{\text{all}})$ tramite forward $2K$ + backward pruning $K$ con identità di Woodbury |
| `baseline` | `BaselineSampling` | Ibrida (k-DPP su gradienti) | Come BADGE, ma sostituisce `k-means++` con campionamento **k-DPP** via MCMC ($5n\ln n$ iterazioni, aggiornamenti di Gram/Schur) |
| `rand` | `RandomSampling` | Baseline neutra | Estrazione casuale uniforme dal pool non etichettato |
| `conf` | `LeastConfidence` | Incertezza | Sceglie gli $n$ punti con minima confidenza massima $\max_c p_c(x)$ |
| `marg` | `MarginSampling` | Incertezza | Sceglie gli $n$ punti con minor differenza tra le due probabilità più alte $p_{(1)}(x) - p_{(2)}(x)$ |
| `entropy` | `EntropySampling` | Incertezza | Sceglie gli $n$ punti con massima entropia di Shannon $-\sum_c p_c(x)\log p_c(x)$ |
| `coreset` | `CoreSet` | Diversità geometrica | Algoritmo greedy *furthest-first* (2-approssimazione k-center) nello spazio degli embedding `get_embedding` rispetto ai punti già etichettati |
| `albl` | `ActiveLearningByLearning` | Meta-strategia (Bandit EXP4.P) | Seleziona dinamicamente a ogni round tra `LeastConfidence` e `CoreSet`, aggiornando i pesi con reward stimata tramite importance weighting |

#### B. Strategie implementate nel package ma NON collegate a `run.py`
Queste classi sono ereditate dalla codebase di Kuan-Hao Huang (o varianti di sviluppo) e possono essere integrate facilmente aggiungendo un `elif` in `run.py`:
- **MC-Dropout** (`LeastConfidenceDropout`, `MarginSamplingDropout`, `EntropySamplingDropout`, `BALDDropout`): eseguono `n_drop=10` forward pass con `clf.train()` attivo per stimare l'incertezza epistemica. `BALDDropout` seleziona i punti che massimizzano la mutua informazione $H[\mathbb{E}(y|x,\theta)] - \mathbb{E}[H(y|x,\theta)]$. *(Richiedono modelli con layer di Dropout, assenti in `ResNet18`, `VGG16` e `mlpMod`, ma presenti in `model.py`.)*
- **Clustering / Geometria** (`KMeansSampling`, `KCenterGreedy`): `KMeansSampling` esegue `KMeans(n_clusters=n)` sugli embedding e sceglie il punto più vicino a ogni centroide; `KCenterGreedy` è analogo a `CoreSet` ma pre-allocando l'intera matrice $N \times N$ delle distanze.
- **Avversariali** (`AdversarialBIM`, `AdversarialDeepFool`): approssimano la distanza di ciascun punto dal *decision boundary* calcolando la minima perturbazione avversariale $\|\eta\|_2^2$ che fa cambiare classe al modello (eseguiti su CPU, molto lenti).
- **Varianti/Utility non usate**: `baseline_sampling_det.py` (versione CUDA di k-DPP), `core_set_solve.py` (formulazione MIP esatta di CoreSet con Gurobi e path locali dell'autore), `cpu_dist.py` (distanze euclidee BLAS), `util.py` (I/O DataFrame pandas su `.npy`).

---

### 4.6 Script di Analisi dei Risultati (`scripts/`)
[`scripts/agg_results.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/scripts/agg_results.py) (documentato in [`scripts/readme.md`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/scripts/readme.md)) elabora i file `output.txt` prodotti da `run.py` su più repliche/configurazioni (organizzati secondo la struttura `result_cluster_<i>/expt_result_<data>_<alg>_<nquery>_<model>/output.txt`) ed estrae le righe `<samples> testing accuracy <acc>` tramite regex.

Produce 4 tipi di grafici PDF (i grafici principali del paper ICLR 2020):
1. **Count plots** (`plot_count`): controlla quante repliche hanno completato ciascun round.
2. **Learning curves** (`plot_lc`): media $\pm$ errore standard ($\sigma/\sqrt{n}$) di accuratezza (e tempo per BADGE vs k-DPP) al variare del numero di etichette, in versione completa (`full`) e ritagliata nella zona informativa (`highlight`).
3. **Matrici di confronto a coppie** (`plot_all_matrices`): per ogni configurazione e a checkpoint esponenziali ($100 + 2^{k-1} \cdot B$, finché `rand` non supera il 99% della propria accuratezza finale), esegue un **t-test accoppiato a 1 campione** ($p < 0.05$) sulle differenze di accuratezza tra ogni coppia di algoritmi, accumulando punteggi normalizzati per numero di checkpoint.
4. **CDF dell'errore normalizzato** (`plot_sep_cdfs`): calcola la distribuzione cumulativa di $\frac{1 - \text{acc}_{\text{alg}}}{1 - \text{acc}_{\text{rand}}}$ (valori $< 1$ indicano miglioramento rispetto a Random Sampling), aggregata globalmente, per modello e per batch size.

---

## 5. Come Eseguire gli Esperimenti

### Esempi di comando
```bash
# BADGE con ResNet-18 su CIFAR-10 (batch da 1000 campioni)
python run.py --model resnet --nQuery 1000 --data CIFAR10 --alg badge

# BADGE con ResNet-18 su CIFAR-10 abilitando data augmentation e limitando a 10 round
python run.py --model resnet --nQuery 1000 --data CIFAR10 --alg badge --aug 1 --rounds 10

# BADGE con MLP su MNIST (batch da 100, start 100, fino a 2000 etichette)
python run.py --model mlp --nStart 100 --nQuery 100 --nEnd 2000 --data MNIST --alg badge

# Confronto con baseline (es. Margin Sampling o CoreSet) su SVHN con ResNet-18
python run.py --model resnet --nQuery 1000 --data SVHN --alg marg
python run.py --model resnet --nQuery 1000 --data SVHN --alg coreset

# BAIT con MLP su dataset OpenML ID 6 (richiede oml/data_6.pk già presente)
python run.py --model mlp --nQuery 10000 --did 6 --alg bait
```

### Formato dell'output su `stdout`
Ogni esecuzione stampa i parametri, le dimensioni dei pool, il nome del dataset e della strategia, e a ogni round una riga nel formato atteso da `agg_results.py`:
```text
100	testing accuracy 0.2415
Round 1
1100	testing accuracy 0.4832
Round 2
2100	testing accuracy 0.5910
...
```

Prima di tutto un punto fondamentale sull'hardware di Kaggle: **così com'è scritto, il codice usa solo 1 delle due T4 per singola run**, perché chiama `.cuda()` senza `DataParallel`/`DDP`. Tuttavia puoi sfruttare entrambe le GPU lanciando **2 run diverse in parallelo** (es. due algoritmi o due repliche) con `CUDA_VISIBLE_DEVICES=0` e `CUDA_VISIBLE_DEVICES=1`, raddoppiando il throughput.

La durata di una singola run varia moltissimo in base a **modello**, **dataset**, **`nQuery` / `nEnd` (numero di round)** e **algoritmo**, soprattutto perché [Strategy.train()](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/strategy.py#L48-L85) **resetta la rete da zero a ogni round** e addestra con `Adam(lr=1e-4)` e gradient clamping (`±0.1`) finché non raggiunge il **99% di training accuracy**.

### Stime indicative per singola run (su 1× T4 di Kaggle, `--aug 0`)

| Configurazione (`--data`, `--model`, `--alg`) | Parametri budget | Round | Tempo stimato (1 run) | Note principali |
|---|---|---:|---|---|
| **MNIST** + `mlp` + `badge` / `rand` / `marg` | `nQuery=100`, `nEnd=10000` | ~100 | **10 – 25 min** | Rete molto piccola (~100k param.), query veloce |
| **MNIST** + `mlp` + `badge` | `nQuery=1000`, `nEnd=50000` | ~50 | **15 – 35 min** | Bottleneck lieve su `rv_discrete` in `badge` |
| **CIFAR10 / SVHN** + `resnet` + `badge` | `nQuery=1000`, `nEnd=15000` (`--rounds 16`) | 15 | **15 – 35 min** | Ideale per test/progetti (dove l'AL fa la differenza) |
| **CIFAR10** + `resnet` + `badge` | `nQuery=1000`, `nEnd=50000` (tutto il dataset) | 50 | **1.5 – 3.5 ore** | `ResNet18` nel repo è leggera (canali 16-32-64-128, ~0.7M param.), ma verso 30k–50k servono ~80–150 epoche/round |
| **CIFAR10** + `resnet` + `badge` | `nQuery=100`, `nEnd=50000` | 500 | **15 – 30 ore** | **Sfora il limite di 12h di Kaggle**: ridurre `nEnd` (es. `5000–10000`) |
| **CIFAR10** + `vgg` + `marg` / `coreset` | `nQuery=1000`, `nEnd=50000` | 50 | **4 – 8 ore** | VGG16 (~15M param.) è 3–5× più lenta di ResNet18 *(e `badge` crasha su `vgg` per il bug `self.clf.linear`)* |
| **CIFAR10** + `resnet` + `bait` | `nQuery=1000`, `nEnd=50000` | 50 | **6 – 12+ ore** | La fase di query (`2K` forward + `K` pruning con Fisher) impiega minuti a round; alto uso VRAM (vicino ai 16 GB della T4, OOM probabile su `vgg`) |
| Qualsiasi + `baseline` (k-DPP) | `nQuery=1000` | 50 | **Molte ore / impraticabile** | MCMC su matrici $1000 \times 1000$ in NumPy su CPU |

---

### Fattori che possono far esplodere i tempi
1. **Data augmentation (`--aug 1` su CIFAR-10)**: il criterio `while accCurrent < 0.99` diventa molto difficile da soddisfare con crop/flip casuali su decine di migliaia di immagini; i tempi possono moltiplicarsi di 3–5× o bloccarsi in loop lunghissimi.
2. **Dimensione del batch `nQuery` rispetto a `nEnd`**: passare da `nQuery=1000` a `nQuery=100` a parità di `nEnd` fa **10× più round** (e quindi ~10× più training completi da zero).
3. **Collo di bottiglia CPU in `badge_sampling.py`**: alla riga 70 di [badge_sampling.py](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/badge_sampling.py#L70-L71), `stats.rv_discrete(...)` viene ricostruito da zero a ogni campione estratto nel batch (~10–20s/round con `nQuery=1000`, ~2–3 min/round con `nQuery=10000`).

### Consigli pratici per Kaggle (limite 12h/sessione, ~30h/settimana)
- **Sfrutta le 2 T4 in parallelo** lanciando due esperimenti insieme in una cella bash:
  ```bash
  CUDA_VISIBLE_DEVICES=0 python run.py --model resnet --data CIFAR10 --nQuery 1000 --nEnd 20000 --alg badge > out_badge.txt 2>&1 &
  CUDA_VISIBLE_DEVICES=1 python run.py --model resnet --data CIFAR10 --nQuery 1000 --nEnd 20000 --alg rand  > out_rand.txt  2>&1 &
  wait
  ```
- **Fai prima un dry-run veloce** con `--rounds 4` (~2–5 minuti) per misurare il tempo reale per round e verificare prima i piccoli fix d'ambiente su Kaggle (in particolare rimuovere `import torchfile` e gli import interni di `sklearn` non usati in [badge_sampling.py](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/badge_sampling.py) e [bait_sampling.py](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/bait_sampling.py)).
- Se vuoi velocizzare senza cambiare la logica: sostituire `stats.rv_discrete` in [badge_sampling.py](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/badge_sampling.py#L70-L71) con `np.random.choice(len(Ddist), p=Ddist)` e portare `num_workers` a `2` nei loader di [run.py](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/run.py#L61-L82).

Se hai già in mente una configurazione precisa (dataset, modello, algoritmo e budget), posso darti una stima ancora più mirata e dirti se conviene ottimizzare qualche pezzo prima di lanciarla.

[scripts/agg_results.py](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/scripts/agg_results.py) **non velocizza il training**, ma ti fa risparmiare moltissimo tempo nella fase di **analisi e creazione dei grafici per la relazione**: invece di fare grafici a mano per ogni esperimento, legge automaticamente tutti i file `output.txt` delle tue run e genera in un colpo solo i PDF pronti stile paper:
- **Learning curves** (accuratezza media ± errore standard al variare del numero di etichette, sia `full` che `highlight`);
- **Matrici di confronto statistico** (`comp_matrix_*.pdf`, t-test a coppie con $p < 0.05$ tra tutti gli algoritmi);
- **CDF dell'errore normalizzato** (`cdf_*.pdf`, confronto rispetto a `rand`);
- **Count plots** (`count_*.pdf`, per controllare al volo quante repliche hai completato per ogni configurazione).

---

### Come impostare il flusso di lavoro per sfruttarlo al massimo

#### 1. Salva sempre l'output delle run su file (già nel formato atteso)
Quando lanci le run su Kaggle (anche **2 in parallelo sulle due T4**), salva sempre lo `stdout` dentro una struttura di cartelle compatibile con lo script:

```text
/kaggle/working/results/
├── pull_list.txt                                      # contiene: run_1 \n run_2
├── run_1/                                             # replica 1
│   ├── expt_result_CIFAR10_badge_1000_rn_1/output.txt
│   ├── expt_result_CIFAR10_rand_1000_rn_1/output.txt
│   └── expt_result_CIFAR10_coreset_1000_rn_1/output.txt
└── run_2/                                             # replica 2 (servono >=2 repliche per i t-test)
    ├── expt_result_CIFAR10_badge_1000_rn_2/output.txt
    └── ...
```

Esempio pratico su Kaggle (2 T4 in parallelo che scrivono già nei path giusti):
```bash
%%bash
cd /kaggle/working/badge
mkdir -p ../results/run_1/expt_result_CIFAR10_badge_1000_rn_1
mkdir -p ../results/run_1/expt_result_CIFAR10_rand_1000_rn_1

CUDA_VISIBLE_DEVICES=0 python run.py --model resnet --nQuery 1000 --nStart 100 --nEnd 20000 --data CIFAR10 --alg badge > ../results/run_1/expt_result_CIFAR10_badge_1000_rn_1/output.txt 2>&1 &
CUDA_VISIBLE_DEVICES=1 python run.py --model resnet --nQuery 1000 --nStart 100 --nEnd 20000 --data CIFAR10 --alg rand  > ../results/run_1/expt_result_CIFAR10_rand_1000_rn_1/output.txt  2>&1 &
wait
```

#### 2. Lancia lo script per generare tutti i grafici
```bash
# Prima volta (ovr_cache=1 legge i .txt e crea cache.p)
python scripts/agg_results.py results pull_list.txt output_figs 1 0

# Volte successive (ovr_cache=0 carica subito da cache.p)
python scripts/agg_results.py results pull_list.txt output_figs 0 0
```

---

### Attenzione: 5 dettagli/bug in `scripts/agg_results.py` da sapere prima di lanciarlo
Guardando il codice di [scripts/agg_results.py](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/scripts/agg_results.py), così com'è **non parte subito** senza qualche piccolo ritocco:

1. **Manca `param_utils.py`** ([riga 7](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/scripts/agg_results.py#L7)): importa `param_to_str_fn`, `param_to_str_t`, `t_fn`, ma il file non è presente nella repo (vanno ricreate quelle 3 piccole funzioni).
2. **Trappola nella regex delle cartelle** ([riga 66](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/scripts/agg_results.py#L66)): usa `"_.*_(.*)_(.*)_(\d+)_([^_]*)_"` che pretende un **underscore dopo il nome del modello** (es. `expt_result_CIFAR10_badge_1000_rn_1/output.txt`, **non** `..._rn/output.txt` come scritto in [scripts/readme.md](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/scripts/readme.md)).
3. **Vincoli hardcoded su nomi e parametri**:
   - Si aspetta `rn` (non `resnet`) per le matrici/CDF ([riga 228](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/scripts/agg_results.py#L228));
   - Richiede `--nStart 100` ([riga 51](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/scripts/agg_results.py#L51): scarta ogni riga con `(samples - 100) % nQuery != 0`);
   - Richiede sempre almeno una run di `rand` per calcolare le CDF, i tagli `highlight` e i checkpoint delle matrici;
   - Non include `bait` nei dizionari `algs`/`name_dict`/`color_dict` ([riga 506](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/scripts/agg_results.py#L506)).
4. **Repliche minime**: i t-test nelle matrici di confronto girano solo se hai **almeno 2 repliche** (`run_1`, `run_2`, ...) per algoritmo ([riga 299](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/scripts/agg_results.py#L299)).
5. **Compatibilità `pandas`/`matplotlib` recenti**: lo script è del 2020 e usa sintassi datate (es. `groupby(['Alg'])`, `figlegend.legend(..., 'center')`) che sulle versioni moderne danno errore.

Se vuoi, posso sistemare subito [scripts/agg_results.py](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/scripts/agg_results.py) e creare `scripts/param_utils.py` (aggiungendo supporto per `bait`, `resnet`, `pandas`/`matplotlib` moderni e regex pulita), così ti basta raccogliere i `.txt` da Kaggle e generare tutti i grafici con un solo comando. Vuoi che lo faccia?
---

## 6. Bug Noti, Criticità e Limitazioni Tecniche

Questa sezione raccoglie tutte le criticità reali individuate dall'analisi riga per riga del codice, fondamentali se devi eseguire, modificare o estendere la repository:

1. **GPU CUDA obbligatoria (hardcoded)**
   - In [`strategy.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/strategy.py) e [`bait_sampling.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/bait_sampling.py), `.cuda()` è chiamato ovunque senza verificare `torch.cuda.is_available()` (in `Strategy.__init__` riga 22 la variabile locale `use_cuda` viene definita ma mai utilizzata). Per eseguire su CPU è necessario introdurre un `device` dinamico.

2. **Dipendenze fantasma / import obsoleti in `query_strategies/`**
   - [`badge_sampling.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/badge_sampling.py#L14), [`bait_sampling.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/bait_sampling.py#L15) e [`baseline_sampling.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/baseline_sampling.py#L14) contengono `import torchfile` (libreria legacy Lua Torch, **mai usata**).
   - Gli stessi file importano anche simboli interni/rimossi nelle versioni recenti di `scikit-learn` (es. `sklearn.utils.sparsefuncs_fast`, `FLOAT_DTYPES`), anch'essi **inutilizzati**. Conviene rimuovere gli import superflui su ambienti Python/sklearn moderni.

3. **Bug di `BadgeSampling` con `--model vgg` e `--model lin`**
   - `BadgeSampling.query()` chiama `self.get_embedding(..., return_probs=True)`.
   - Alla riga 308 di [`strategy.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/strategy.py#L308), `get_embedding` accede a `self.clf.linear.out_features`.
   - Funziona con `mlpMod` e `ResNet18` (che espongono `self.linear`), ma solleva **`AttributeError`** con `VGG16` (il layer si chiama `self.classifier`) e con `linMod` (si chiama `self.lm`).

4. **Bug di `FashionMNIST` con `DataHandler1`**
   - In [`run.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/run.py#L220-L221), `X_tr` viene convertito da `torch.Tensor` a `np.ndarray`.
   - Tuttavia, [`dataset.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dataset.py#L59-L60) associa `FashionMNIST` a `DataHandler1`, che alla [riga 77](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dataset.py#L77) chiama `x.numpy()` su `x` (che è già `np.ndarray`), causando `AttributeError`. (`MNIST` usa invece `DataHandler3` e non ha questo problema.)

5. **Incompatibilità di canali/dimensioni tra `MNIST`/`FashionMNIST` e `resnet`/`vgg`**
   - `ResNet18` e `VGG16` assumono immagini RGB `3×32×32` e `num_classes=10` fissi. Su `MNIST`/`FashionMNIST` (`1×28×28`) vanno usati `--model mlp` o `--model lin`, oppure vanno adattati i layer convoluzionali.

6. **Criterio di arresto del training (`while accCurrent < 0.99`) e parametri ignorati**
   - In [`strategy.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/strategy.py#L54-L80), `n_epoch` e `optimizer_args` di `args_pool` vengono ignorati: la rete si addestra finché non raggiunge 99% di training accuracy.
   - Con `--aug 1`, dataset rumorosi o modelli lineari, raggiungere il 99% può essere lentissimo o impossibile. Inoltre il check di early stopping per il modello lineare controlla `self.args['modelType'] == 'linear'` (riga 80), ma `run.py` accetta `--model lin`, rendendo quel ramo irraggiungibile!
   - `weight_reset` resetta `nn.Conv2d` e `nn.Linear`, ma non chiama esplicitamente `reset_parameters()` sui layer `nn.BatchNorm2d`.

7. **File mancanti per OpenML e per `scripts/agg_results.py`**
   - La directory `oml/` con i file `data_<did>.pk` non è nella repository (e `import openml` è commentato in `run.py:6`).
   - [`scripts/agg_results.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/scripts/agg_results.py#L7) importa `from param_utils import param_to_str_fn, param_to_str_t, t_fn`, ma il file `param_utils.py` non è presente nella repository.

8. **Bug nei moduli secondari (non usati da `run.py`)**
   - [`strategy.py:282-283`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/strategy.py#L282-L283) (`predict_prob_dropout`): calcola `prob = F.softmax(out, dim=1)` ma poi accumula `out.cpu().data` (i logits grezzi) al posto di `prob`.
   - [`margin_sampling_dropout.py:12`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/margin_sampling_dropout.py#L12): contiene un `pdb.set_trace()` dimenticato (senza nemmeno `import pdb`).
   - [`adversarial_deepfool.py:41-42`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/adversarial_deepfool.py#L41-L42): manca l'aggiornamento `value_l = value_i` all'interno del confronto per trovare la classe più vicina.

9. **Deprecazioni PyTorch/Torchvision e riproducibilità**
   - [`dataset.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dataset.py#L22-L34) usa `.train_data`/`.train_labels`/`.test_data`/`.test_labels` (deprecati in `torchvision` moderno a favore di `.data`/`.targets`).
   - Non è impostato alcun random seed (`np.random.seed`, `torch.manual_seed`), quindi ogni run produce risultati diversi per design (pensato per calcolare media e deviazione standard su più repliche).
