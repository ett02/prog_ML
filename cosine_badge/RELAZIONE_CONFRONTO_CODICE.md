# Relazione Tecnica: Confronto tra Implementazione Originale e Variante *Weighted Cosine BADGE*

> Analisi dettagliata, con spiegazione del codice riga per riga, delle differenze architetturali, matematiche e implementative tra:
> 1. **[`query_strategies/badge_sampling.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/badge_sampling.py)** vs **[`cosine_badge/samplers.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/cosine_badge/samplers.py)**
> 2. **[`run.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/run.py)** vs **[`cosine_badge/run_cosine_experiment.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/cosine_badge/run_cosine_experiment.py)**

---

## 1. Premessa Architetturale: Approccio "Zero-Touch"

L'intera estensione dedicata alla variante **Weighted Cosine BADGE** ($\alpha$-BADGE) è stata progettata seguendo il principio **non invasivo ("Zero-Touch")**: nessun file della repository originale (`run.py`, `dataset.py`, `resnet.py`, `vgg.py`, `query_strategies/*`) è stato modificato. Tutti i nuovi componenti sono confinati nella directory `cosine_badge/` e riutilizzano i moduli originali dall'esterno.

```mermaid
flowchart LR
    subgraph ORIG["Codice Originale (Intatto)"]
        R1["run.py\n(284 righe)"]
        S0["query_strategies/strategy.py\n(classe base Strategy)"]
        B1["query_strategies/badge_sampling.py\n(105 righe — solo Euclidea)"]
        R1 --> B1
        B1 --> S0
    end

    subgraph NEW["Nuova Estensione (cosine_badge/)"]
        R2["cosine_badge/run_cosine_experiment.py\n(379 righe)"]
        B2["cosine_badge/samplers.py\n(436 righe — Base + Cosine alpha)"]
        R2 --> B2
        B2 -. "importlib diretto\n(salta __init__.py)" .-> S0
    end
```

---

## 2. Parte I — Confronto tra `query_strategies/badge_sampling.py` e `cosine_badge/samplers.py`

### 2.1 Tabella comparativa sintetica

| Aspetto | [`query_strategies/badge_sampling.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/badge_sampling.py) (Originale) | [`cosine_badge/samplers.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/cosine_badge/samplers.py) (Nuovo) |
|---|---|---|
| **Dimensione** | 105 righe | 436 righe |
| **Dipendenze / Import** | 43 righe di import legacy inutilizzati (`torchfile`, moduli interni rimossi di `sklearn`) | Solo stdlib + `numpy`, `torch`; carica `Strategy` con `importlib` evitando `query_strategies/__init__.py` |
| **Classi definite** | 1 sola classe: `BadgeSampling` | 3 classi: `BadgeMetricsBase`, `EuclideanBadgeInstrumented`, `CosineBadgeSampling` |
| **Device GPU/CPU** | Eredita `.cuda()` hardcoded da `Strategy` | Rilevazione automatica `cuda` (NVIDIA/ROCm) con fallback `cpu` |
| **Compatibilità modelli** | Eredita `Strategy.get_embedding`: crasha con `VGG` (`self.classifier`) e `linMod` (`self.lm`) | Override di `get_embedding` basato su `self.n_classes`: funziona con `mlp`, `resnet`, `vgg`, `lin` |
| **Training (`train`)** | Eredita loop infinito `while acc < 0.99` senza ritorno epoche | Aggiunge `max_epochs=300`, `patience=50` (se `acc >= 0.90`), fix `'lin'`/`'linear'`, ritorna numero epoche |
| **Metrica nel `k-means++`** | Solo **Distanza Euclidea** al quadrato $\|g_x - c\|_2^2$ | Sia **Euclidea** (`EuclideanBadgeInstrumented`) sia **Coseno Pesata** $(1 - \cos\theta(g_x, c))\cdot\|g_x\|_2^\alpha$ (`CosineBadgeSampling`) |
| **Scelta 1° centro** | Sempre deterministica: `argmax(\|g_x\|^2)` | Configurabile: `'prob'` ($P_1 \propto \|g_x\|^\alpha$, coerente anche per $\alpha=0$) o `'argmax'` |
| **Campionamento discreto** | `scipy.stats.rv_discrete` ricostruito a ogni iterazione (lento + rigoroso su `sum == 1`) | `np.random.choice(m, p=...)` in `float64` (~10× più veloce) con fallback se somma pesi = 0 |
| **Stabilità numerica** | `assert np.min(dist) / np.max(dist) > -1e-4` su sottrazione di norme al quadrato | `np.divide(..., where=...)` per norme nulle; normalizzazione `grad_norms / max_norm` anti-overflow per $\alpha$ grandi |
| **Metriche interne** | Nessuna (solo `print(len(mu), sum(D2))` su stdout) | 14 metriche salvate in `self.last_query_stats` (norma, guadagno incertezza, coseno medio, collinearità, bilanciamento classi) |

---

### 2.2 Spiegazione del codice originale: `query_strategies/badge_sampling.py`

Il file originale è compatto e implementa unicamente il campionamento BADGE euclideo ottimizzato tramite il trucco di fattorizzazione di Zhang et al. (2023).

1. **Import legacy (righe 1–43)**:
   Contiene oltre 35 import residui di versioni precedenti (in particolare `import torchfile` alla riga 14 e decine di moduli interni di `sklearn` come `sklearn.utils.sparsefuncs_fast` alla riga 32). In realtà il file usa soltanto `numpy`, `scipy.stats` e `.strategy.Strategy`, ma questi import non rimossi causano errori immediati su ambienti Python/Kaggle moderni.

2. **Distanza euclidea fattorizzata — `distance(X1, X2, mu)` (righe 46–56)**:
   Poiché il gradient embedding $g_x = \tilde{p}_x \otimes z_x$ è un prodotto esterno tra il vettore residuo di probabilità $\tilde{p}_x \in \mathbb{R}^C$ (`X1`) e l'embedding del penultimo strato $z_x \in \mathbb{R}^d$ (`X2`), la funzione calcola la distanza euclidea da un centro $\mu = (Y_1, Y_2)$ senza mai allocare vettori di dimensione $C \cdot d$:
   ```python
   dist = X1_norm_square * X2_norm_square + Y1_norm_square * Y2_norm_square - 2 * (X1_vec @ Y1_vec) * (X2_vec @ Y2_vec)
   assert np.min(dist) / np.max(dist) > -1e-4
   dist = np.sqrt(np.clip(dist, a_min=0, a_max=None))
   ```
   Corrisponde esattamente a $\sqrt{\|g_x\|_2^2 + \|c\|_2^2 - 2\langle g_x, c\rangle}$. Poiché sottrae quantità potenzialmente grandi in `float32`, verifica con un `assert` che eventuali valori negativi dovuti a errori di arrotondamento siano trascurabili prima di applicare `np.clip`.

3. **Selezione incrementale `k-means++` — `init_centers(...)` (righe 59–77)**:
   - **Primo passo (`len(chosen) == 0`, righe 60–64)**: seleziona deterministicamente il punto con norma del gradient embedding massima (`np.argmax(X1[1] * X2[1])`) e inizializza il vettore `D2` delle distanze minime da quel centro.
   - **Passi successivi (righe 65–73)**: calcola la distanza `newD` dall'ultimo centro aggiunto `mu[-1]`, aggiorna il minimo per ogni punto (`D2 = np.minimum(D2, newD)`), azzera i punti già scelti (`D2[chosen_list] = 0`) e campiona il nuovo indice con probabilità proporzionale a $D^2$ creando ogni volta un oggetto `scipy.stats.rv_discrete`.
   - Alla riga 76 stampa `len(mu)` e `sum(D2)` su stdout a ogni singolo campione selezionato.

4. **Metodo `BadgeSampling.query(n)` (righe 80–105)**:
   - Estrae gli indici non etichettati `idxs_unlabeled` e chiama `self.get_embedding(..., return_probs=True)` per ottenere `embs` ($Z$) e `probs` ($P$).
   - Trasforma `probs` nel vettore residuo della cross-entropy rispetto alla pseudo-etichetta $\hat{y} = \arg\max_c p_c$ (righe 98–101):
     ```python
     max_inds = np.argmax(probs, axis=-1)
     probs = -1 * probs
     probs[np.arange(m), max_inds] += 1
     ```
     Ottenendo così $\tilde{p}_c(x) = 1 - p_c(x)$ per $c = \hat{y}$ e $\tilde{p}_c(x) = -p_c(x)$ per $c \neq \hat{y}$.
   - Precalcola le norme al quadrato `emb_norms_square` e `prob_norms_square` e invoca `init_centers` per `n` volte, restituendo `idxs_unlabeled[chosen_list]`.

---

### 2.3 Spiegazione del nuovo codice: `cosine_badge/samplers.py`

Il nuovo modulo riproduce integralmente la logica di BADGE ma la generalizza, la rende stabile e la strumenta per il confronto scientifico tra distanza euclidea e distanza coseno pesata.

#### A. Caricamento isolato di `Strategy` (righe 28–36)
In Python, scrivere `from query_strategies.strategy import Strategy` esegue prima `query_strategies/__init__.py`, il quale importa tutti i 17 file della cartella (inclusi `badge_sampling.py` e `bait_sampling.py` con `import torchfile`). Per evitare qualsiasi modifica ai file originali, `samplers.py` carica direttamente il singolo file `strategy.py`:
```python
_STRAT_PATH = os.path.join(_REPO_ROOT, 'query_strategies', 'strategy.py')
_spec = importlib.util.spec_from_file_location('_orig_strategy_module', _STRAT_PATH)
_orig_strategy_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_orig_strategy_mod)
Strategy = _orig_strategy_mod.Strategy
```

#### B. Classe base comune `BadgeMetricsBase(Strategy)` (righe 39–279)
Fornisce l'infrastruttura condivisa sia al sampler euclideo sia a quello coseno:
- **Training controllato e portabile (righe 56–122)**:
  - Usa `self.device` (CUDA/ROCm/CPU) al posto di `.cuda()`.
  - Mantiene invariati l'ottimizzatore (`Adam`, `weight_decay=0`), il gradient clamping a `[-0.1, 0.1]` e il reset dei pesi di `Conv2d` e `Linear` (usando `deepcopy(self.net)` per non sporcare il template).
  - Introduce **due protezioni contro i loop lunghissimi** su dataset ambigui come `FashionMNIST`:
    ```python
    if acc_current > best_acc + 1e-4:
        best_acc = acc_current
        attempts = 0
    else:
        attempts += 1
    ...
    if patience > 0 and attempts >= patience and acc_current >= 0.90:
        break
    if max_epochs > 0 and epoch >= max_epochs:
        break
    ```
    Se la training accuracy ha già superato il 90% e non migliora di almeno `1e-4` per `patience` epoche consecutive (default `50`), o raggiunge `max_epochs` (default `300`), l'addestramento si arresta restituendo il numero di epoche effettuate. Corregge anche il bug originale sul controllo del modello lineare (`model_type in ('lin', 'linear')`).
- **Fix di `get_embedding` e `predict_prob` (righe 124–161)**:
  Sostituisce `self.clf.linear.out_features` (che crashava su `VGG16` e `linMod`) con `self.n_classes`, precalcolato dal vettore `self.Y`.
- **Estrazione fattorizzata unificata — `_extract_unlabeled_factors()` (righe 163–200)**:
  Calcola in precisione `float64` sia i vettori grezzi (`embs`, `res_probs`, norme al quadrato) sia le norme esatte dei gradienti `grad_norms = np.sqrt(prob_norms_sq * emb_norms_sq)` e i **versori unitari** $\hat{p}_x = \tilde{p}_x / \|\tilde{p}_x\|_2$ e $\hat{z}_x = z_x / \|z_x\|_2$ tramite `np.divide(..., where=...)` (impedendo divisioni per zero quando un punto ha norma nulla).
- **Calcolo delle metriche geometriche sul batch — `_compute_batch_stats()` (righe 202–279)**:
  Dato il batch selezionato `sel` di dimensione $K$, calcola **14 metriche** salvate in `self.last_query_stats`:
  - *Incertezza*: `grad_norm_sel_mean`, `grad_norm_pool_mean`, `uncertainty_gain_ratio` ($\frac{\mathbb{E}_{x\in B}\|g_x\|}{\mathbb{E}_{u\in \mathcal{U}}\|g_u\|}$), `conf_sel_mean`, `entropy_sel_mean`, `query_error_rate` (% di punti scelti su cui il modello attuale sbagliava predizione).
  - *Diversità direzionale e ridondanza collineare*: sfrutta l'identità di Kronecker per costruire la matrice $K \times K$ delle similarità coseno tra tutti i gradient embeddings nel batch:
    ```python
    cos_mat = np.clip((p_sel @ p_sel.T) * (z_sel @ z_sel.T), -1.0, 1.0)
    sum_off_diag = float(np.sum(cos_mat) - np.trace(cos_mat))
    mean_cos_dist = float(1.0 - sum_off_diag / (k * (k - 1)))
    np.fill_diagonal(cos_mat, -np.inf)
    max_sims = np.max(cos_mat, axis=1)
    max_nb_cos_sim = float(np.mean(max_sims))
    frac_collinear_09 = float(np.mean(max_sims > 0.9))
    ```
    Per batch molto grandi ($K > 2500$, righe 243–258) evita di allocare la matrice $K \times K$ usando l'identità di Frobenius $\|\hat{P}^\top \hat{Z}\|_F^2 = \sum_{i,j} \cos\theta(g_i, g_j)$ per la media e un ciclo a blocchi (`chunk = 512`) per il massimo vicino.
  - *Copertura di classe*: `batch_unique_classes` e `batch_class_balance` (entropia di Shannon normalizzata in $[0, 1]$ sulle classi reali del batch).

#### C. `EuclideanBadgeInstrumented` (righe 282–340)
Implementa esattamente lo stesso criterio di `BadgeSampling` (primo centro `argmax(\|g_x\|^2)`, distanza euclidea fattorizzata `_euclidean_distance`, estrazione $\propto D^2$), ma:
1. sostituisce `scipy.stats.rv_discrete` con `np.random.choice(m, p=d2 / s_d2)` (molto più rapido e privo di errori di tolleranza sulla somma);
2. gestisce il caso limite `s_d2 == 0` con fallback uniforme tra gli indici non ancora scelti;
3. chiama `self._compute_batch_stats(...)` a fine `query()` così da produrre esattamente le stesse colonne di `CosineBadgeSampling`.

#### D. `CosineBadgeSampling` (righe 343–436)
È l'implementazione della variante proposta ($w_\alpha(x) = \min_{c \in S}(1 - \cos\theta(g_x, c)) \cdot \|g_x\|_2^\alpha$):

1. **Precalcolo numericamente stabile dei pesi di incertezza (righe 378–387)**:
   ```python
   valid_mask = grad_norms > 1e-12
   max_norm = float(np.max(grad_norms)) if np.any(valid_mask) else 1.0
   if self.alpha == 0.0:
       u_weights = np.where(valid_mask, 1.0, 0.0)
   else:
       scaled_norms = np.where(valid_mask, grad_norms / max_norm, 0.0)
       u_weights = scaled_norms ** self.alpha
   ```
   - I punti con $\|g_x\|_2 \le 10^{-12}$ hanno direzione indefinita e ricevono peso `0` anche per $\alpha = 0$.
   - Dividere per `max_norm` porta le norme in $[0, 1]$ prima di elevarle a `self.alpha`: matematicamente la distribuzione di probabilità $P_\alpha(x) = \frac{w_\alpha(x)}{\sum_u w_\alpha(u)}$ è **identica** (il fattore $M^\alpha$ si elide tra numeratore e denominatore), ma impedisce overflow/underflow per valori grandi come $\alpha = 8$.

2. **Selezione del 1° centro (righe 394–406)**:
   - Con `first_center='prob'` (default), estrae il primo punto con probabilità proporzionale a `u_weights` ($P_1(x) \propto \|g_x\|_2^\alpha$): in questo modo $\alpha=0$ campiona il primo centro in modo uniforme, e al crescere di $\alpha$ la distribuzione si concentra progressivamente sul punto a norma massima.
   - Con `first_center='argmax'`, replica il comportamento deterministico di BADGE base (`argmax(grad_norms)`) quando $\alpha > 0$.

3. **Aggiornamento incrementale della distanza coseno e campionamento (righe 404–429)**:
   ```python
   # Passo di campionamento (step >= 1)
   weights = min_cos_dist * u_weights
   weights[chosen_list] = 0.0
   ind = int(np.random.choice(m, p=weights / np.sum(weights)))

   # Aggiornamento della distanza coseno minima in O(m*(C+d))
   cos_sim = (p_hat @ p_hat[ind]) * (z_hat @ z_hat[ind])
   new_cos_dist = np.clip(1.0 - cos_sim, 0.0, 2.0)
   min_cos_dist = np.minimum(min_cos_dist, new_cos_dist)
   ```
   Grazie alla fattorizzazione $\cos\theta(g_x, c) = \langle\hat{p}_x, \hat{p}_c\rangle \cdot \langle\hat{z}_x, \hat{z}_c\rangle$, ogni passo ha complessità $O(m(C+d))$ identica a Zhang et al., ma separa in modo esplicito il fattore angolare `min_cos_dist` $\in [0, 2]$ dal fattore di incertezza `u_weights`. Se tutti i candidati rimanenti risultano collineari o a peso nullo (`w_sum == 0`), applica un fallback a due stadi (solo angolare $\to$ uniforme).

---

## 3. Parte II — Confronto tra `run.py` e `cosine_badge/run_cosine_experiment.py`

### 3.1 Tabella comparativa sintetica

| Aspetto | [`run.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/run.py) (Originale) | [`cosine_badge/run_cosine_experiment.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/cosine_badge/run_cosine_experiment.py) (Nuovo) |
|---|---|---|
| **Dimensione** | 284 righe (codice top-level, senza `main()`) | 379 righe (strutturato con `build_parser()` e `main()`) |
| **Strategie gestite** | 9 algoritmi (`rand`, `badge`, `bait`, `conf`, `marg`, `entropy`, `coreset`, `albl`, `baseline`) | Focalizzato sul confronto `euclidean` (BADGE Base) vs `cosine` ($\alpha$-BADGE) |
| **Import critici** | Importa tutte le 17 strategie da `query_strategies` (innesca `import torchfile`) | Importa solo `cosine_badge` (zero dipendenze rotte, auto-aggiunge `_REPO_ROOT` a `sys.path`) |
| **Dataset e bugfix** | Vision + OpenML `.pk`; `FashionMNIST` crasha (`DataHandler1` chiama `x.numpy()` su `ndarray`) | Vision (`MNIST`, `FashionMNIST`, `SVHN`, `CIFAR10`); include `_SafeGrayscaleHandler` che risolve `FashionMNIST` |
| **Validazione modello/dati** | Controlla solo OpenML + `mlp`; su `MNIST`+`resnet` crasha a runtime con errore di shape | Verifica subito all'avvio la compatibilità canali/dimensioni (`MNIST`/`FashionMNIST` vs `resnet`/`vgg`) |
| **Velocità DataLoader** | `num_workers=1` (spawn/teardown a ogni epoca) + conversione `PIL.Image` a ogni epoca | `num_workers=0` di default + **`_precompute_tensors` / `_FastTensorHandler`** quando `--aug 0` (~10–15× più veloce) |
| **Gestione percorsi Kaggle** | Default relativi fissi (`--path data`), nessun salvataggio risultati | Auto-rileva `/kaggle/working`: dataset in `/tmp/badge_data`, risultati in `/kaggle/working/cosine_results` |
| **Riproducibilità / Seed** | Nessun seed impostato: ogni run parte da un `nStart` diverso | **Seed accoppiato per replica** (`1000 + rep` di default): Round 0 identico tra BADGE Base e tutti gli $\alpha$ |
| **Metriche valutate** | Solo **Test Accuracy** (`strategy.predict`) | **Test Accuracy, Cross-Entropy Loss, Macro Precision, Macro Recall, Macro F1, Confusion Matrix** + **14 metriche interne** + **tempi & epoche** |
| **Persistenza su disco** | **Nessuna** (solo `print` su stdout; `acc` resta in RAM) | Salva `config.json`, `metrics.csv` (38 colonne con `flush()` per round), `confusion_matrix.npy` |
| **Semantica `--rounds`** | `if rd == (opts.rounds - 1): break` (off-by-one: `--rounds 5` esegue 4 query) | `if rd >= opts.rounds: break` (`--rounds 5` esegue esattamente 5 round di query) |

---

### 3.2 Spiegazione del codice originale: `run.py`

1. **Struttura monolitica e import (righe 1–28)**:
   Tutto il codice è scritto a livello globale (non incapsulato in `main()`). Le righe 22–27 importano l'intero catalogo da `query_strategies`, quindi anche lanciando `--alg rand` viene caricato `badge_sampling.py` con gli import rotti. Inoltre `from model import get_net` (riga 10) e `from scipy.stats import zscore` (riga 20) non vengono mai usati.

2. **Configurazione CLI e `args_pool` (righe 30–95)**:
   - Accetta `--alg`, `--did` (per OpenML), `--data`, `--model`, `--lr`, `--nStart`, `--nQuery`, `--nEnd`, `--nEmb`, `--rounds`, `--trunc`, `--aug`, `--dummy`.
   - Definisce in `args_pool` (righe 59–85) le trasformazioni per i 4 dataset vision, ma include anche campi `n_epoch` e `optimizer_args` che sono **residui inutilizzati** (perché `Strategy.train` usa sempre `Adam(lr=opts.lr)` e `while acc < 0.99`).
   - Imposta `'num_workers': 1` nei DataLoader, che nei loop a molte epoche su piccoli dataset introduce un forte overhead CPU di creazione/chiusura dei worker a ogni epoca.

3. **Caricamento dati e modelli (righe 98–222)**:
   - Supporta il caricamento di dataset tabulari OpenML da file pickle pre-salvati (`oml/data_<did>.pk`, righe 99–136) oppure dei 4 dataset vision tramite `get_dataset` e `get_handler` (righe 139–142).
   - Alla riga 220–221 converte `X_tr` da `torch.Tensor` a `np.ndarray`: questo fa funzionare `MNIST` (`DataHandler3`), ma rompe `FashionMNIST` perché `DataHandler1` in `dataset.py` invoca `x.numpy()` assumendo che `x` sia ancora un tensore.
   - Definisce inline `linMod` (righe 172–182) e `mlpMod` (righe 185–200) e istanzia il pool iniziale etichettato `idxs_lb` con `np.random.shuffle` **senza impostare alcun seed**.

4. **Loop di Active Learning e output (righe 255–283)**:
   - Al Round 0 e per ogni round `rd = 1..NUM_ROUND`:
     1. svuota la cache CUDA e il garbage collector;
     2. chiama `q_idxs = strategy.query(NUM_QUERY)` e aggiorna `idxs_lb`;
     3. richiama `strategy.train(verbose=False)` (ri-addestramento da zero);
     4. calcola le sole predizioni `P = strategy.predict(X_te, Y_te)` e l'accuratezza `acc[rd]`;
     5. stampa una sola riga su stdout (`<n_labeled>\ttesting accuracy <acc>`).
   - Non scrive alcun file su disco: se lo stdout non viene rediretto esternamente, tutti i dati vanno persi a fine esecuzione.

---

### 3.3 Spiegazione del nuovo codice: `cosine_badge/run_cosine_experiment.py`

1. **Portabilità dei path e rilevazione Kaggle (righe 23–25 e 41–43)**:
   Poiché lo script vive dentro la sottocartella `cosine_badge/`, aggiunge subito la cartella padre `_REPO_ROOT` a `sys.path` così gli import (`from dataset import ...`, `import resnet, vgg`, `from cosine_badge import ...`) funzionano indipendentemente dalla directory da cui viene lanciato Python. Inoltre rileva automaticamente l'ambiente Kaggle (`os.path.exists('/kaggle/working')`):
   - su Kaggle salva i dataset grezzi in `/tmp/badge_data` (mantenendo pulita la cartella Output `/kaggle/working`) e i risultati in `/kaggle/working/cosine_results`;
   - in locale usa `./data` e `./cosine_results`.

2. **Due `Dataset` helper non invasivi (righe 46–83 e 206–212)**:
   - **`_SafeGrayscaleHandler` (righe 66–83)**: replica `DataHandler1` di `dataset.py` controllando `arr = x if isinstance(x, np.ndarray) else x.numpy()`, risolvendo definitivamente il bug di `FashionMNIST` senza modificare `dataset.py`.
   - **`_precompute_tensors` e `_FastTensorHandler` (righe 46–63 e 206–212)**:
     ```python
     if opts.aug == 0:
         X_tr = _precompute_tensors(X_tr, Y_tr, raw_handler, args['transformTest'])
         X_te = _precompute_tensors(X_te, Y_te, raw_handler, args['transformTest'])
         handler = _FastTensorHandler
     ```
     Quando non c'è data augmentation stocastica (`--aug 0`), le trasformazioni `ToTensor() + Normalize()` sono deterministiche: applicarle **una sola volta all'avvio** trasforma `X_tr` e `X_te` in tensori `float32` pronti in memoria, eliminando milioni di conversioni `PIL.Image` su CPU durante le epoche di training e le estrazioni di embedding (riducendo drasticamente i tempi di esecuzione a parità matematica esatta dei dati).

3. **CLI strutturata e Seed Accoppiato per Replica (righe 86–150)**:
   - Espone i parametri specifici dello studio (`--variant {euclidean,cosine}`, `--alpha`, `--first_center`, `--rep`, `--seed`, `--max_epochs`, `--patience`, `--num_workers`, `--out_dir`, `--tag`).
   - Imposta automaticamente `effective_seed = (1000 + opts.rep)` se `--seed < 0`:
     ```python
     np.random.seed(effective_seed)
     torch.manual_seed(effective_seed)
     if torch.cuda.is_available():
         torch.cuda.manual_seed_all(effective_seed)
     ```
     Questo aspetto è **metodologicamente cruciale**: per una stessa replica (`rep=1`), `BADGE_Euclidean` e tutte le varianti `Cosine_a0..8` selezionano esattamente **gli stessi 100 punti iniziali `idxs_lb` e partono dallo stesso identico modello al Round 0**. Ogni differenza osservata dal Round 1 in poi è quindi attribuibile esclusivamente alla metrica di distanza (Euclidea vs Coseno Pesata), eliminando la varianza del campione iniziale.
   - Salva subito `config.json` nella cartella della run con l'intera configurazione risolta (inclusi `effective_seed` e `resolved_tag`).

4. **Valutazione multi-metrica in un solo passaggio — `evaluate_test()` (righe 285–292)**:
   Invece di chiamare `strategy.predict()` (che scarta i logits e restituisce solo le classi predette), invoca `strategy.predict_prob(X_te, Y_te, exp=False)` ottenendo i **logits grezzi** su tutto il test set in un unico forward pass, e calcola contemporaneamente:
   - `test_loss` (`F.cross_entropy`),
   - `test_acc`,
   - `precision_macro`, `recall_macro`, `f1_macro` (`precision_recall_fscore_support`),
   - `y_true` e `preds` (usati al termine del loop per salvare `confusion_matrix.npy`).

5. **Logging incrementale e persistente (righe 271–375)**:
   - Apre `metrics.csv` (38 colonne) con `csv.DictWriter` e richiama `cf.flush()` **al termine di ogni singolo round**: anche in caso di interruzione prematura della sessione, tutti i round completati restano salvati su disco.
   - A ogni round misura separatamente `query_time_s` (tempo di `strategy.query`) e `train_time_s` (tempo di `strategy.train`), unisce il dizionario `strategy.last_query_stats` nella riga CSV e stampa su stdout una riga compatta di monitoraggio (`testing accuracy`, `f1`, `cos_dist`, `max_sim`, `u_gain`, `q_time`, `tr_time`).
   - Usa la condizione `if opts.rounds > 0 and rd >= opts.rounds: break`, eliminando il difetto off-by-one di `run.py`.

---

## 4. Sintesi del Valore Aggiunto dell'Estensione

Riassumendo, le modifiche introdotte nei file di `cosine_badge/` rispondono a **tre obiettivi distinti**:
1. **Innovazione algoritmica**: separazione esplicita tra diversità direzionale ($1 - \cos\theta$) e incertezza ($\|g_x\|_2^\alpha$) mantenendo la stessa complessità $O(m(C+d))$ della fattorizzazione di Kronecker e garantendo stabilità numerica su tutto lo spettro di $\alpha \ge 0$.
2. **Rigore sperimentale**: seed accoppiati al Round 0 tra baseline e varianti, strumentazione identica su entrambi gli algoritmi (`EuclideanBadgeInstrumented` vs `CosineBadgeSampling`) e misura diretta delle proprietà geometriche del batch (`mean_pairwise_cosine_dist`, `max_neighbor_cosine_sim`, `frac_collinear_gt09`, `uncertainty_gain_ratio`, `batch_class_balance`).
3. **Ingegnerizzazione e riproducibilità**: isolamento totale dalla repository originale (zero modifiche ai file di partenza), correzione dei bug bloccanti (`torchfile`, `VGG`, `FashionMNIST`, `patience`), accelerazione tramite pre-calcolo dei tensori e salvataggio strutturato (`config.json`, `metrics.csv`, `confusion_matrix.npy`) pronto per `cosine_badge/analyze_cosine_badge.py`.
