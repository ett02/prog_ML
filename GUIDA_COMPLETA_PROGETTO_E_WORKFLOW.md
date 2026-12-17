# Guida Completa al Progetto BADGE — Architettura, Workflow del Codice e Panoramica dei 3 Esperimenti

Questo documento è il riferimento unico per comprendere **come è organizzato l'intero progetto**, **come gira il codice passo dopo passo** (dalla riga di comando su Kaggle fino ai grafici finali), e **che cosa fa, come funziona e cosa apporta ciascuno dei tre esperimenti implementati**.

---

## 1. Mappa della Repository: Codice Originale vs Nostre Estensioni

Una scelta progettuale chiave di tutto il lavoro è il principio **Zero-Touch**: **nessun file originale della repository BADGE/BAIT è stato modificato**. Tutto il nostro lavoro vive in quattro cartelle autonome che riutilizzano le parti utili del progetto originale (`Strategy`, `ResNet`, `VGG`) senza alterarle.

```text
badge/
├── [CODICE ORIGINALE — INALTERATO]
│   ├── run.py, dataset.py, model.py, resnet.py, vgg.py
│   ├── query_strategies/              # Strategy + 13 strategie originali (badge_sampling.py, ecc.)
│   └── scripts/agg_results.py         # Script originale di aggregazione
│
├── [DOCUMENTAZIONE GENERALE DEL PROGETTO]
│   ├── GUIDA_COMPLETA_PROGETTO_E_WORKFLOW.md   <-- Questo documento
│   ├── ANALISI_REPOSITORY.md                   <-- Analisi della repo originale
│   ├── CONFRONTO_RETI_NEURALI.md               <-- Pro/contro e parametri di lin/mlp/resnet/vgg
│   └── PIANO_OTTIMIZZAZIONE_E_REFACTORING.md   <-- Audit e design del pacchetto badge_common/
│
├── badge_common/                      # NUCLEO CONDIVISO (~930 LOC)
│   ├── __init__.py                    # Leggero (zero import eager di PyTorch)
│   ├── base_strategy.py               # UnifiedBadgeBase, full_weight_reset, loader importlib
│   ├── kmeans_pp.py                   # Motori k-means++: kronecker, dense, cosine
│   ├── data_models.py                 # Dataset torchvision, FastTensorDataset, modelli, eval
│   └── analysis_utils.py              # AULC, SE, salvataggio PDF/PNG, bande media±SE, ZIP
│
├── cosine_badge/                      # ESPERIMENTO 1: Distanza Coseno Pesata (alpha-BADGE)
│   ├── samplers.py                    # EuclideanBadgeInstrumented, CosineBadgeSampling
│   ├── run_cosine_experiment.py       # CLI runner
│   ├── analyze_cosine_badge.py        # Aggregazione + 6 grafici (incl. 1-vs-1)
│   └── KAGGLE_COSINE_PIPELINE.md, PIANO_VARIANTE_COSINE_BADGE.md, RELAZIONE_CONFRONTO_CODICE.md
│
├── warmstart_aug_badge/               # ESPERIMENTO 2: Warm-Start x Data Augmentation (2x2)
│   ├── warmstart_badge.py             # WarmColdBadgeSampling
│   ├── run_warmstart_badge.py         # CLI runner
│   ├── analyze_warmstart_badge.py     # Aggregazione + 5 grafici (incl. plasticità e speedup)
│   └── KAGGLE_WARMSTART_PIPELINE.md, PIANO_WARMSTART_AUG_BADGE.md, ANALISI_RISULTATI_ESPERIMENTO_2.md
│
└── dimred_cifar100_badge/             # ESPERIMENTO 3: Riduzione Dimensionale su CIFAR-100
    ├── dimred_samplers.py             # Exact, TopM, PCA (Matrix-Free RandSVD GPU), benchmark
    ├── run_dimred_experiment.py       # CLI runner + modalità --method benchmark
    ├── analyze_dimred_badge.py        # Aggregazione + 5 grafici (incl. spettro PCA e RAM)
    └── KAGGLE_DIMRED_PIPELINE.md, PIANO_DIMRED_CIFAR100_BADGE.md, ANALISI_RISULTATI_ESPERIMENTO_3.md
```

### Perché esiste `badge_common/`?
Inizialmente ogni cartella sperimentale era auto-contenuta, ma questo aveva generato circa **1.400 righe duplicate** tra i tre esperimenti e alcune incoerenze (ad esempio il mancato pre-calcolo dei tensori di valutazione in `cosine_badge` quando `aug=1`, o il reset incompleto dei layer `BatchNorm`). Centralizzando le parti comuni in [`badge_common/`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/badge_common), tutti e tre gli esperimenti condividono oggi lo stesso motore addestrativo, lo stesso caricamento dati, gli stessi algoritmi di seeding `k-means++` e le stesse utility di analisi, mentre ogni cartella sperimentale contiene **esclusivamente la logica scientifica specifica** di quell'esperimento.

---

## 2. Come Funziona il Workflow Completo del Codice (End-to-End)

Tutti e tre gli esperimenti seguono lo **stesso identico ciclo di vita software**, diviso in 6 fasi sequenziali:

```mermaid
flowchart TD
    K1["1. Setup Kaggle / CLI\n(Cella 1: git pull in /kaggle/working/prog_ML\nCella 2: scheduler parallelo 2x GPU T4)"]
    K2["2. Bootstrap del Runner\n(badge_common/data_models.py)\n- set_coupled_seed(1000 + rep)\n- load_vision_dataset() -> X_train + X_tr_eval + X_te_eval\n- build_model() -> mlp / lin / resnet / vgg\n- init_labeled_mask(nStart)"]
    K3["3. Round 0 (Inizializzazione)\nUnifiedBadgeBase.train_round(round_idx=0)\n-> addestra su nStart campioni (cold)\n-> evaluate_logits() sul Test Set\n-> scrive riga 0 in metrics.csv"]
    K4["4. Fase QUERY (Round r = 1..R)\n- _extract_unlabeled_factors() via X_tr_eval su GPU\n- ottiene z(x) in R^d e r(x) = p(x) - e_yhat in R^K\n- trasforma/proietta (se Cosine, Top-m o PCA)\n- esegue k-means++ (badge_common/kmeans_pp.py)\n- _compute_batch_stats() salva metriche interne"]
    K5["5. Aggiornamento & Retraining\n- idxs_lb[q_idxs] = True; strategy.update(idxs_lb)\n- train_round(round_idx=r) in modo 'cold' o 'warm'\n- evaluate_logits() sul Test Set\n- append riga r in metrics.csv (flush immediato)"]
    K6["6. Post-Elaborazione & Grafici\n(Cella 3: analyze_*.py + analysis_utils.py)\n- aggrega tutti i metrics.csv -> all_metrics.csv\n- calcola AULC, medie +/- SE, delta vs baseline\n- genera grafici PDF + PNG e archivio .zip"]

    K1 --> K2 --> K3 --> K4 --> K5
    K5 -- "Altro round (r < R)" --> K4
    K5 -- "Budget esaurito (nEnd)" --> K6
```

Vediamo ora **nel dettaglio cosa fa concretamente il codice** in ognuna di queste 6 fasi.

---

### Fase 1 — Esecuzione parallela su Kaggle (2× Tesla T4)
Ogni esperimento ha una guida `KAGGLE_*.md` organizzata in **3 celle** pensate per lavorare sempre dalla directory `/kaggle/working`:
1. **Cella 1 (Sync Git):** clona o aggiorna la repository in `/kaggle/working/prog_ML` senza usare `%cd`, così i link di download finali (`FileLink`) funzionano sempre.
2. **Cella 2 (Scheduler multi-GPU):** pre-scarica il dataset una sola volta in `/tmp/badge_data` (fuori da `/kaggle/working` per non intasare l'Output), costruisce la coda dei job (es. 12 job per l'Esperimento 3) e lancia **2 processi Python in parallelo** tramite `subprocess.Popen`, assegnando a ciascuno una GPU dedicata tramite `CUDA_VISIBLE_DEVICES=0` o `1`. Ogni processo salva il proprio log in `output.txt` e scrive incrementalmente `metrics.csv` dentro la propria sottocartella in `/kaggle/working/<nome>_results/`.
3. **Cella 3 (Analisi & Download):** invoca lo script `analyze_*.py` corrispondente, genera tutte le tabelle riassuntive e le figure in PDF/PNG, impacchetta tutto in un unico `<nome>_results_all.zip` e mostra a schermo il link blu cliccabile (`FileLink`) e tutti i grafici.

---

### Fase 2 — Bootstrap, Dataset, Seed Accoppiati e Modelli (`badge_common/data_models.py`)
Quando parte uno qualsiasi dei tre script `run_*.py`, esegue la stessa sequenza iniziale tramite [`data_models.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/badge_common/data_models.py):

1. **Seed accoppiati (`set_coupled_seed`):** con `--seed -1` (default), imposta `effective_seed = 1000 + rep` su NumPy, PyTorch CPU e PyTorch CUDA. **Perché è cruciale?** Perché tutte le varianti della stessa replica `rep` (es. `Exact`, `Top1`, `PCA_64` nella `rep=1`) estraggono gli **stessi identici `nStart` campioni iniziali** e partono dagli **stessi pesi iniziali** al Round 0. In questo modo ogni differenza dal Round 1 in poi è dovuta *esclusivamente* all'algoritmo testato e non al caso!
2. **Caricamento dati senza warning (`load_vision_dataset`):** carica direttamente da `torchvision.datasets` tutti e 5 i dataset supportati (`MNIST`, `FashionMNIST`, `SVHN`, `CIFAR10`, `CIFAR100`), evitando sia i `UserWarning` deprecati del vecchio [`dataset.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dataset.py) sia il bug `x.numpy()` di `DataHandler1` su `FashionMNIST`. Per `SVHN`, traspone le immagini una volta sola da `(N, 3, 32, 32)` a `(N, 32, 32, 3)` per condividere `RGBHandler` con CIFAR-10/100.
3. **Trucco prestazionale dei due dataset (`X_train` vs `X_tr_eval`):**
   - `X_tr_eval` e `X_te_eval` vengono **sempre pre-normalizzati una sola volta in RAM** come tensori PyTorch tramite `FastTensorDataset`. Così, durante `query()` (fino a 59.000 immagini) e la valutazione sul test set (10.000 immagini), il `DataLoader` legge direttamente dalla RAM senza mai invocare `PIL.Image` (**~15–20× più veloce**).
   - Solo per il **training** (`X_train`): se `--aug 0` riusa direttamente `X_tr_eval` (`FastTensorDataset`); se `--aug 1` usa le immagini grezze con `GrayscaleHandler` o `RGBHandler` per applicare trasformazioni casuali diverse ad ogni epoca (`RandomCrop(img_size, padding=4)` + `RandomHorizontalFlip` dove semanticamente valido, cioè su CIFAR/FashionMNIST ma *non* sulle cifre di MNIST/SVHN).
4. **Costruzione modelli (`build_model`):**
   - `lin` → `LinMod` (classificatore lineare, `emb_dim = prod(in_dim)`).
   - `mlp` → `MlpMod` (1 hidden layer ReLU da `nEmb = 128`, bias=False sull'ultimo layer).
   - `resnet` → `resnet.ResNet(BasicBlock, [2, 2, 2, 2], num_classes=n_classes)` preso dal file originale [`resnet.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/resnet.py) (versione **CIFAR-slim** da ~701k parametri con canali `[16, 32, 64, 128]`, quindi **penultimo layer $d = 128$** anziché 512!).
   - `vgg` → `vgg.VGG('VGG16')` preso da [`vgg.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/vgg.py) (~14,7M parametri, $d = 512$), adattando `classifier` se `n_classes != 10`.
   - Tutti i modelli espongono la stessa firma richiesta da BADGE: `forward(x) -> (logits, emb)` e `get_embedding_dim() -> d`.
5. **Maschera etichettata (`init_labeled_mask`):** crea un vettore booleano `idxs_lb` lungo quanto il training set (`50.000` o `60.000`), con `True` sui primi `nStart` indici mescolati casualmente e `False` su tutto il pool non etichettato.

---

### Fase 3 — La Classe Base `UnifiedBadgeBase` e il Training (`badge_common/base_strategy.py`)
In [`base_strategy.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/badge_common/base_strategy.py), la classe `UnifiedBadgeBase` eredita dalla `Strategy` originale di [`query_strategies/strategy.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/strategy.py).

- **Caricamento sicuro via `importlib`:** invece di scrivere `from query_strategies.strategy import Strategy` (che in Python esegue prima `query_strategies/__init__.py` e va in crash per la dipendenza obsoleta `torchfile`), `load_original_strategy_class()` carica direttamente il solo file `strategy.py` e lo mette in cache.
- **Addestramento `train_round(...)`:** gestisce in modo unificato sia il regime **`cold`** sia il regime **`warm`**:
  - In modalità **`cold`** (o sempre al Round 0): clona il template iniziale `self._init_net_template` e applica **`full_weight_reset`** che re-inizializza **sia** i pesi di `Conv2d`/`Linear` **sia** le statistiche (`running_mean`, `running_var`) e i parametri affini di `BatchNorm1d/2d/3d`. Usa `lr_eff = args['lr']` fino a `max_epochs`.
  - In modalità **`warm`** (dai round $\ge 1$): mantiene `self.clf` così com'è dal round precedente, riduce il learning rate a `lr * warm_lr_factor` (default `0.5×`) e impone almeno `min_epochs_warm` epoche minime prima di consentire l'early stopping (così la rete ha il tempo di integrare il nuovo batch di dati anziché fermarsi subito al 99% sui vecchi esempi).
  - **Singola epoca (`_train_one_epoch`):** ottimizzatore `Adam(weight_decay=0)`, loss `F.cross_entropy`, **gradient clamping `[-0.1, 0.1]`** (fedele alla repo originale), e calcolo di `train_acc` e `train_loss` media pesata per campione.
  - **Criteri di arresto (early stopping):** si ferma quando `train_acc >= 0.99`, oppure quando non migliora di almeno `1e-4` per `patience` epoche purché `train_acc >= patience_min_acc` (`0.90` in Exp 1, `0.85` in Exp 2, `0.75` in Exp 3 su CIFAR-100), oppure al raggiungimento di `max_epochs`.

---

### Fase 4 — Il Cuore di BADGE: Estrazione Fattori e `k-means++` (`base_strategy.py` + `kmeans_pp.py`)
A ogni round $r \ge 1$, la chiamata `strategy.query(nQuery)` compie tre passaggi precisi:

#### Passo 4A: Estrazione dei fattori del Gradient Embedding (`_extract_unlabeled_factors`)
1. Seleziona gli indici del pool non etichettato `idxs_unlabeled = np.arange(n_pool)[~self.idxs_lb]`.
2. Esegue un singolo forward pass su GPU (`get_embedding(..., return_probs=True, precomputed_tensor=x_eval_sub)`) ottenendo per ogni punto non etichettato:
   - l'embedding del penultimo layer `embs` ($Z \in \mathbb{R}^{m \times d}$);
   - le probabilità softmax `raw_probs` ($P \in \mathbb{R}^{m \times K}$).
3. Calcola la pseudo-etichetta $\hat{y}_i = \arg\max_c P_{i,c}$ e il **vettore residuo** `res_probs`:
   $$r_i = -P_i + e_{\hat{y}_i} \in \mathbb{R}^K \quad \Longleftrightarrow \quad (r_i)_c = \mathbb{I}(c = \hat{y}_i) - p_c(x_i)$$
   *(Nota: il segno globale opposto rispetto a $p - e_{\hat{y}}$ lascia invariati prodotti scalari, norme e distanze!)*
4. Calcola le norme quadrate dei due fattori `emb_norms_sq` ($\|z_i\|_2^2$) e `prob_norms_sq` ($\|r_i\|_2^2$), da cui la norma esatta del gradient embedding senza mai costruirlo:
   $$\|g_{x_i}\|_2 = \|r_i \otimes z_i\|_2 = \|r_i\|_2 \cdot \|z_i\|_2.$$
   Solo se `compute_unit_dirs=True` (cioè in `CosineBadgeSampling`) calcola anche i versori normalizzati `p_hat` e `z_hat` sull'intero pool.

#### Passo 4B: Seeding `k-means++` senza costruire la matrice $m \times (K \cdot d)$ (`badge_common/kmeans_pp.py`)
In [`kmeans_pp.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/badge_common/kmeans_pp.py) vivono i 3 motori di selezione:

1. **`kmeanspp_kronecker(res_probs, prob_norms_sq, embs, emb_norms_sq, n)`** *(usato da BADGE Euclideo, Warm/Cold, Exact e Top-m)*:
   - Pre-calcola una sola volta `g_norms_sq = prob_norms_sq * emb_norms_sq`.
   - **Step 0:** sceglie il punto a norma massima `ind = argmax(g_norms_sq)`.
   - **Step $t = 1 \dots n-1$:** campiona il nuovo centro con probabilità $P(i) = D^2(i) / \sum_j D^2(j)$, poi aggiorna le distanze al quadrato verso il nuovo centro `ind` sfruttando la **fattorizzazione di Kronecker** (Zhang et al., 2023):
     $$\|g_i - g_{\text{ind}}\|_2^2 = \|g_i\|_2^2 + \|g_{\text{ind}}\|_2^2 - 2\,(r_i \cdot r_{\text{ind}})\,(z_i \cdot z_{\text{ind}})$$
     e aggiorna in-place `min_dist_sq = minimum(min_dist_sq, new_d2)` con `min_dist_sq[ind] = 0.0`.
   - **Ottimizzazioni applicate:** lavora direttamente su `min_dist_sq` (eliminando `sqrt()` e `** 2` ripetuti milioni di volte), usa operazioni `out=` in-place e una maschera booleana `chosen_mask` per il solo raro fallback `sum == 0`. Complessità per round: $O(n \cdot m \cdot (K + d))$ invece di $O(n \cdot m \cdot K \cdot d)$.

2. **`kmeanspp_cosine(p_hat, z_hat, grad_norms, n, alpha, first_center)`** *(usato da Esperimento 1)*:
   - Calcola i pesi di incertezza normalizzati $u_i = (\|g_i\|_2 / \max_j \|g_j\|_2)^\alpha$ (la divisione per $\max_j \|g_j\|_2$ previene overflow/underflow per qualsiasi $\alpha \ge 0$ lasciando identica la distribuzione di probabilità).
   - La distanza coseno verso un centro `ind` si fattorizza anch'essa esattamente via Kronecker:
     $$1 - \cos(g_i, g_{\text{ind}}) = 1 - (\hat{p}_i \cdot \hat{p}_{\text{ind}})\,(\hat{z}_i \cdot \hat{z}_{\text{ind}}) \in [0, 2].$$
   - A ogni step aggiorna `min_cos_dist` in-place e campiona proporzionalmente a `min_cos_dist * u_weights`.

3. **`kmeanspp_dense(Phi, n)`** *(usato da `PCABadgeSampler` nell'Esperimento 3)*:
   - Esegue lo stesso identico seeding $D^2$ direttamente sulla matrice proiettata compatta $\Phi \in \mathbb{R}^{m \times p}$ ($p = 64$ o $256$).

#### Passo 4C: Strumentazione diagnostica del batch (`_compute_batch_stats`)
Subito dopo la selezione dei $k = \text{nQuery}$ punti, `UnifiedBadgeBase._compute_batch_stats` registra in `self.last_query_stats` un set ricco di metriche interne (senza influenzare la selezione, quindi puro osservatore):
- **Incertezza:** norma media dei gradienti scelti vs media del pool (`grad_norm_sel_mean`, `grad_norm_pool_mean` e il loro rapporto `uncertainty_gain_ratio`), confidenza media (`conf_sel_mean`), entropia di Shannon (`entropy_sel_mean`).
- **Selettività reale (`query_error_rate`):** frazione di campioni scelti che il modello attuale *sbaglia* prima del riaddestramento (misura quanto BADGE riesca a colpire davvero gli errori della rete).
- **Diversità di classe:** numero di classi reali uniche presenti nel batch (`batch_unique_classes`, e `%` su $K$), ed entropia normalizzata delle classi nel batch (`batch_class_balance` $\in [0, 1]$, dove `1.0` = distribuzione perfettamente uniforme).
- **Geometria angolare intra-batch** *(quando attiva, Exp 1 e Exp 2)*: calcolata normalizzando **solo i $k$ punti scelti** (con matrice completa se $k \le 2500$ oppure a chunk da 512 se $k > 2500$):
  - `mean_pairwise_cosine_dist`: distanza coseno media tra tutte le coppie $(i, j)$ nel batch ($\uparrow$ più diversità direzionale);
  - `max_neighbor_cosine_sim`: similarità coseno media col vicino più stretto nel batch ($\downarrow$ meno ridondanza collineare);
  - `frac_collinear_gt09`: percentuale di punti nel batch che hanno almeno un "quasi-doppione" direzionale con $\cos\theta > 0.9$.

---

### Fase 5 e 6 — Valutazione, Logging e Analisi (`evaluate_logits` + `analysis_utils.py`)
- Dopo ogni `train_round`, il runner chiama `strategy.predict_logits_tensor(X_te_eval, Y_test)` e `evaluate_logits(...)`, ricavando `test_acc` (Top-1), eventuale `top5_acc`, `test_loss`, `precision_macro`, `recall_macro`, `f1_macro` e salvando la riga immediatamente su `metrics.csv` (`cf.flush()`, così anche se la sessione si interrompesse a metà nessun round andato a buon fine va perso!).
- A fine run salva `config.json` (tutti i parametri + `effective_seed`) e, in Exp 1 e Exp 2, la `confusion_matrix.npy` finale (in Exp 3 salva invece `variance_spectrum.npy` per i run PCA).
- Infine, lo script `analyze_*.py` usa [`analysis_utils.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/badge_common/analysis_utils.py) per:
  1. caricare tutti i `metrics.csv` e concatenarli in `all_metrics.csv`;
  2. calcolare per ciascuna replica l'**AULC** (*Area Under the Learning Curve* normalizzata tra `nStart` e `nEnd` tramite regola dei trapezi `compute_aulc`), poi mediare sulle repliche calcolando l'errore standard (`standard_error`, `ddof=1`);
  3. generare tabelle `summary_table.csv` e `delta_*.csv` (guadagni/perdite in punti percentuali `pp` rispetto alla baseline di riferimento);
  4. salvare tutti i grafici sia in **PDF vettoriale** (ideale per LaTeX/relazione) sia in **PNG ad alta risoluzione** (160 dpi), impacchettando tutto nello `.zip` scaricabile.

---

## 3. Panoramica Dettagliata dei 3 Esperimenti e del Loro Contributo al Progetto

I tre esperimenti non sono test scollegati, ma rispondono in sequenza a **tre grandi domande** sull'algoritmo BADGE:
1. **Come sceglie i punti?** → Geometria del campionamento (**Esperimento 1**).
2. **Come va addestrata la rete in pratica?** → Protocollo di training (**Esperimento 2**).
3. **Come scala su problemi grandi con molte classi?** → Riduzione dimensionale (**Esperimento 3**).

---

### Esperimento 1 — Weighted Cosine BADGE ($\alpha$-BADGE)
- **Cartella:** [`cosine_badge/`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/cosine_badge)
- **File chiave:** [`samplers.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/cosine_badge/samplers.py), [`run_cosine_experiment.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/cosine_badge/run_cosine_experiment.py), [`analyze_cosine_badge.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/cosine_badge/analyze_cosine_badge.py), [`RELAZIONE_CONFRONTO_CODICE.md`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/cosine_badge/RELAZIONE_CONFRONTO_CODICE.md).

#### Problema teorico affrontato
Nel BADGE originale, `k-means++` utilizza la distanza euclidea al quadrato:
$$\|g_x - c\|_2^2 = \|g_x\|_2^2 + \|c\|_2^2 - 2\,\|g_x\|_2\,\|c\|_2\,\cos(g_x, c).$$
Questa formula mescola in modo implicito e non controllabile due grandezze diverse:
- l'**intensità dell'incertezza** (la norma $\|g_x\|_2$);
- la **diversità direzionale dell'aggiornamento** (l'angolo tra $g_x$ e i centri già scelti $c$).

In particolare, due punti con **identica direzione** ($\cos\theta = 1$, cioè gradienti collineari e ridondanti!) ma norme diverse hanno comunque distanza euclidea non nulla $(\|g_x\| - \|c\|)^2 > 0$, quindi BADGE euclideo può pescare punti collineari pur di inseguire norme grandi.

#### Cosa fa la nostra implementazione
Affianchiamo a `EuclideanBadgeInstrumented` (BADGE base matematicamente identico all'originale, strumentato con metriche geometriche) la classe **`CosineBadgeSampling`**, che separa esplicitamente i due fattori tramite una manopola $\alpha \ge 0$:
$$w_\alpha(x) = \min_{c \in S}\big(1 - \cos(g_x, c)\big) \cdot \|g_x\|_2^{\alpha}.$$
- Per **$\alpha = 0$**: pura diversità direzionale (*spherical k-means++* sui gradienti — ignora la norma e massimizza la copertura angolare).
- Per **$\alpha = 1\text{–}2$**: equilibrio esplicito tra diversità angolare e incertezza, ma **azzerando esattamente il peso di ogni punto collineare** a un centro già scelto ($1 - \cos = 0$).
- Per **$\alpha = 4, 8$**: regime dominato dall'incertezza (seleziona quasi solo i punti a norma massima, mantenendo però repulsione contro i doppioni direzionali).

Lo script `analyze_cosine_badge.py` produce **6 grafici**, tra cui la **Frontiera di Pareto 2D** (*Diversità angolare vs Guadagno di Incertezza*), l'analisi della ridondanza collineare ($\cos\theta > 0.9$), la curva di ablation su $\alpha$ e il **confronto diretto 1-vs-1** ($\Delta$ accuracy round per round) tra `k-means++` originale e la variante coseno.

#### Cosa apporta al progetto
1. **Comprensione profonda della geometria interna di BADGE:** dimostra che il bilanciamento "senza iperparametri" della distanza euclidea è solo *un punto* nello spazio Diversità–Incertezza, e rende misurabili grandezze invisibili nel codice originale (collinearità, angoli intra-batch, guadagno di incertezza).
2. **Scoperta diagnostica che ha guidato il resto del progetto:** testando `cosine_badge` su CIFAR-10 + ResNet-18 con i vecchi default (`nStart=100, aug=0, lr=1e-4`), si è osservato che anche con diversi $\alpha$ l'accuracy restava bassa (~42.5%) con collasso al Round 0 (~10%, perché 100 campioni = 1 solo batch per epoca impedivano a `BatchNorm2d` di convergere e senza `aug` la rete andava subito in overfitting). Questa diagnosi ha mostrato che il collo di bottiglia pratico non era solo la formula di `k-means++`, ma il **protocollo di addestramento** — motivando direttamente l'Esperimento 2!

---

### Esperimento 2 — Warm-Starting e Data Augmentation (Studio Fattoriale $2 \times 2$)
- **Cartella:** [`warmstart_aug_badge/`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/warmstart_aug_badge)
- **File chiave:** [`warmstart_badge.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/warmstart_aug_badge/warmstart_badge.py), [`run_warmstart_badge.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/warmstart_aug_badge/run_warmstart_badge.py), [`analyze_warmstart_badge.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/warmstart_aug_badge/analyze_warmstart_badge.py), [`ANALISI_RISULTATI_ESPERIMENTO_2.md`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/warmstart_aug_badge/ANALISI_RISULTATI_ESPERIMENTO_2.md).

#### Problema applicativo affrontato
Nel paper BADGE gli autori riaddestrano la rete da zero (*cold-start*) ad ogni iterazione e disattivano la *data augmentation* per mantenere un benchmark accademico pulito. Nel mondo reale però riaddestrare da zero è costosissimo in GPU, mentre la *data augmentation* è standard nella computer vision. Inoltre, in letteratura (Ash & Adams, NeurIPS 2020) è noto che il *warm-starting* può soffrire di **Loss of Plasticity** (la rete rimane "intrappolata" nelle feature povere apprese sui pochi dati iniziali).

#### Cosa fa la nostra implementazione
Con `WarmColdBadgeSampling` (sempre **solo su BADGE**, a parità di `nStart=1000`, `nQuery=1000`, `nEnd=10000`, `lr=1e-3`, `ResNet18` su CIFAR-10) confrontiamo in modo controllato i **4 regimi** della matrice $2 \times 2$:
1. **`BADGE_Cold_NoAug`** *(baseline fedele al paper)*: reset completo a ogni round, nessuna augmentation.
2. **`BADGE_Warm_NoAug`** *(solo fine-tuning)*: eredita pesi + `BatchNorm` dal round precedente con `lr × 0.5`, 20–60 epoche.
3. **`BADGE_Cold_Aug`** *(solo Data Augmentation)*: reset completo + `RandomCrop(32, padding=4)` e `RandomHorizontalFlip`.
4. **`BADGE_Warm_Aug`** *(regime applicativo completo)*: fine-tuning + Data Augmentation.

Lo script `analyze_warmstart_badge.py` misura e visualizza in **5 grafici**: Learning Curves (Accuracy, Macro-F1, Test Loss), **Warm-Start Gap (`Cold − Warm`)** per quantificare la perdita di plasticità, epoche cumulative e **speedup reale** (frontiera Tempo vs AULC), dinamica interna (`gen_gap = Train − Test`, norma gradienti, entropia, `query_error_rate`) e la griglia delle 4 Confusion Matrix finali.

#### Risultati principali e cosa apporta al progetto
| Regime (CIFAR-10, 10k etichette = 20%) | Accuracy Finale | $\Delta$ vs Base | Test Loss | Tempo Training | Speedup vs Cold |
|---|---:|---:|---:|---:|---:|
| `BADGE_Cold_NoAug` *(Base)* | **62.60%** | `0.00 pp` | `~1.75` | `~5 min` | `1.0×` |
| `BADGE_Warm_NoAug` | **51.16%** | **`-11.44 pp`** | `~2.65` | `~3 min` | `1.6×` |
| `BADGE_Cold_Aug` | **81.53%** | **`+18.93 pp`** | `~0.92` | `~61 min` | `1.0×` |
| `BADGE_Warm_Aug` *(Applicativo)* | **74.84%** | **`+12.24 pp`** | `~1.55` | `~30 min` | **`2.0×`** |

1. **Verifica empirica spettacolare della *Loss of Plasticity*:** `Warm_NoAug` peggiora round dopo round fino a perdere **`-11.44 pp`** con Test Loss esplosa a `2.65` (peggio del tiro a caso $\ln 10 \approx 2.30$ per sovraconfidenza sugli errori!).
2. **Effetto trasformativo e "curativo" della Data Augmentation:** `Cold_Aug` raggiunge l'**81.53%** con solo il 20% di CIFAR-10 (risparmiando oltre il **75% delle etichette** rispetto alla baseline), ma soprattutto in `Warm_Aug` l'augmentation mantiene i gradienti vivi e **riduce progressivamente il Warm-Start Gap** (da `10.5 pp` fino a `6.69 pp`, anziché farlo divergere), rendendo `Warm_Aug` un eccellente compromesso applicativo (**`2.0×` più veloce** con **`+12.24 pp`** sul BADGE base).
3. **Scoperta sulla dinamica interna di BADGE:** con augmentation, i punti scelti da BADGE hanno **entropia più bassa** (dubbio focalizzato tra 2 classi simili anziché confusione caotica su 5 classi) ma **norma del gradiente $\|g_x\|_2$ più alta** e un `query_error_rate` del ~56–64% (oltre 3× il tasso d'errore medio del modello).

---

### Esperimento 3 — Riduzione Dimensionale del *Gradient Embedding* su CIFAR-100
- **Cartella:** [`dimred_cifar100_badge/`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dimred_cifar100_badge)
- **File chiave:** [`dimred_samplers.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dimred_cifar100_badge/dimred_samplers.py), [`run_dimred_experiment.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dimred_cifar100_badge/run_dimred_experiment.py), [`analyze_dimred_badge.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dimred_cifar100_badge/analyze_dimred_badge.py), [`ANALISI_RISULTATI_ESPERIMENTO_3.md`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dimred_cifar100_badge/ANALISI_RISULTATI_ESPERIMENTO_3.md).

#### Problema di scalabilità affrontato
Passando a **CIFAR-100** ($K = 100$ classi, $d = 128$), il *gradient embedding* raggiunge **$K \times d = 12.800$ dimensioni**. Nel BADGE originale del 2020 (`BADGE Naive`), costruire la matrice esplicita $48.000 \times 12.800$ richiede **2,34 GB di RAM** e **~220–250 secondi** per un solo round — rendendo l'algoritmo impraticabile su dataset a molte classi — e solleva il dubbio se `k-means++` soffra della *maledizione della dimensionalità*.

#### Cosa fa la nostra implementazione
Oltre al micro-benchmark isolato `--method benchmark` (che cronometra RAM e tempi rispetto a `BADGE_Naive_2020`), confrontiamo in un esperimento completo su **CIFAR-100** (`nStart=2000`, `nQuery=2000`, `nEnd=20000`, `ResNet18`, `cold` + `aug=1`, 2 repliche = 12 job) **6 configurazioni**:
1. **`ExactBadgeSampler` (`BADGE_Exact`):** baseline esatta in $\mathbb{R}^{12.800}$ con fattorizzazione di Kronecker $O(m(K+d))$.
2. **`TopMBadgeSampler` (`Top-1`, `Top-5`, `Top-10`):** azzera le $K - m$ classi meno probabili in `res_probs` mantenendo gli indici originali delle classi (preserva l'ortogonalità tra classi diverse), comprimendo le dimensioni attive di `100×`, `20×` e `10×`.
3. **`PCABadgeSampler` (`PCA p=64`, `PCA p=256`):** implementa una **Matrix-Free Randomized SVD** (Halko–Martinsson–Tropp) a mini-batch su GPU (`_matrix_free_randomized_pca`), che calcola media esatta, varianza totale esatta, spettro degli autovalori e proiezione $\Phi \in \mathbb{R}^{m \times p}$ **senza mai allocare in RAM la matrice $m \times 12.800$**! Poi esegue `kmeanspp_dense(Phi, n)`.

A ogni round calcola anche `_distance_fidelity_metrics` su 2.000 coppie casuali (Correlazione di Spearman e Errore Relativo delle distanze rispetto allo spazio esatto $\mathbb{R}^{12.800}$) e salva lo spettro della varianza PCA (`variance_spectrum.npy`).

#### Risultati principali e cosa apporta al progetto
| Metodo (CIFAR-100, 20k etichette = 40%) | Dim. Eff. | Compr. | RAM (bm) | Tempo `proj+km` | Spearman | $\Delta$ AULC vs Exact | $\Delta$ Top-1 Finale |
|---|---:|---:|---:|---:|---:|---:|---:|
| `BADGE_Naive_2020` *(benchmark)* | `12.800` | `1×` | `2.344 MB` | `~220–250 s` | `1.000` | — | — |
| `BADGE_Exact` *(Kronecker)* | `12.800` | `1×` | `84 MB` | `~19.5 s` | `1.000` | `0.00 pp` | `0.00 pp` |
| `BADGE_Top1` | `128` | **`100×`** | `84 MB`* | `~19.5 s`* | `~0.985` | **`+0.11 pp`** | **`+0.50 pp`** |
| `BADGE_Top5` | `640` | `20×` | `84 MB`* | `~17.3 s`* | `~0.998` | **`+0.24 pp`** | `-0.83 pp` |
| `BADGE_Top10` | `1.280` | `10×` | `84 MB`* | `~17.2 s`* | `~1.000` | `-0.08 pp` | `-0.37 pp` |
| **`BADGE_PCA_64`** *(Pareto winner)* | **`64`** | **`200×`** | **`23 MB`** | **`~7.5 s`** | `~0.955` | **`+0.16 pp`** | `-0.35 pp` |
| `BADGE_PCA_256` | `256` | `50×` | `94 MB` | `~15.0 s` | `~0.982` | `-0.19 pp` | `-0.86 pp` |

*\*Nota critica individuata: `Top-m` azzera le colonne ma mantiene la matrice densa `(m, 100)`, quindi non sfrutta ancora la sparsità nel prodotto scalare; con prodotto sparso risparmierebbe ~45% su `P`, restando comunque più lento di `PCA_64` per via del fattore $z \in \mathbb{R}^{128}$.*

1. **Prova diretta della bassa dimensionalità intrinseca di BADGE:** nello spazio $\mathbb{R}^{12.800}$, appena **64 componenti PCA** (lo 0,5% degli assi!) spiegano già il **51.7%** della varianza, **128 componenti** arrivano al **66.1%**, mentre raddoppiare a **256** aggiunge solo un misero **+4.0%** (`70.1%`).
2. **Dominio assoluto di `PCA (p=64)` sulla frontiera di Pareto:** comprime **200×**, taglia la RAM di **102×** rispetto a `Naive 2020` (`2.344 MB → 23 MB`) e i tempi di **~30×** (`~7.5 s` di `proj + km`, ~11 s incluso il forward pass), superando persino leggermente `Exact` in AULC (`+0.16 pp`) e battendo nettamente `PCA (p=256)` — da cui deriva la regola pratica **$p \ll K + d$** (oltre $228$, la matrice PCA densa occupa più RAM della fattorizzazione esatta!).
3. **Effetto *denoising* di `Top-1`:** tenendo il solo blocco della classe predetta $\hat{y}$ (compressione `100×`), si preserva quasi tutta la norma d'incertezza e l'ortogonalità tra classi diverse, scartando le 99 piccole code rumorose e ottenendo **`+0.50 pp` Top-1** e **`+0.57 pp` Top-5** su `Exact`.
4. **Zero effetti collaterali:** tutti i metodi coprono **100 classi su 100** a ogni round con bilanciamento `~0.990` e un `query_error_rate` del `73%–90%`.

---

## 4. Sintesi Finale: Cosa Apporta l'Insieme del Nostro Lavoro al Progetto

| Dimensione | Repository Originale (`badge`) | Nostro Contributo Complessivo |
|---|---|---|
| **Ingegneria & Eseguibilità** | Dipendenze obsolete (`torchfile`, vecchio `sklearn`), bug `DataHandler1` su `FashionMNIST`, `get_embedding` rotto su `VGG`/`lin`, nessun supporto multi-GPU, nessuna metrica diagnostica interna. | Architettura pulita **Zero-Touch** con nucleo condiviso [`badge_common/`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/badge_common), pipeline parallele 2× Tesla T4 su Kaggle, pre-calcolo tensori `X_eval_tensor` (~20× più veloce), motori `k-means++` ottimizzati, zero warning. |
| **Approfondimento Teorico (Exp 1)** | Solo distanza euclidea "a scatola nera" (`badge_sampling.py`). | Separazione esplicita angolo/norma (**$\alpha$-BADGE**), misura di collinearità intra-batch, frontiera di Pareto Diversità–Incertezza e confronto 1-vs-1 con l'originale. |
| **Impatto Applicativo (Exp 2)** | Solo training accademico `Cold + NoAug`, senza analisi di tempi, plasticità o overfitting. | Studio fattoriale $2 \times 2$ completo su CIFAR-10: dimostrazione della *Loss of Plasticity* (`-11.44 pp`), guadagno enorme della Data Augmentation (`62.60% → 81.53%`), e dimostrazione che `Warm + Aug` recupera plasticità con **speedup `2.0×`**. |
| **Scalabilità a Molte Classi (Exp 3)** | Limitato a dataset a 10 classi (su $K=100$ il Naive 2020 alloca 2,34 GB/round). | Estensione a **CIFAR-100 ($K=100, \mathbb{R}^{12.800}$)** con `Top-m` e **Matrix-Free Randomized PCA su GPU**: compressione **200×**, RAM **-102×**, speedup **~30×** senza alcuna perdita di accuratezza o copertura di classe. |

---

## 5. Mini-Prontuario di Domande Tipiche (Utile per Discussione / Esame)

- **Perché usate `importlib` in `base_strategy.py`?**  
  Per caricare la classe `Strategy` da `query_strategies/strategy.py` senza eseguire `query_strategies/__init__.py` (che importa vecchi moduli dipendenti da `torchfile`) e senza modificare alcun file della repository originale.
- **Perché nella nostra ResNet-18 il gradient embedding su CIFAR-100 è lungo `12.800` e non `51.200`?**  
  Perché la `ResNet18` in [`resnet.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/resnet.py#L72-L80) è la variante *CIFAR-slim* con canali `[16, 32, 64, 128]` (penultimo layer $d = 128$, ~701k parametri) invece della ResNet-18 ImageNet standard (`[64, 128, 256, 512]`, $d = 512$). Quindi $K \times d = 100 \times 128 = 12.800$.
- **Perché in Exp 1 e Exp 2 usiamo seed `1000 + rep`?**  
  Per fare confronti *accoppiati* (*paired*): tutte le varianti della stessa replica partono esattamente dagli stessi `nStart` campioni etichettati e dagli stessi pesi al Round 0, riducendo drasticamente la varianza tra curve.
- **Come fa la PCA a lavorare su 12.800 dimensioni senza finire la RAM?**  
  Con *Matrix-Free Randomized SVD* (Halko–Martinsson–Tropp): non costruisce mai la matrice $G \in \mathbb{R}^{m \times (K \cdot d)}$, ma calcola i prodotti $G \Omega$ e $Q^T G$ a mini-batch su GPU sfruttando direttamente i due fattori $P \in \mathbb{R}^{m \times K}$ e $Z \in \mathbb{R}^{m \times d}$ tramite contrazioni tensoriali (`einsum`).
- **Perché `PCA (p=64)` funziona benissimo anche se ha un errore relativo del 30% sulle distanze?**  
  Perché taglia le componenti ortogonali accorciando le distanze di un fattore quasi uniforme, ma mantiene una correlazione di Spearman del `~95.5%`: poiché `k-means++` campiona con probabilità $D(x)^2 / \sum D(x')^2$, i fattori di scala globali si elidono e ciò che conta è preservare l'ordinamento relativo delle distanze.
