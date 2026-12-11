# Piano di Analisi, Ottimizzazione e Refactoring delle Cartelle Sperimentali

Questo documento presenta l'audit dettagliato delle tre cartelle sperimentali implementate finora nel progetto:
1. [`cosine_badge/`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/cosine_badge) — *Weighted Cosine BADGE ($\alpha$-BADGE) vs BADGE Euclideo*
2. [`warmstart_aug_badge/`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/warmstart_aug_badge) — *Studio fattoriale $2 \times 2$ Warm-Starting $\times$ Data Augmentation*
3. [`dimred_cifar100_badge/`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dimred_cifar100_badge) — *Riduzione Dimensionale BADGE su CIFAR-100 (`Exact` vs `Top-m` vs `PCA`)*

> **Vincolo fondamentale ("Zero-Touch"):** nessun file originale della repository `badge` (`run.py`, `dataset.py`, `model.py`, `resnet.py`, `vgg.py`, `query_strategies/*`, `scripts/agg_results.py`) verrà mai modificato.  
> **Principio guida:** alleggerire e rifattorizzare **solo dove porta un beneficio concreto** (eliminazione di duplicazioni strutturali, correzione di bug/incoerenze reali e velocizzazione misurabile), evitando astrazioni forzate che complicherebbero gli script.

---

## 1. Fotografia Quantitativa del Codice Attuale

Attualmente il codice custom ammonta a **4.080 righe di Python** distribuite su **12 file** (più **550 righe** nei 3 notebook/guide `KAGGLE_*.md`):

| Cartella | File | Righe (LOC) | Ruolo |
| :--- | :--- | :---: | :--- |
| `cosine_badge/` | [`__init__.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/cosine_badge/__init__.py) | 3 | Export pubblici |
| `cosine_badge/` | [`samplers.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/cosine_badge/samplers.py) | 436 | `BadgeMetricsBase`, `EuclideanBadgeInstrumented`, `CosineBadgeSampling` |
| `cosine_badge/` | [`run_cosine_experiment.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/cosine_badge/run_cosine_experiment.py) | 379 | CLI runner Euclidea vs Cosine ($\alpha$) |
| `cosine_badge/` | [`analyze_cosine_badge.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/cosine_badge/analyze_cosine_badge.py) | 528 | Aggregazione + 6 grafici (incl. confronto 1-vs-1) |
| `warmstart_aug_badge/` | [`__init__.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/warmstart_aug_badge/__init__.py) | 3 | Export pubblici |
| `warmstart_aug_badge/` | [`warmstart_badge.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/warmstart_aug_badge/warmstart_badge.py) | 326 | `WarmColdBadgeSampling` |
| `warmstart_aug_badge/` | [`run_warmstart_badge.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/warmstart_aug_badge/run_warmstart_badge.py) | 386 | CLI runner 2×2 Cold/Warm × NoAug/Aug |
| `warmstart_aug_badge/` | [`analyze_warmstart_badge.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/warmstart_aug_badge/analyze_warmstart_badge.py) | 424 | Aggregazione + 5 grafici |
| `dimred_cifar100_badge/` | [`__init__.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dimred_cifar100_badge/__init__.py) | 13 | Export pubblici |
| `dimred_cifar100_badge/` | [`dimred_samplers.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dimred_cifar100_badge/dimred_samplers.py) | 765 | `Cifar100BadgeBase`, `Exact`, `TopM`, `PCA` (RandSVD), benchmark |
| `dimred_cifar100_badge/` | [`run_dimred_experiment.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dimred_cifar100_badge/run_dimred_experiment.py) | 390 | CLI runner CIFAR-100 + micro-benchmark |
| `dimred_cifar100_badge/` | [`analyze_dimred_badge.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dimred_cifar100_badge/analyze_dimred_badge.py) | 427 | Aggregazione + 5 grafici |
| **TOTALE** | **12 file `.py`** | **4.080** | **~1.500–1.600 righe risultano duplicate tra le 3 cartelle (~38%)** |

---

## 2. Risultati dell'Audit: Duplicazioni, Bug Latenti e Codice Inutile

L'ispezione riga per riga ha evidenziato quattro categorie distinte di criticità.

### 2.1 Incoerenze reali e bug latenti (Priorità Alta — Fix necessari)

Questi non sono dettagli cosmetici, ma divergenze reali create dall'evoluzione incrementale delle tre cartelle:

1. **Collo di bottiglia prestazionale (~15–20×) in `cosine_badge` quando `--aug 1`:**
   - In [`run_cosine_experiment.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/cosine_badge/run_cosine_experiment.py#L207-L212), quando `opts.aug == 1`, il pre-calcolo dei tensori viene disattivato per tutto (`X_tr` e `X_te` restano array grezzi). Di conseguenza anche `query()` (49.000 immagini) ed `evaluate_test()` (10.000 immagini) passano per conversioni `PIL.Image` su CPU ad ogni round.
   - Al contrario, [`run_warmstart_badge.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/warmstart_aug_badge/run_warmstart_badge.py#L183-L192) e [`run_dimred_experiment.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dimred_cifar100_badge/run_dimred_experiment.py#L211-L220) pre-calcolano sempre `X_tr_eval`/`X_te_eval` e usano PIL solo sui batch etichettati di training.
   - **Impatto del fix:** eseguendo l'Esperimento 1 su CIFAR-10 con `--aug 1 --nStart 1000`, `cosine_badge` guadagna subito lo stesso speedup (~15–20× sull'inferenza/query).

2. **Bug off-by-one sul conteggio `train_epochs` in `cosine_badge`:**
   - In [`samplers.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/cosine_badge/samplers.py#L94-L122), quando il ciclo si interrompe per `patience` o `max_epochs` (con `acc_current < 0.99`), il `break` avviene **prima** di `epoch += 1`, ma la riga 122 restituisce `epoch - 1` (es. riporta `299` invece di `300` epoche effettivamente eseguite!).
   - In [`warmstart_badge.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/warmstart_aug_badge/warmstart_badge.py#L155-L188) e [`dimred_samplers.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dimred_cifar100_badge/dimred_samplers.py#L358-L382) il ciclo `epoch = 0; while True: epoch += 1` è invece esatto.

3. **Reset incompleto dei `BatchNorm` in `cosine_badge`:**
   - [`samplers.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/cosine_badge/samplers.py#L75-L77) resetta solo `Conv2d` e `Linear`, tralasciando `BatchNorm1d/2d/3d` (`reset_running_stats()` e `reset_parameters()`), presenti invece in [`warmstart_badge.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/warmstart_aug_badge/warmstart_badge.py#L50-L57) e [`dimred_samplers.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dimred_cifar100_badge/dimred_samplers.py#L59-L65).

4. **Incoerenza su `--aug 1` e calcolo `train_loss` in `cosine_badge`:**
   - In [`run_cosine_experiment.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/cosine_badge/run_cosine_experiment.py#L153-L190), `--aug 1` applica augmentation solo a `CIFAR10` e viene silenziosamente ignorato su `FashionMNIST`/`SVHN` (mentre `run_warmstart_badge.py` lo gestisce in modo uniforme).
   - In [`samplers.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/cosine_badge/samplers.py#L71-L72), `_train` restituisce la `loss` del solo ultimo mini-batch invece della media pesata su tutti i campioni dell'epoca.
   - In [`warmstart_badge.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/warmstart_aug_badge/warmstart_badge.py#L307), per `k > 2500` restituisce `max_nb_cos_sim = np.nan` invece del calcolo a chunk (`chunk=512`) già presente in [`samplers.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/cosine_badge/samplers.py#L249-L258).
   - Caricare `MNIST`/`FashionMNIST` passando per `dataset.get_dataset` (originale) genera 4 `UserWarning` deprecati ad ogni run (`train_data has been renamed data`), già evitati in `run_dimred_experiment.py` usando direttamente `torchvision.datasets`.

---

### 2.2 Codice duplicato tra le 3 cartelle (Candidato ideale per moduli comuni)

| Componente duplicato | Occorrenze esatte nei file attuali | Righe replicate |
| :--- | :--- | :---: |
| **Loader `importlib` per `Strategy`** (bypass di `torchfile`) | [`samplers.py:28-36`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/cosine_badge/samplers.py#L28-L36), [`warmstart_badge.py:25-33`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/warmstart_aug_badge/warmstart_badge.py#L25-L33), [`dimred_samplers.py:34-42`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dimred_cifar100_badge/dimred_samplers.py#L34-L42) | ~30 |
| **Dataset wrapper in RAM** (`FastEvalTensorDataset`, `_FastTensorHandler`, `_FastTrainTensorHandler`) — **5 copie della stessa classe!** | [`warmstart_badge.py:36-47`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/warmstart_aug_badge/warmstart_badge.py#L36-L47), [`dimred_samplers.py:45-56`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dimred_cifar100_badge/dimred_samplers.py#L45-L56), [`run_cosine_experiment.py:46-57`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/cosine_badge/run_cosine_experiment.py#L46-L57), [`run_warmstart_badge.py:45-56`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/warmstart_aug_badge/run_warmstart_badge.py#L45-L56), [`run_dimred_experiment.py:63-72`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dimred_cifar100_badge/run_dimred_experiment.py#L63-L72) | ~60 |
| **Classi base Strategy** (`_train_one_epoch`, `train_round`, `predict_logits_tensor`, `get_embedding`, `_extract_factors`, `_compute_batch_stats`) | [`samplers.py:39-280`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/cosine_badge/samplers.py#L39-L280), [`warmstart_badge.py:69-247,276-325`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/warmstart_aug_badge/warmstart_badge.py#L69-L247), [`dimred_samplers.py:286-501`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dimred_cifar100_badge/dimred_samplers.py#L286-L501) | ~650 |
| **Distanza di Kronecker + ciclo `k-means++` Euclideo** | [`samplers.py:282-340`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/cosine_badge/samplers.py#L282-L340), [`warmstart_badge.py:60-66,248-275`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/warmstart_aug_badge/warmstart_badge.py#L248-L275), [`dimred_samplers.py:68-109`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dimred_cifar100_badge/dimred_samplers.py#L68-L109) | ~130 |
| **Caricamento dataset, handler PIL, normalizzazione, pre-calcolo tensori, `LinMod`/`MlpMod`, seed, `config.json`, `evaluate_test`** | [`run_cosine_experiment.py:60-293`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/cosine_badge/run_cosine_experiment.py#L60-L293), [`run_warmstart_badge.py:59-272`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/warmstart_aug_badge/run_warmstart_badge.py#L59-L272), [`run_dimred_experiment.py:46-282`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dimred_cifar100_badge/run_dimred_experiment.py#L46-L282) | ~380 |
| **Utility di analisi e plotting** (`_save_both`, `_se`, `compute_aulc`, `_plot_curve`, load CSV, ZIP) | [`analyze_cosine_badge.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/cosine_badge/analyze_cosine_badge.py#L72-L156), [`analyze_warmstart_badge.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/warmstart_aug_badge/analyze_warmstart_badge.py#L77-L220), [`analyze_dimred_badge.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dimred_cifar100_badge/analyze_dimred_badge.py#L72-L217) | ~210 |
| **Scheduler parallelo 2× GPU nei notebook Kaggle** | [`KAGGLE_COSINE_PIPELINE.md:81-147`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/cosine_badge/KAGGLE_COSINE_PIPELINE.md#L81-L147), [`KAGGLE_WARMSTART_PIPELINE.md:81-147`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/warmstart_aug_badge/KAGGLE_WARMSTART_PIPELINE.md#L81-L147), [`KAGGLE_DIMRED_PIPELINE.md:89-154`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dimred_cifar100_badge/KAGGLE_DIMRED_PIPELINE.md#L89-L154) | ~200 |

---

### 2.3 Codice inutile, ridondante o morto nei singoli file (Pulizia chirurgica)

1. **96 milioni di `sqrt()` + `** 2` inutili per round nei loop `k-means++` Kronecker:**
   - In [`samplers.py:288,320`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/cosine_badge/samplers.py#L288), [`warmstart_badge.py:66,259`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/warmstart_aug_badge/warmstart_badge.py#L66) e [`dimred_samplers.py:74,91`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dimred_cifar100_badge/dimred_samplers.py#L74), a ogni passo di `k-means++` si calcola `np.sqrt(dist_sq)` su tutti gli $m \approx 48.000$ punti e all'iterazione successiva si eleva di nuovo al quadrato `d2 = min_dist ** 2`!
   - Lavorando direttamente sulle **distanze al quadrato `min_dist_sq`** (e pre-calcolando `g_norms_sq = prob_norms_sq * emb_norms_sq` una sola volta fuori dal ciclo), il risultato matematico è **identico** ($\min_c \sqrt{d^2} = \sqrt{\min_c d^2}$) e si risparmiano `sqrt`, `** 2` e una moltiplicazione di vettori da 48.000 elementi ad ogni iterazione.

2. **Azzeramento ridondante `min_dist[chosen_list] = 0.0` + `.copy()` a ogni iterazione:**
   - In tutti i loop `k-means++` ([`samplers.py:321,332,409,428`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/cosine_badge/samplers.py#L321), [`warmstart_badge.py:260,270`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/warmstart_aug_badge/warmstart_badge.py#L260), [`dimred_samplers.py:92,102,130-131,141`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dimred_cifar100_badge/dimred_samplers.py#L92)), si indicizza `chosen_list` (lista Python fino a 2.000 elementi) due volte per iterazione.
   - Poiché `new_d2 >= 0` e impostiamo `min_dist_sq[ind] = 0.0` al momento della scelta, `np.minimum(0.0, new_d2)` rimane **sempre esattamente `0.0`** per tutti i punti già scelti: bastano un singolo `min_dist_sq[ind] = 0.0` e una maschera booleana `chosen_mask` per il solo raro ramo fallback (`s_d2 == 0`).

3. **Calcolo superfluo di `p_hat` e `z_hat` su tutto il pool per i sampler Euclidei:**
   - In [`samplers.py:184-187`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/cosine_badge/samplers.py#L184-L187) e [`warmstart_badge.py:288-292`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/warmstart_aug_badge/warmstart_badge.py#L288-L292), i versori `p_hat` e `z_hat` vengono calcolati su tutti i 49.000 campioni unlabeled anche quando servono **solo** sui $k$ punti scelti (100–1000) per le statistiche angolari finali. Solo `CosineBadgeSampling` ne ha bisogno sull'intero pool.

4. **Parametri e rami morti ereditati dalla repo originale in `cosine_badge/samplers.py`:**
   - `reset=True`, `optimizer=0`, `data=None`, `net=None` in [`samplers.py:74-89`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/cosine_badge/samplers.py#L74-L89) non vengono mai usati da alcuno script.
   - `if isinstance(model, list):` in [`samplers.py:125`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/cosine_badge/samplers.py#L125) è un residuo inutilizzato di vecchi ensemble.
   - `if (epoch % 1000 == 0) and (acc_current < 0.2)` in [`samplers.py:110`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/cosine_badge/samplers.py#L110) e [`warmstart_badge.py:169`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/warmstart_aug_badge/warmstart_badge.py#L169) è irraggiungibile con `max_epochs <= 300` (può essere rimosso o riservato al caso `max_epochs == 0`).
   - Docstring obsoleta in [`run_cosine_experiment.py:7`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/cosine_badge/run_cosine_experiment.py#L7) (cita `/kaggle/working/data` anziché `/tmp/badge_data`).
   - Valore di ritorno `rep_df` sempre scartato (`_, summary = build_summary(df)`) nei 3 `analyze_*.py`.

---

## 3. Valutazione Pragmatica: Cosa Ottimizzare e Cosa NON Toccare

| Intervento | Beneficio Reale | Verdetto |
| :--- | :--- | :---: |
| **Creare pacchetto comune `badge_common/`** per Strategy base, dataset/modelli, `k-means++` e utility analisi | Elimina ~1.140 LOC di duplicati, un unico punto di manutenzione, fissa 5 incoerenze/bug | **SÌ — Necessario** |
| **Abilitare `X_eval_tensor` anche su `cosine_badge`** | Speedup ~15–20× su query/eval quando `--aug 1` | **SÌ — Necessario** |
| **Eliminare `sqrt` + `** 2` + `chosen_list` fancy indexing in `k-means++`** | Speedup ~1.5–2× su CPU a parità esatta di algoritmo | **SÌ — Necessario** |
| **Opzione GPU (`--kmeans_device auto\|gpu\|cpu`) nei 3 motori `k-means++`** | Speedup **5–15×** sui tempi di `query()` con batch grandi (`nQuery=1000–2000` su CIFAR-10/100) ed elimina il picco CPU 200% / GPU 2% su Kaggle. *(Nel micro-benchmark Exp 3 resterebbe fisso su `cpu` per confronto equo con BADGE Naive 2020)* | **CONSIGLIATO (Opzionale)** |
| **Helper `badge_common/kaggle_scheduler.py`** per la Cella 2 parallela su 2× T4 | Riduce la Cella 2 di ogni notebook da ~115 righe duplicate a ~35 righe pulite | **OPZIONALE (Comodo)** |
| **Fondere i 3 `run_*.py` in un unico CLI** | Peggiorerebbe usabilità (30+ flag incompatibili) e romperebbe i comandi esistenti | **NO — Evitare** |
| **Fondere i 3 `analyze_*.py` in un unico plotter** | I grafici dei 3 esperimenti hanno narrative e layout molto diversi (Pareto/$\alpha$, $2\times 2$ plasticità, spettro PCA/RAM) | **NO — Estrarre solo le utility** |
| **AMP (`fp16`) o `torch.compile` sul training ResNet-18** | Su reti piccole (701k param.) dà speedup trascurabile/negativo e rischia piccole derive numeriche rispetto ai run già svolti | **NO — Non necessario** |

---

## 4. Architettura Proposta: Il Pacchetto Comune `badge_common/`

```mermaid
flowchart TD
    ORIG["Repo Originale (INALTERATA): query_strategies/strategy.py, resnet.py, vgg.py"]

    subgraph COMMON["badge_common/ (Nuovo nucleo condiviso ~645 LOC)"]
        BS["base_strategy.py\nUnifiedBadgeBase, full_weight_reset"]
        KM["kmeans_pp.py\nkmeanspp_kronecker, kmeanspp_dense, kmeanspp_cosine"]
        DM["data_models.py\nload_vision_dataset, build_model, FastTensorDataset,\nset_coupled_seed, evaluate_logits"]
        AU["analysis_utils.py\ncompute_aulc, standard_error, save_figure_both,\nplot_mean_se_band, create_results_zip"]
        KS["kaggle_scheduler.py (opzionale)\nrun_parallel_gpu_jobs"]
    end

    subgraph EXP1["cosine_badge/"]
        C1["samplers.py (~115 LOC)\nEuclideanBadgeInstrumented, CosineBadgeSampling"]
        C2["run_cosine_experiment.py (~195 LOC)"]
        C3["analyze_cosine_badge.py (~455 LOC)"]
    end

    subgraph EXP2["warmstart_aug_badge/"]
        W1["warmstart_badge.py (~45 LOC)\nWarmColdBadgeSampling"]
        W2["run_warmstart_badge.py (~195 LOC)"]
        W3["analyze_warmstart_badge.py (~355 LOC)"]
    end

    subgraph EXP3["dimred_cifar100_badge/"]
        D1["dimred_samplers.py (~345 LOC)\nExact, TopM, PCA RandSVD, Benchmark"]
        D2["run_dimred_experiment.py (~215 LOC)"]
        D3["analyze_dimred_badge.py (~355 LOC)"]
    end

    ORIG --> BS
    ORIG --> DM
    BS --> C1
    BS --> W1
    BS --> D1
    KM --> C1
    KM --> W1
    KM --> D1
    DM --> C2
    DM --> W2
    DM --> D2
    AU --> C3
    AU --> W3
    AU --> D3
```

### Dettaglio dei 4 moduli core (+ 1 opzionale) in `badge_common/`

#### 1. `badge_common/base_strategy.py` (~210 LOC)
Sostituisce in un colpo solo `BadgeMetricsBase`, la base di `WarmColdBadgeSampling` e `Cifar100BadgeBase`:
- `load_original_strategy_class()`: esegue una sola volta il caricamento `importlib` di `query_strategies/strategy.py` senza toccare `query_strategies/__init__.py`.
- `full_weight_reset(m)`: resetta `Conv2d`, `Linear` e `BatchNorm1d/2d/3d` (pesi + `running_mean`/`running_var`).
- **`class UnifiedBadgeBase(Strategy)`**:
  - `__init__(self, X_train, Y, idxs_lb, net, train_handler, args, X_eval_tensor=None, train_mode='cold', kmeans_device='auto')`
  - `_train_one_epoch(self, loader_tr, optimizer)` → restituisce `(train_acc, sample_weighted_train_loss)`.
  - `train_round(self, round_idx=0, max_epochs=120, min_epochs_warm=20, max_epochs_warm=60, patience=25, patience_min_acc=0.85, warm_lr_factor=0.5, verbose=False)` → gestisce sia `'cold'` sia `'warm'`, senza bug off-by-one, e con `patience_min_acc` configurabile (`0.90` in Exp 1, `0.85` in Exp 2, `0.75` in Exp 3 per CIFAR-100).
  - `predict_logits_tensor(self, X_tensor, Y_tensor)` → inferenza rapida su tensori pre-calcolati.
  - `get_embedding(self, X, Y, return_probs=False, precomputed_tensor=None)` → funziona su qualsiasi architettura (`mlp`, `lin`, `resnet`, `vgg`, `K=10` o `K=100`).
  - `_extract_unlabeled_factors(self, compute_unit_dirs=False)` → usa sempre `self.X_eval_tensor` se presente; calcola `p_hat`/`z_hat` sull'intero pool **solo** quando `compute_unit_dirs=True` (cioè solo in `CosineBadgeSampling`).
  - `_compute_batch_stats(self, factors, chosen_list, include_angular=True, include_pool_uncertainty=True, potential_key='potential_sum', potential_val=0.0, extra_stats=None)` → calcolo uniforme di tutte le metriche del batch, con normalizzazione angolare solo sui $k$ punti scelti (e chunking `chunk=512` per `k > 2500`, eliminando i `NaN` di Exp 2).

#### 2. `badge_common/kmeans_pp.py` (~160 LOC)
Unico motore ottimizzato per i 3 algoritmi di seeding `k-means++` usati nel progetto:
- `kmeanspp_kronecker(res_probs, prob_norms_sq, embs, emb_norms_sq, n, device='cpu')` → usato da `EuclideanBadgeInstrumented` (Exp 1), `WarmColdBadgeSampling` (Exp 2), `ExactBadgeSampler` e `TopMBadgeSampler` (Exp 3).
  - Lavora direttamente su `min_dist_sq` (niente `sqrt` né `** 2`), pre-calcola `g_norms_sq = prob_norms_sq * emb_norms_sq` fuori dal ciclo, usa `chosen_mask` al posto di `chosen_list` fancy indexing.
  - Con `device='cuda'` (quando abilitato), sposta `P`, `Z`, `g_norms_sq` sulla T4 in `float32` e usa `torch.multinomial` su GPU: **5–15× più veloce** per `nQuery = 1000–2000`, mantenendo la CPU quasi a 0%!
- `kmeanspp_dense(Phi, n, device='cpu')` → usato da `PCABadgeSampler` (Exp 3), stessa pulizia + supporto GPU opzionale.
- `kmeanspp_cosine(p_hat, z_hat, grad_norms, n, alpha=2.0, first_center='prob', device='cpu')` → usato da `CosineBadgeSampling` (Exp 1), stessa pulizia + supporto GPU opzionale.

> **Salvaguardia scientifica per Exp 3 (`run_scalability_benchmark`):** nel micro-benchmark di scalabilità contro `BADGE_Naive_2020`, tutti i metodi saranno sempre cronometrati sullo **stesso dispositivo (`device='cpu'`)** così lo speedup misurato riflette il puro vantaggio algoritmico (fattorizzazione/riduzione), senza falsare il confronto mescolando CPU e GPU.

#### 3. `badge_common/data_models.py` (~150 LOC)
Centralizza l'intera infrastruttura di I/O, dataset, modelli e valutazione:
- `ON_KAGGLE`, `default_data_path()`, `default_out_root(folder_name)` (sempre allineati a `/kaggle/working/prog_ML`, `/tmp/badge_data` e `/kaggle/working/<folder_name>`).
- `FastTensorDataset`, `GrayscaleHandler`, `RGBHandler` (un solo set di 3 classi pulite al posto delle 8 classi sparse).
- `load_vision_dataset(name, path, aug=0, num_workers=0, batch_size=None)`:
  - Carica direttamente da `torchvision.datasets` tutti e 5 i dataset (`MNIST`, `FashionMNIST`, `SVHN`, `CIFAR10`, `CIFAR100`) senza i `UserWarning` deprecati di `dataset.py` e trasponendo `SVHN` una volta sola in `(N, 32, 32, 3)`.
  - Restituisce sempre sia `X_train_input`/`train_handler` sia i tensori pre-normalizzati `X_tr_eval`/`X_te_eval` (risolvendo definitivamente il collo di bottiglia `aug=1` in `cosine_badge`!).
  - Su `MNIST`/`SVHN` con `aug=1`, applica `RandomCrop` senza `RandomHorizontalFlip` (evita di specchiare cifre).
- `LinMod`, `MlpMod` (promosse a classi top-level, non più annidate dentro `main()`), e `build_model(model_name, in_dim, n_classes, n_emb=128)` che gestisce `mlp`, `lin`, `resnet` (anche con `num_classes=100`!) e `vgg` (con controllo automatico di compatibilità `MNIST/FashionMNIST` vs `resnet/vgg`).
- `set_coupled_seed(rep, seed=-1)`, `save_run_config(out_dir, opts, effective_seed, tag)`, `init_labeled_mask(n_pool, n_start)`.
- `evaluate_logits(logits, Y_te, n_classes, include_top5=False)` → restituisce un dizionario pulito (`top1`, `top5`, `loss`, `precision_macro`, `recall_macro`, `f1_macro`, `y_true`, `preds`).

#### 4. `badge_common/analysis_utils.py` (~90 LOC)
Estrae solo la meccanica condivisa lasciando i grafici specifici nei 3 `analyze_*.py`:
- `load_experiment_metrics(results_dir)` → carica e concatena tutti i `metrics.csv`, salva `all_metrics.csv`.
- `compute_aulc(x, y)` → gestisce `np.trapezoid` / `np.trapz` in un unico punto.
- `standard_error(series)` → calcolo uniforme di SE (`ddof=1`).
- `save_figure_both(fig, figs_dir, stem, dpi=160)` → salva PDF + PNG e chiude la figura.
- `plot_mean_se_band(ax, df, x_col, y_col, group_order, style_map, xlabel, ylabel, title)` → traccia le curve media $\pm$ SE eliminando il codice ripetuto nei 3 script.
- `finalize_analysis_output(results_dir, figs_dir, make_zip=False)` → stampa elenco PDF generati e crea l'archivio `.zip` scaricabile via `FileLink`.

#### 5. `badge_common/kaggle_scheduler.py` (~75 LOC — *Opzionale*)
- `run_parallel_gpu_jobs(jobs, repo_dir, results_dir, build_job_cmd_fn, poll_seconds=3)`: incapsula lo scheduler multi-GPU (`CUDA_VISIBLE_DEVICES`, `subprocess.Popen`, raccolta log `output.txt` e stampa sintetica del progresso) eliminando ~200 righe copiate identiche nei tre `KAGGLE_*.md`.

---

## 5. Impatto Stimato sul Codice (Prima vs Dopo)

| Modulo / Cartella | LOC Prima | LOC Dopo (stima) | Variazione |
| :--- | :---: | :---: | :---: |
| `badge_common/` *(nuovo, 4 moduli core + `__init__`)* | 0 | ~645 | +645 |
| `cosine_badge/samplers.py` | 436 | ~115 | **-74%** |
| `cosine_badge/run_cosine_experiment.py` | 379 | ~195 | **-49%** |
| `cosine_badge/analyze_cosine_badge.py` | 528 | ~455 | **-14%** |
| `warmstart_aug_badge/warmstart_badge.py` | 326 | ~45 | **-86%** |
| `warmstart_aug_badge/run_warmstart_badge.py` | 386 | ~195 | **-49%** |
| `warmstart_aug_badge/analyze_warmstart_badge.py` | 424 | ~355 | **-16%** |
| `dimred_cifar100_badge/dimred_samplers.py` | 765 | ~345 | **-55%** |
| `dimred_cifar100_badge/run_dimred_experiment.py` | 390 | ~215 | **-45%** |
| `dimred_cifar100_badge/analyze_dimred_badge.py` | 427 | ~355 | **-17%** |
| `__init__.py` (3 cartelle) | 19 | 19 | 0% |
| **TOTALE PYTHON** | **4.080** | **~2.940** | **-1.140 LOC (-28% globale, -65% nei sampler/runner)** |

---

## 6. Garanzie di Retrocompatibilità (Zero Rotture)

1. **Comandi CLI e flag 100% preservati:** tutti i comandi già scritti nei 3 `KAGGLE_*.md` continueranno a funzionare senza dover cambiare una virgola (l'eventuale `--kmeans_device` sarà un nuovo flag opzionale con default sensato).
2. **Import pubblici preservati:** `from cosine_badge import ...`, `from warmstart_aug_badge import ...`, `from dimred_cifar100_badge import ...` resteranno identici.
3. **Formati CSV e grafici invariati:** tutte le colonne di `metrics.csv`, `summary_table.csv`, `delta_*.csv` e i nomi dei file PDF/PNG resteranno identici, garantendo piena compatibilità anche con i risultati già salvati da run precedenti su Kaggle.
4. **Esecuzione da `/kaggle/working` garantita:** aggiungeremo il guard `_REPO_ROOT` su `sys.path` anche nei 3 script `analyze_*.py` (oggi assente), così `python /kaggle/working/prog_ML/<cartella>/analyze_*.py` troverà sempre `badge_common` anche restando in `cwd=/kaggle/working` (necessario per `FileLink`).

---

## 7. Piano di Esecuzione Passo-Passo (dopo tua approvazione)

- **Fase 1 — Creazione `badge_common/`:** implementazione dei 4 moduli core (`base_strategy.py`, `kmeans_pp.py`, `data_models.py`, `analysis_utils.py`, `__init__.py`) + eventuale `kaggle_scheduler.py`.
- **Fase 2 — Refactoring `cosine_badge/`:** migrazione di `samplers.py`, `run_cosine_experiment.py`, `analyze_cosine_badge.py` su `badge_common/` (includendo i fix di `X_eval_tensor`, `full_weight_reset`, off-by-one `train_epochs`, `aug=1` uniforme).
- **Fase 3 — Refactoring `warmstart_aug_badge/`:** migrazione di `warmstart_badge.py`, `run_warmstart_badge.py`, `analyze_warmstart_badge.py` (con fix chunked `max_nb_cos_sim` per `k > 2500`).
- **Fase 4 — Refactoring `dimred_cifar100_badge/`:** migrazione di `dimred_samplers.py`, `run_dimred_experiment.py`, `analyze_dimred_badge.py` (mantenendo il micro-benchmark equo su CPU).
- **Fase 5 — Aggiornamento opzionale dei `KAGGLE_*.md`:** solo se decidi di includere `kaggle_scheduler.py` (altrimenti restano invariati e funzionanti al 100%).
- **Fase 6 — Verifica rigorosa:**
  - Controllo sintattico `py_compile` su tutti i file Python (e pulizia di ogni `__pycache__`).
  - Verifica con `git diff --stat` che **nessun file originale della repository** sia stato toccato.
  - Audit incrociato di tutte le colonne CSV, delle firme CLI (`argparse`) e dei path `/kaggle/working/prog_ML` / `/tmp/badge_data`.
