# Piano di Implementazione e Sperimentazione: *Warm-Starting* e *Data Augmentation* su BADGE

> Analisi teorica, disegno sperimentale fattoriale $2 \times 2$ **esclusivamente su BADGE** e architettura software **non invasiva** (da realizzare, in caso di approvazione, in una nuova cartella dedicata **`warmstart_aug_badge/`** senza toccare né i file originali della repository né `cosine_badge/`).

---

## 1. Obiettivo dello Studio e Contesto Teorico

### 1.1 Confronto: BADGE Base del Paper vs BADGE Applicativo
Nella repository originale di **BADGE** (Ash et al., ICLR 2020), l'addestramento a ogni round segue due vincoli pensati per l'analisi teorica ma poco realistici in produzione:
1. **Cold-Starting (`reset=True`)**: a ogni round tutti i pesi della rete vengono azzerati e ri-addestrati da zero (*from scratch*) sull'intero pool etichettato $\mathcal{L}_t$;
2. **Nessuna Data Augmentation (`--aug 0`)**: anche su immagini naturali come CIFAR-10 vengono disattivati `RandomCrop` e `RandomHorizontalFlip`.

Lo scopo di questa modifica è studiare **esclusivamente su BADGE** cosa cambia — in termini di **accuratezza/F1/AULC**, **tempi ed epoche di addestramento**, **overfitting (Test Loss)** e **geometria interna dei gradient embeddings scelti da BADGE** — quando si passa dal protocollo base del paper a un protocollo applicativo con **Warm-Starting (*fine-tuning* dai pesi del round precedente)** e **Data Augmentation standard (`RandomCrop` + `RandomHorizontalFlip`)**.

---

### 1.2 Fenomeni teorici da verificare su BADGE

1. **Effetto del *Warm-Starting* su BADGE (*Speedup* vs *Loss of Plasticity*)**:
   - Come studiato dallo stesso primo autore di BADGE (Ash & Adams, NeurIPS 2020, *"On Warm-Starting Neural Network Training"*), riutilizzare i pesi $\theta_{t-1}$ del round precedente riduce drasticamente il numero di epoche e il tempo GPU a ogni round (**speedup 2–5×**).
   - Tuttavia, senza regolarizzazione, i pesi ereditati dai primi round (addestrati su pochissimi campioni) possono ridurre la *plasticità* della rete (*Warm-Start Generalization Gap*) e alterare la calibrazione delle probabilità $p(x)$ e degli embedding $z(x)$ con cui BADGE costruisce i gradient embeddings $g_x = \tilde{p}(x) \otimes z(x)$.

2. **Effetto della *Data Augmentation* e sinergia con il *Warm-Starting***:
   - Attivare `RandomCrop(32, padding=4)` + `RandomHorizontalFlip` abbatte l'overfitting su CIFAR-10 (dove BADGE base senza augmentation resta bloccato intorno a ~42.5% di accuracy con Test Loss ~1.95 a 10.000 etichette), migliorando la calibrazione delle probabilità softmax e rendendo le norme dei gradient embeddings $\|g_x\|_2$ indicatori di incertezza molto più affidabili.
   - **Ipotesi chiave d'interazione**: in *Warm-Start*, la *Data Augmentation* presenta a ogni epoca viste diverse anche delle immagini già acquisite nei round precedenti ($\mathcal{L}_{t-1}$), mantenendo attivi i loro gradienti durante il fine-tuning e **riducendo la perdita di plasticità** tipica del `Warm-Start` senza augmentation!

---

## 2. Disegno Sperimentale: Matrice Fattoriale $2 \times 2$ (Solo BADGE)

Concentrandoci unicamente su **BADGE**, confrontiamo i **4 regimi di addestramento** della matrice fattoriale $2 \times 2$ per isolare sia l'effetto singolo di ciascuna modifica sia la loro interazione rispetto alla versione di base:

| Configurazione (Tag) | Reset Pesi (`Cold` vs `Warm`) | Data Augmentation (`aug`) | Ruolo nel Confronto |
|---|---|---|---|
| **`BADGE_Cold_NoAug`** | **Sì** (*from scratch* a ogni round) | **No** (`aug = 0`) | **Versione Base Originale** della repository |
| **`BADGE_Warm_NoAug`** | **No** (*fine-tuning* dai pesi $\theta_{t-1}$) | **No** (`aug = 0`) | Isola l'effetto puro del **Warm-Starting** (misura speedup e perdita di plasticità) |
| **`BADGE_Cold_Aug`** | **Sì** (*from scratch* a ogni round) | **Sì** (`RandomCrop` + `Flip`) | Isola l'effetto puro della **Data Augmentation** (tetto massimo di accuracy) |
| **`BADGE_Warm_Aug`** | **No** (*fine-tuning* dai pesi $\theta_{t-1}$) | **Sì** (`RandomCrop` + `Flip`) | **Versione Applicativa Completa** (verifica compromesso velocità/accuratezza e recupero plasticità) |

> [!TIP]
> **Vantaggio sui tempi di esecuzione:**  
> Lavorando solo su BADGE, l'intera matrice $2 \times 2$ con `2` repliche richiede **soltanto 8 run totali** (4 per ciascuna GPU T4 in parallelo), completando l'intero esperimento su **CIFAR-10 + ResNet-18** in circa **18–25 minuti**!

---

## 3. Accorgimenti Tecnici nel Codice di Training

Per garantire che il confronto tra le 4 configurazioni di BADGE sia rigoroso e privo di artefatti:

1. **Vera separazione tra Cold-Start e Warm-Start (inclusa `BatchNorm2d`)**:
   - In `query_strategies/strategy.py` originale, `weight_reset` resettava solo `Conv2d` e `Linear`, trascurando i buffer `running_mean`/`running_var` e i pesi affini di `BatchNorm2d`.
   - Nel nuovo modulo:
     - **`Cold`**: a ogni round clona (`deepcopy`) il template vergine iniziale della rete (riportando a zero anche tutti gli strati `BatchNorm2d`) e crea un nuovo ottimizzatore.
     - **`Warm`**: al Round 0 parte dallo **stesso identico modello addestrato** del `Cold` (grazie al seed accoppiato!), e per tutti i round $t \ge 1$ **conserva i pesi e le statistiche di BatchNorm di `self.clf` del round $t-1$**, eseguendo fine-tuning sul pool aggiornato $\mathcal{L}_{t-1} \cup B_t$.

2. **Prevenzione dello stop prematuro in Fine-Tuning (`min_epochs_warm`)**:
   > [!WARNING]
   > In *Warm-Start*, al round $t$ circa l'80–90% del training set ($\mathcal{L}_{t-1}$) è già classificato con accuracy $\approx 99\%$ dai pesi del round precedente. Se si usasse solo la condizione originale `while acc_train < 0.99`, il fine-tuning potrebbe arrestarsi dopo **1–2 epoche**, lasciando i nuovi campioni selezionati da BADGE sotto-addestrati.

   - **Soluzione**: nei round $t \ge 1$ in modalità `warm`, imponiamo un minimo garantito di epoche di adattamento (**`min_epochs_warm = 20`**) prima di valutare l'arresto per soglia o `patience`, con tetto `max_epochs_warm = 60` (contro `max_epochs_cold = 120`, `patience = 25`) e un fattore configurabile sul learning rate di fine-tuning (`--warm_lr_factor`, default `0.5`).

3. **Seed iniziale accoppiato al Round 0**:
   - Per ogni replica `rep`, tutte e 4 le configurazioni di BADGE pescano esattamente **gli stessi `nStart = 1000` campioni iniziali** (evitando anche il collasso di BatchNorm del singolo batch a `nStart = 100`).

---

## 4. Architettura Software "Zero-Touch" (Cartella `warmstart_aug_badge/`)

Tutti i nuovi file saranno contenuti unicamente nella nuova cartella **`warmstart_aug_badge/`**, senza modificare alcun file originale né `cosine_badge/`:

```mermaid
flowchart LR
    subgraph ORIG["File Originali (NON MODIFICATI)"]
        DS["dataset.py"]
        RN["resnet.py / vgg.py"]
        ST["query_strategies/strategy.py"]
    end

    subgraph NEW["Nuova Cartella: warmstart_aug_badge/"]
        SM["warmstart_badge.py\n(BADGE strumentato con supporto Cold/Warm)"]
        RNW["run_warmstart_badge.py\n(CLI: --train_mode cold|warm, --aug 0|1, ...)"]
        ANW["analyze_warmstart_badge.py\n(Confronto 2x2 vs BADGE Base + 5 Grafici)"]
        KAG["KAGGLE_WARMSTART_PIPELINE.md\n(3 celle pronte per /kaggle/working/prog_ML)"]
    end

    DS --> RNW
    RN --> RNW
    ST -. "importlib" .-> SM
    SM --> RNW
    RNW -->|"metrics.csv + cm.npy"| ANW
```

### File previsti dentro `warmstart_aug_badge/`
1. **`warmstart_aug_badge/__init__.py`**
2. **`warmstart_aug_badge/warmstart_badge.py`**:
   - Carica `Strategy` via `importlib` (evitando `import torchfile`).
   - Implementa **`WarmColdBadgeSampling`**: algoritmo di acquisizione BADGE euclideo fattorizzato Zhang et al. $O(m(C+d))$, con motore di training parametrico `train_mode in ('cold', 'warm')`, `min_epochs_warm`, `max_epochs`, `patience`, `warm_lr_factor` e raccolta completa delle metriche geometriche sul batch scelto (`grad_norm`, `uncertainty_gain_ratio`, `entropy`, `mean_pairwise_cosine_dist`, `max_neighbor_cosine_sim`, `query_error_rate`, `batch_class_balance`).
3. **`warmstart_aug_badge/run_warmstart_badge.py`**:
   - CLI standalone ottimizzata per `/kaggle/working/prog_ML` (dataset in `/tmp/badge_data`, risultati in `/kaggle/working/warmstart_results`), con pre-normalizzazione automatica in tensori quando `--aug 0` e DataLoader rapido quando `--aug 1`.
   - Registra per ogni round anche **epoche e tempo cumulativi** (`cum_train_epochs`, `cum_train_time_s`), fondamentali per quantificare lo *speedup* del Warm-Starting.
4. **`warmstart_aug_badge/analyze_warmstart_badge.py`**:
   - Aggrega le 4 configurazioni di BADGE, calcola guadagni/differenze rispetto a `BADGE_Cold_NoAug` (la versione base), quantifica il *Warm-Start Gap* con e senza augmentation e lo *Speedup Factor*, genera **5 grafici PDF + PNG** e prepara `warmstart_results_all.zip`.
5. **`warmstart_aug_badge/KAGGLE_WARMSTART_PIPELINE.md`** *(+ spostamento di questo piano dentro `warmstart_aug_badge/`)*:
   - 3 celle pronte per le **2× T4 di Kaggle** (senza `%cd`, con link diretto `FileLink('warmstart_results_all.zip')`).

---

## 5. Metriche e 5 Grafici per Evidenziare le Differenze con BADGE Base

1. **Grafico 1 — Learning Curves di BADGE nei 4 Regimi (`Test Accuracy`, `Macro-F1`, `Test Loss`)**:
   - Mette a confronto diretto **`BADGE_Cold_NoAug` (Base, tratteggiata nera)** con `BADGE_Warm_NoAug`, `BADGE_Cold_Aug` e `BADGE_Warm_Aug`, mostrando sia il guadagno di generalizzazione con `Aug=1`, sia la riduzione dell'overfitting sulla Cross-Entropy Loss.
2. **Grafico 2 — Differenze Dirette rispetto a BADGE Base ($\Delta\text{Accuracy}$ per Round, $\Delta\text{AULC}$ e Interazione Warm $\times$ Aug)**:
   - Mostra round per round i punti percentuali guadagnati/persi rispetto a `BADGE_Cold_NoAug`, più un pannello dedicato che confronta la penalità del Warm-Start **senza** augmentation ($\text{Cold\_NoAug} - \text{Warm\_NoAug}$) contro quella **con** augmentation ($\text{Cold\_Aug} - \text{Warm\_Aug}$).
3. **Grafico 3 — Costo Computazionale e Frontiera Tempo–Accuratezza (*Speedup* del Fine-Tuning)**:
   - Confronta **tempo di training cumulativo**, **epoche cumulative** e il piano 2D *(Minuti Totali di Training vs AULC / Final Accuracy)*, evidenziando lo speedup pratico di `BADGE_Warm_Aug`.
4. **Grafico 4 — Impatto del Regime di Training sulla Selezione Interna di BADGE**:
   - Confronta nei 4 regimi come cambiano le proprietà dei punti scelti da BADGE: **Norma dei Gradient Embeddings (`grad_norm_sel_mean`)**, **Entropia predittiva (`entropy_sel_mean`)**, **Diversità Angolare (`mean_pairwise_cosine_dist`)** e **Query Error Rate**.
5. **Grafico 5 — Griglia $2 \times 2$ delle Confusion Matrix Finali** dei 4 regimi di BADGE.

---

## 6. Setup Sperimentale Consigliato su Kaggle (2× Tesla T4)

- **Dataset & Modello**: **`CIFAR10` + `resnet` (`ResNet18`)** *(eventualmente replicabile anche su `SVHN + resnet` o `FashionMNIST + mlp` con `RandomCrop(28, padding=4)` + `HorizontalFlip`)*.
- **Budget**: `nStart = 1000`, `nQuery = 1000`, `nEnd = 10000` (9 round di query).
- **Iperparametri training**: `lr = 1e-3`, `warm_lr_factor = 0.5`, `max_epochs_cold = 120`, `min_epochs_warm = 20`, `max_epochs_warm = 60`, `patience = 25`, `REPS = 2` (8 job totali → **~18–25 minuti** sulle 2× T4).
