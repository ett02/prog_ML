# Piano di Implementazione e Sperimentazione: Riduzione Dimensionale del *Gradient Embedding* su CIFAR-100 ($K = 100$)

> Studio comparativo tra **BADGE Esatto**, **Troncamento Top-$m$ classi** e **PCA (*Matrix-Free Randomized SVD*)** su **CIFAR-100 ($K = 100$, $g_x \in \mathbb{R}^{12{,}800}$)**, da realizzare — in caso di approvazione — in una nuova cartella isolata **`dimred_cifar100_badge/`** senza toccare né la repository originale né `cosine_badge/` e `warmstart_aug_badge/`.

---

## 1. Coerenza nel Progetto Complessivo

Questa estensione è completamente ortogonale agli altri due studi e completa l'analisi sui **3 assi principali di BADGE**:

| Esperimento | Cartella | Asse di BADGE studiato | Dataset / Classi | Domanda scientifica |
|---|---|---|---|---|
| **Esp. 1** | `cosine_badge/` | **Metrica di selezione** (`k-means++`) | FashionMNIST / CIFAR-10 ($K=10$) | Separare direzione ($1-\cos\theta$) e incertezza ($\|g_x\|^\alpha$) riduce la ridondanza collineare? |
| **Esp. 2** | `warmstart_aug_badge/` | **Protocollo di training** nel loop AL | CIFAR-10 ($K=10$) | Come cambiano accuracy, plasticità e tempi con *Warm-Start* e *Data Augmentation*? |
| **Esp. 3** | `dimred_cifar100_badge/` | **Riduzione dimensionale di $g_x \in \mathbb{R}^{K \cdot d}$** | **CIFAR-100 ($K=100$)** | Con 10× più classi ($K \cdot d = 12{,}800$), come si comportano **Troncamento Top-$m$** e **PCA** rispetto a **BADGE Esatto**? |

### Perché il confronto `Top-m` vs `PCA` è particolarmente interessante
Le due tecniche affrontano la maledizione della dimensionalità in $\mathbb{R}^{12{,}800}$ con **due filosofie opposte**:
- **Troncamento `Top-m`** è una riduzione **locale e sparsa per classi**: per ogni singolo esempio $x$ elimina i blocchi delle $K - m$ classi con probabilità trascurabile, sfruttando la sparsità della softmax su 100 classi.
- **`PCA`** è una riduzione **globale e spettrale (data-driven)**: proietta tutti i gradient embeddings nel sottospazio lineare a bassa dimensione $\mathbb{R}^p$ ($p \in \{64, 256\}$) che cattura la massima varianza globale dell'intero pool.

In più, confrontando entrambe sia con **BADGE Esatto fattorizzato** (Zhang et al., 2023) sia con il micro-benchmark di **BADGE Naive Esplicito** (ICLR 2020, matrice $50{,}000 \times 12{,}800$ da **2.56 GB** in `float32`), possiamo valutare insieme **qualità predittiva (Top-1 / Top-5 / AULC)**, **fedeltà geometrica delle distanze**, **dimensionalità intrinseca (varianza spiegata)** e **scalabilità in tempo/RAM**.

---

## 2. Analisi Matematica e Algoritmica delle 2 Tecniche

Sia $g_x = \tilde{p}_x \otimes z_x \in \mathbb{R}^{K \cdot d}$ il gradient embedding di $x$, con residuo $\tilde{p}_x \in \mathbb{R}^K$ e rappresentazione del penultimo strato $z_x \in \mathbb{R}^d$. Entrambe le tecniche vengono implementate in modo **matrix-free** (senza mai allocare in memoria la matrice densa $N \times (K \cdot d)$ da 2.56 GB).

---

### Tecnica A — Troncamento ai blocchi delle Top-$m$ classi più probabili (`top_m`)

> [!IMPORTANT]
> **Accortezza matematica fondamentale (evitare la concatenazione naive):**  
> Non bisogna estrarre i $m$ blocchi e impacchettarli in un vettore compatto $\mathbb{R}^{m \cdot d}$ perdendo gli indici di classe: altrimenti il blocco "top-1 = mela" di $x_1$ verrebbe sovrapposto al blocco "top-1 = treno" di $x_2$ come se fossero la stessa classe.

Il troncamento corretto consiste nello **sparsificare il vettore residuo $\tilde{p}_x \in \mathbb{R}^K$**, mantenendo attive solo le coordinate nell'insieme $\mathcal{T}_m(x)$ delle $m$ classi più probabili secondo $p(x)$ e azzerando le restanti $K - m$:
$$\tilde{p}^{(m)}_{x, c} = \begin{cases} \mathbf{1}[c = \hat{y}(x)] - p_c(x) & \text{se } c \in \mathcal{T}_m(x) \\ 0 & \text{altrimenti} \end{cases} \qquad g_x^{(m)} = \tilde{p}^{(m)}_x \otimes z_x \in \mathbb{R}^{K \cdot d}$$

- **Proprietà e regimi di $m$**:
  - Se due punti non condividono alcuna delle loro top-$m$ classi ($\mathcal{T}_m(x) \cap \mathcal{T}_m(y) = \emptyset$), i loro gradient embeddings sono **esattamente ortogonali** ($\langle g_x^{(m)}, g_y^{(m)}\rangle = 0$).
  - **$m = 1$**: conserva solo il blocco della classe predetta $\hat{y}$, con norma $\|g_x^{(1)}\|_2 = (1 - p_{\hat{y}}(x))\|z_x\|_2$ (incertezza *Least Confidence* + diversità intra-classe).
  - **$m = 5, 10$**: cattura l'intera coda di confusione locale tra classi simili su CIFAR-100 eliminando il 90–95% di rumore di fondo dalle classi a probabilità quasi nulla.
  - **$m = K = 100$**: coincide **esattamente** con BADGE Esatto.
- **Costo**: preserva la fattorizzazione di Kronecker $\implies O(N(K+d))$ immediato e **0 MB** di RAM aggiuntiva.

---

### Tecnica B — PCA (*Matrix-Free Randomized SVD* su GPU) (`pca`)

La **PCA** proietta i gradient embeddings centrati $G_c = G - \mathbf{1}\mu^\top$ sulle $p$ componenti principali di massima varianza ($p \in \{64, 256\}$, compressione del **98%–99.5%** rispetto alle $12{,}800$ dimensioni originali).

- **Calcolo *matrix-free* via Randomized SVD (Halko–Martinsson–Tropp) su GPU**:
  Applicare `sklearn.PCA` su una matrice densa $50{,}000 \times 12{,}800$ saturerebbe RAM e CPU. Poiché la SVD randomizzata necessita solo di prodotti $G_c \Omega$ e $Q^\top G_c$, eseguiamo tutto a mini-batch su GPU tramite la struttura di Kronecker $(\tilde{P}_b, Z_b)$:
  1. **Media esatta** in un solo passo: $\mu = \frac{1}{N}\tilde{P}^\top Z \in \mathbb{R}^{K \times d}$ (~2 ms).
  2. **Range finder**: con una matrice gaussiana $\Omega \in \mathbb{R}^{K \times d \times (p + q)}$ (oversampling $q = 20$), calcola $Y = G_c \Omega \in \mathbb{R}^{N \times (p+q)}$ a mini-batch su GPU con contrazione tensoriale `einsum('bk,kdr->bdr')` + `einsum('bd,bdr->br')`, poi esegue la decomposizione QR $Y = Q R_Q$.
  3. **Proiezione sul sottospazio**: calcola $B = Q^\top G_c \in \mathbb{R}^{(p+q) \times (K \cdot d)}$ a mini-batch su GPU (`einsum('br,bk,bd->rkd')`).
  4. **SVD compatta**: calcola la SVD della piccola matrice $B$ (`(p+20) × 12800`) su GPU $\implies B = \tilde{U}\Sigma V^\top$, ottenendo direttamente i gradient embeddings proiettati $\Phi_{\text{PCA}} = (Q\tilde{U})_{[:, :p]}\Sigma_{[:p]} \in \mathbb{R}^{N \times p}$ e i valori singolari $\Sigma$.
- **Costo**: `< 1.5 secondi` e `< 300 MB` VRAM su Tesla T4, poi `k-means++` gira su $\Phi_{\text{PCA}} \in \mathbb{R}^{N \times p}$ (solo 12–50 MB!).
- **Valore aggiunto scientifico**: dalla somma $\sum_{j=1}^p \sigma_j^2$ divisa per la varianza totale esatta $\|G_c\|_F^2 = \sum_i \|g_i\|_2^2 - N\|\mu\|_2^2$ otteniamo la **Curva della Varianza Spiegata Cumulativa**, misurando la vera dimensionalità intrinseca dei gradient embeddings su CIFAR-100!

---

## 3. Adattamento Zero-Touch a CIFAR-100 ($K = 100$)

Senza modificare alcun file originale della repository:
1. **Dataset**: `torchvision.datasets.CIFAR100` (50.000 train, 10.000 test, `3×32×32`, **100 classi**, normalizzazione standard CIFAR-100 `mean=(0.5071, 0.4867, 0.4408)`, `std=(0.2675, 0.2565, 0.2761)`).
2. **Architettura**: [`resnet.py:70`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/resnet.py#L70) supporta già il parametro `num_classes`, quindi istanziamo direttamente:
   ```python
   net = resnet.ResNet(resnet.BasicBlock, [2, 2, 2, 2], num_classes=100)
   ```
   (`ResNet18` CIFAR-slim con `embDim = 128` $\implies K \cdot d = 100 \times 128 = \mathbf{12{,}800}$).
3. **Impostazioni ereditate dall'Esperimento 2**:
   - **`aug = 1`** (`RandomCrop(32, padding=4)` + `RandomHorizontalFlip`), fondamentale per ottenere feature $z(x)$ ben calibrate su 100 classi;
   - **`nStart = 2000`** (20 immagini/classe al Round 0), **`nQuery = 2000`**, **`nEnd = 20000`** (9 round di acquisizione, dal 4% al 40% di CIFAR-100), **`lr = 1e-3`**;
   - Tracking congiunto di **Top-1 Accuracy**, **Top-5 Accuracy** (metrica standard per CIFAR-100) e **Macro F1-Score**;
   - Seed iniziale accoppiato per replica (`1000 + rep`), così tutti i metodi partono dallo stesso identico modello al Round 0.

---

## 4. Architettura Software "Zero-Touch" (Nuova Cartella `dimred_cifar100_badge/`)

In caso di approvazione, tutti i nuovi file saranno contenuti esclusivamente in **`dimred_cifar100_badge/`**, lasciando intatti la repository originale, `cosine_badge/` e `warmstart_aug_badge/`:

```mermaid
flowchart LR
    subgraph ORIG["File Originali (NON MODIFICATI)"]
        RN["resnet.py\nResNet(BasicBlock, [2,2,2,2], num_classes=100)"]
        ST["query_strategies/strategy.py"]
    end

    subgraph NEW["Nuova Cartella: dimred_cifar100_badge/"]
        SM["dimred_samplers.py\n- ExactBadgeSampler (baseline K*d=12800)\n- TopMBadgeSampler (m=1,5,10)\n- PCABadgeSampler (p=64,256 RandSVD GPU)"]
        RUN["run_dimred_experiment.py\n(CLI CIFAR-100 + micro-benchmark tempi/RAM)"]
        ANA["analyze_dimred_badge.py\n(5 Grafici comparativi + CSV + ZIP)"]
        KAG["KAGGLE_DIMRED_PIPELINE.md\n(3 celle pronte per /kaggle/working/prog_ML)"]
    end

    RN --> RUN
    ST -. "importlib" .-> SM
    SM --> RUN
    RUN -->|"metrics.csv + benchmark.csv"| ANA
```

### File previsti dentro `dimred_cifar100_badge/`
1. **`dimred_cifar100_badge/__init__.py`**
2. **`dimred_cifar100_badge/dimred_samplers.py`**:
   - Classe base `Cifar100BadgeBase(Strategy)` (caricata via `importlib`, inferenza veloce su tensori pre-normalizzati e misura della **distorsione delle distanze** su 2.000 coppie casuali rispetto allo spazio esatto $\mathbb{R}^{12{,}800}$).
   - **`ExactBadgeSampler`**: baseline esatta in $\mathbb{R}^{12{,}800}$ (Kronecker $O(N(K+d))$).
   - **`TopMBadgeSampler(top_m)`**: sparsificazione esatta alle top-$m$ classi più probabili.
   - **`PCABadgeSampler(proj_dim)`**: *Matrix-Free Randomized SVD* su GPU + calcolo della **varianza spiegata cumulativa** + `k-means++` in $\mathbb{R}^p$.
   - Funzione **`benchmark_naive_vs_reduced(...)`**: micro-benchmark isolato di tempo (s) e memoria RAM (MB) su una singola query CIFAR-100 confrontando `Naive Esplicito (ICLR 2020, 2.56 GB)` vs `Fattorizzato Esatto` vs `Top-m` vs `PCA`.
3. **`dimred_cifar100_badge/run_dimred_experiment.py`**:
   - CLI standalone (`--method {exact,top_m,pca}`, `--top_m`, `--proj_dim`, `--nStart 2000`, `--nQuery 2000`, `--nEnd 20000`, `--aug 1`, `--rep`, `--seed`), con percorsi preconfigurati per `/kaggle/working/prog_ML` (`/tmp/badge_data` e `/kaggle/working/dimred_results`).
   - Salva `metrics.csv` (`top1_acc`, `top5_acc`, `f1_macro`, `test_loss`, `query_time_s`, `proj_time_s`, `kmeans_time_s`, `dist_corr_spearman`, `dist_rel_error`, `pca_explained_var_ratio`, `batch_unique_classes`, `batch_class_balance`, `query_error_rate`), `config.json` e `variance_spectrum.npy`.
4. **`dimred_cifar100_badge/analyze_dimred_badge.py`**:
   - Genera `all_metrics.csv`, `summary_table.csv`, `delta_vs_exact_summary.csv`, **5 grafici PDF + PNG** e `/kaggle/working/dimred_results_all.zip`.
5. **`dimred_cifar100_badge/KAGGLE_DIMRED_PIPELINE.md`** *(+ spostamento di questo piano dentro `dimred_cifar100_badge/`)*:
   - 3 celle pronte per `/kaggle/working/prog_ML` sulle **2× Tesla T4**, con link diretto `FileLink('dimred_results_all.zip')`.

---

## 5. Metriche e 5 Grafici Chiave per la Relazione

1. **Grafico 1 — Learning Curves su CIFAR-100 (`Top-1 Accuracy`, `Top-5 Accuracy`, `Macro-F1`)**:
   - Confronto diretto di **`BADGE_Exact` (12.800 dim, linea nera tratteggiata)** contro `Top-m` ($m=1, 5, 10$) e `PCA` ($p=64, 256$).
2. **Grafico 2 — Variazione $\Delta\text{AULC}$ e $\Delta\text{Top-1 Final}$ rispetto a `BADGE_Exact` (punti `%`)**:
   - Evidenzia immediatamente se `Top-m` o `PCA` mantengono (o superano) le prestazioni di BADGE esatto pur comprimendo lo spazio fino al **99.5%** ($12{,}800 \to 64$).
3. **Grafico 3 — Dimensionalità Intrinseca & Fedeltà delle Distanze**:
   - *Sinistra*: **Curva della Varianza Spiegata Cumulativa (PCA)** in $\mathbb{R}^{12{,}800}$ — mostra quante componenti principali racchiudono davvero l'informazione dei gradient embeddings su 100 classi.
   - *Destra*: **Correlazione di Spearman ed Errore Relativo** sulle distanze a coppie rispetto allo spazio esatto per `Top-1/5/10` e `PCA-64/256`.
4. **Grafico 4 — Scalabilità Computazionale (Tempi di Query & Picco RAM)**:
   - Confronto dei tempi scomposti (`Proiezione` + `k-means++`) e della memoria tra `BADGE Naive Esplicito (2020, 2.56 GB)` vs `Fattorizzato Esatto` vs `Top-m` vs `PCA`, più piano 2D *Tempo Query vs AULC*.
5. **Grafico 5 — Copertura delle 100 Classi e Qualità del Batch Selezionato**:
   - Numero di **classi distinte coperte per batch (su 100)**, **Bilanciamento delle 100 classi** (`batch_class_balance`) e **Query Error Rate** per ogni metodo.

---

## 6. Setup Sperimentale e Stima Tempi su Kaggle (2× Tesla T4)

Rimuovendo `JL`, il piano diventa ancora più snello e rapido:
- **6 configurazioni su CIFAR-100 + `ResNet18(num_classes=100)`**:
  1. `BADGE_Exact` (baseline in $\mathbb{R}^{12{,}800}$)
  2. `BADGE_Top1` ($m=1$), `BADGE_Top5` ($m=5$), `BADGE_Top10` ($m=10$)
  3. `BADGE_PCA_64` ($p=64$), `BADGE_PCA_256` ($p=256$)
- **Budget**: `nStart = 2000`, `nQuery = 2000`, `nEnd = 20000` (9 round), `aug = 1`, `lr = 1e-3`, `max_epochs = 100`, `patience = 20`.
- **Durata stimata sulle 2× Tesla T4**:
  - **Con `REPS = 2` (6 configurazioni × 2 = 12 job, 6 per GPU)**: ~**60–75 minuti** totali (con *Save Version → Save & Run All*).
  - **Versione ancora più rapida (con `train_mode = warm` opzionale appreso dall'Esp. 2)**: ~**30–40 minuti** totali!
