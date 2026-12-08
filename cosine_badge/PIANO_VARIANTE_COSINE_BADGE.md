# Piano di Implementazione e Sperimentazione: Variante *Weighted Cosine BADGE* ($\alpha$-BADGE)

> Analisi teorica, architettura software **non invasiva** (nessun file originale della repository viene modificato) e piano sperimentale per confrontare **BADGE Base (Distanza Euclidea)** con la variante a **Distanza Coseno Pesata** al variare di $\alpha$.

---

## 1. Analisi Teorica della Proposta

### 1.1 Perché la distanza euclidea in BADGE mescola incertezza e direzione
In **BADGE originale** ([`query_strategies/badge_sampling.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/query_strategies/badge_sampling.py)), ogni punto non etichettato $x \in \mathcal{U}$ è rappresentato dal suo *gradient embedding* rispetto all'ultimo strato lineare:
$$g_x = \tilde{p}(x) \otimes z(x) \in \mathbb{R}^{C \cdot d}$$
dove $z(x) \in \mathbb{R}^d$ è l'embedding del penultimo strato e $\tilde{p}_c(x) = \mathbf{1}[c = \hat{y}(x)] - p_c(x) \in \mathbb{R}^C$ è il residuo di probabilità rispetto alla pseudo-etichetta $\hat{y}(x) = \arg\max_c p_c(x)$.

Durante il seeding `k-means++`, dato l'insieme dei centri già selezionati $S = \{c_1, \dots, c_{t-1}\}$, BADGE campiona il punto successivo con probabilità proporzionale a:
$$P_{\text{eucl}}(x) \propto \min_{c \in S} \|g_x - c\|_2^2$$

Sviluppando il quadrato della distanza euclidea rispetto a un centro $c$:
$$\|g_x - c\|_2^2 = \|g_x\|_2^2 + \|c\|_2^2 - 2\,\|g_x\|_2\,\|c\|_2 \cos\theta(g_x, c)$$

Emergono **due limiti strutturali** dovuti all'accoppiamento implicito tra norma (incertezza) e angolo (direzione dell'aggiornamento dei pesi):
1. **Falsa diversità su gradienti collineari**: se un punto $x$ ha **esattamente la stessa direzione** di un centro già scelto ($\cos\theta(g_x, c) = 1$, quindi aggiorna il modello nella medesima direzione ed è informativamente ridondante), ma ha norma diversa ($\|g_x\|_2 \neq \|c\|_2$), la sua distanza euclidea **non è zero**:
   $$\|g_x - c\|_2^2 = \left(\|g_x\|_2 - \|c\|_2\right)^2 > 0$$
   Di conseguenza BADGE può comunque selezionare punti direzionalmente ridondanti nel batch.
2. **Effetto di mascheramento dei centri ad alta norma**: il primo centro scelto da BADGE ha la norma massima nel pool ($\|c_1\|_2 = \max_u \|g_u\|_2$). Quando $\|c\|_2 \gg \|g_x\|_2$, il termine costante $\|c\|_2^2$ domina $\|g_x - c\|_2^2$, attenuando la sensibilità alle differenze angolari $\cos\theta(g_x, c)$ tra candidati con incertezza moderata ma direzioni ortogonali.

---

### 1.2 Formulazione matematica di *Weighted Cosine BADGE* ($\alpha$-BADGE)
La variante separa esplicitamente i due fattori definendo la **distanza coseno**:
$$\text{dist\_cos}(g_x, c) = 1 - \cos\theta(g_x, c) = 1 - \frac{\langle g_x, c \rangle}{\|g_x\|_2\,\|c\|_2} \in [0, 2]$$

Rispetto all'insieme dei centri già scelti $S = \{c_1, \dots, c_{t-1}\}$, poiché $\|g_x\|_2^\alpha$ non dipende da $c \in S$, il peso di campionamento è:
$$w_\alpha(x) = \min_{c \in S}\!\Big(\text{dist\_cos}(g_x, c) \cdot \|g_x\|_2^\alpha\Big) = \underbrace{\left(\min_{c \in S} \text{dist\_cos}(g_x, c)\right)}_{D_{\cos}(x, S)\;\text{(Diversità direzionale)}} \cdot \underbrace{\|g_x\|_2^\alpha}_{\text{(Incertezza)}}$$
e la probabilità di selezione al passo $t$ è $P_\alpha(x) = \frac{w_\alpha(x)}{\sum_{u \in \mathcal{U} \setminus S} w_\alpha(u)}$.

> [!IMPORTANT]
> **Interpretazione geometrica fondamentale (da evidenziare nella relazione):**  
> Per i vettori normalizzati sulla sfera unitaria $\hat{g}_x = g_x / \|g_x\|_2$ e $\hat{c} = c / \|c\|_2$, vale l'identità esatta:
> $$\|\hat{g}_x - \hat{c}\|_2^2 = 2\,(1 - \cos\theta(g_x, c)) = 2\,\text{dist\_cos}(g_x, c)$$
> Pertanto campionare con $w_\alpha(x) = D_{\cos}(x, S)\cdot \|g_x\|_2^\alpha$ equivale esattamente a eseguire **`k-means++` sferico sulle direzioni pure dei gradienti, ripesato per l'incertezza $\|g_x\|_2^\alpha$**:
> - se $\cos\theta(g_x, c) = 1$ (stessa direzione di un punto già nel batch), $w_\alpha(x) = 0$ sempre, eliminando la ridondanza collineare;
> - per **$\alpha = 2$**, $w_2(x) = \frac{1}{2}\|\hat{g}_x - \hat{c}\|_2^2 \cdot \|g_x\|_2^2$ mantiene la stessa scala quadratica nella norma $\|g_x\|_2^2$ di BADGE euclideo, ma rimuove la distorsione indotta dalla norma dei centri $\|c\|_2^2$.

### 1.3 Cosa succede al variare di $\alpha$ (Spettro Diversità $\leftrightarrow$ Incertezza)

| Valore di $\alpha$ | Regime teorico | Comportamento atteso sul batch selezionato |
|---|---|---|
| **$\alpha = 0$** | **Pura Diversità Angolare** (*Spherical k-means++*) | Ignora la magnitudine del gradiente ($\|g_x\|^0 = 1$): massimizza la separazione angolare tra i punti del batch, ma include molti punti "facili" a bassa incertezza. |
| **$\alpha \in \{0.5, 1\}$** | **Bilanciamento pro-diversità** | Esclude i punti già ben appresi ($\|g_x\| \approx 0$) ma impedisce a pochi outlier con norma altissima di monopolizzare il batch. |
| **$\alpha = 2$** | **Equilibrio quadratico (analogo sferico di BADGE)** | Scala quadratica su $\|g_x\|_2$ comparabile a BADGE base, ma con annullamento esatto delle direzioni già coperte ($D_{\cos}=0$). Candidato principale a eguagliare/superare BADGE base. |
| **$\alpha \in \{4, 8\}$** | **Dominanza dell'Incertezza** (*Quasi Top-K Norm*) | $\|g_x\|^\alpha$ amplifica esponenzialmente i punti con gradiente massimo: altissima incertezza media per punto, ma perdita di diversità e maggior ridondanza (specialmente con `nQuery` grandi). |

---

### 1.4 Fattorizzazione veloce (stessa complessità $O(m(C+d))$ di Zhang et al.)
Anche la variante coseno **non richiede mai di costruire i vettori in $\mathbb{R}^{C \cdot d}$**!  
Sfruttando il prodotto di Kronecker $g_x = \tilde{p}_x \otimes z_x$:
$$\|g_x\|_2 = \|\tilde{p}_x\|_2 \cdot \|z_x\|_2, \qquad \cos\theta(g_x, c) = \frac{\tilde{p}_x^\top \tilde{p}_c}{\|\tilde{p}_x\|_2 \|\tilde{p}_c\|_2} \cdot \frac{z_x^\top z_c}{\|z_x\|_2 \|z_c\|_2} = \langle \hat{p}_x, \hat{p}_c \rangle \cdot \langle \hat{z}_x, \hat{z}_c \rangle$$

Pre-normalizzando una sola volta a inizio round $\hat{p}_x = \tilde{p}_x / \|\tilde{p}_x\|_2 \in \mathbb{R}^C$ e $\hat{z}_x = z_x / \|z_x\|_2 \in \mathbb{R}^d$, l'aggiornamento delle distanze dal nuovo centro $c$ costa solo due prodotti matrice-vettore sottili:
$$\text{newD}_{\cos} = \operatorname{clip}\!\Big(1.0 - (\hat{P}\,\hat{p}_c) \odot (\hat{Z}\,\hat{z}_c),\; 0.0,\; 2.0\Big)$$
- **Stabilità numerica superiore**: non sottrae quadrati di norme grandi (evitando l'`assert` sui valori negativi di `badge_sampling.py`).
- **Gestione casi limite**:
  1. *Punti a gradiente quasi nullo* ($\|g_x\|_2 < \varepsilon = 10^{-12}$): la direzione $\hat{g}_x$ è indefinita $\implies$ peso forzato a `0.0` per qualunque $\alpha$ (incluso $\alpha=0$).
  2. *Scelta del 1° centro del batch ($t=1$)*: supportiamo due modalità configurabili:
     - `prob` (consigliata per lo studio di $\alpha$): campiona il 1° centro con $P_1(x) \propto \|g_x\|_2^\alpha$ (così per $\alpha=0$ la scelta iniziale è uniforme, mentre al crescere di $\alpha$ converge gradualmente verso `argmax`);
     - `argmax` (come BADGE base): sceglie $\arg\max_x \|g_x\|_2$ per $\alpha > 0$ e uniforme per $\alpha = 0$.
  3. *Senza reinserimento e fallback*: `weights[chosen_list] = 0.0` a ogni passo; se $\sum w_\alpha(x) = 0$, estrazione uniforme tra i punti non ancora scelti.

---

## 2. Architettura Software "Zero-Touch" (File Originali Intatti)

Per rispettare il vincolo di **non modificare alcun file originale della repository**, tutta l'implementazione vivrà in file nuovi e autonomi che importano i moduli esistenti dall'esterno (aggirando a runtime anche il problema di `import torchfile` di `query_strategies/__init__.py` tramite caricamento diretto di `strategy.py` con `importlib`).

```mermaid
flowchart LR
    subgraph ORIG["File Originali (NON MODIFICATI)"]
        DS["dataset.py"]
        RN["resnet.py / vgg.py"]
        ST["query_strategies/strategy.py"]
        BS["query_strategies/badge_sampling.py"]
    end

    subgraph NEW["Nuovi File in cosine_badge/"]
        CB["cosine_badge/samplers.py\n- EuclideanBadgeInstrumented\n- CosineBadgeSampling(alpha)"]
        RUN["cosine_badge/run_cosine_experiment.py\n(CLI standalone: --variant, --alpha, ...)"]
        PLT["cosine_badge/analyze_cosine_badge.py\n(Grafici Pareto, Learning Curves, CSV)"]
    end

    DS --> RUN
    RN --> RUN
    ST --> CB
    CB --> RUN
    RUN -->|"metrics.csv + cm.npy"| PLT
```

### Elenco dei nuovi file previsti
1. **`cosine_badge/__init__.py`** e **`cosine_badge/samplers.py`**:
   - Carica `Strategy` direttamente da `query_strategies/strategy.py` (senza passare per `query_strategies/__init__.py`, così funziona subito su Kaggle e in locale senza toccare `badge_sampling.py` o `bait_sampling.py`).
   - Definisce una sottoclasse base strumentata `BadgeMetricsBase(Strategy)` che risolve in override il bug `VGG`/`linMod` di `get_embedding` e restituisce il conteggio epoche da `train()`, senza modificare `strategy.py`.
   - Implementa **`EuclideanBadgeInstrumented`**: algoritmo **identico al 100% a BADGE base**, ma che registra le stesse metriche angolari/norma sul batch scelto.
   - Implementa **`CosineBadgeSampling`**: variante con parametro `alpha` e `first_center` (`'prob'` o `'argmax'`).
2. **`cosine_badge/run_cosine_experiment.py`**:
   - Nuovo entry-point CLI (parallelo a `run.py`) con parametri `--variant {euclidean,cosine}`, `--alpha`, `--first_center`, `--data`, `--model`, `--nStart`, `--nQuery`, `--nEnd`, `--nEmb`, `--lr`, `--aug`, `--rep`, `--out_dir`.
   - Include un wrapper pulito per `DataHandler1` (così anche `FashionMNIST` funziona senza toccare `dataset.py`).
   - Salva per ogni run `metrics.csv`, `output.txt` e `confusion_matrix.npy`.
3. **`cosine_badge/analyze_cosine_badge.py`** *(+ versione pronta in celle in `cosine_badge/KAGGLE_COSINE_PIPELINE.md` per Kaggle a 2× T4)*:
   - Aggrega tutte le run (`euclidean` vs `cosine` ai vari $\alpha$) su più repliche e produce automaticamente tabelle CSV + i grafici comparativi in PDF e PNG.

---

## 3. Cosa Misurare e Mostrare per Evidenziare le Differenze con BADGE Base

Per dimostrare chiaramente l'effetto della variante rispetto a BADGE base, misureremo **due famiglie di evidenze**: (A) come cambia geometricamente il batch scelto, (B) come questo impatta l'apprendimento del modello.

### 3.1 Metriche chiave registrate a ogni round
Oltre alle metriche già viste (`test_acc`, `f1_macro`, `precision_macro`, `recall_macro`, `test_loss`, `AULC`, `query_error_rate`, `batch_class_balance`, `query_time_s`, `train_epochs`), aggiungiamo **3 metriche geometriche specifiche per il confronto Euclideo vs Coseno** (calcolate istantaneamente sul batch scelto $B$ di dimensione $K$ tramite $S_{ij} = (\hat{p}_i^\top \hat{p}_j)(\hat{z}_i^\top \hat{z}_j)$):

1. **`mean_pairwise_cosine_dist`** $= \frac{1}{K(K-1)} \sum_{i \neq j} (1 - \cos\theta(g_i, g_j))$:
   - Misura la **diversità direzionale effettiva** dentro il batch. Deve risultare massima per $\alpha = 0$ e decrescere al crescere di $\alpha$.
2. **`max_neighbor_cosine_sim`** $= \frac{1}{K} \sum_{i=1}^K \max_{j \neq i} \cos\theta(g_i, g_j)$:
   - Misura direttamente la **ridondanza collineare** (quanto ogni punto scelto ha un "gemello direzionale" quasi parallelo nello stesso batch). È la metrica che mette a nudo il difetto teorico della distanza euclidea!
3. **`uncertainty_gain_ratio`** $= \frac{\text{media}_{x \in B}\|g_x\|_2}{\text{media}_{u \in \mathcal{U}}\|g_u\|_2}$:
   - Misura di quante volte la norma dei gradienti scelti supera quella media del pool non etichettato (cresce monotonicamente con $\alpha$).

---

### 3.2 I 5 Grafici Principali da Inserire nella Relazione / Presentazione

1. **Grafico 1 — Frontiera di Pareto Incertezza vs Diversità Direzionale (il grafico più importante)**:
   - *Asse X*: `mean_pairwise_cosine_dist` (Diversità angolare intra-batch).
   - *Asse Y*: `uncertainty_gain_ratio` o `grad_norm_sel_mean` (Incertezza del batch).
   - Mostra come al variare di $\alpha \in \{0, 0.5, 1, 2, 4, 8\}$ Cosine-BADGE tracci una **curva di trade-off controllabile** da pura diversità a pura incertezza, mentre **BADGE Euclideo** si colloca in un singolo punto fisso (e permette di vedere se a parità di incertezza Cosine-BADGE ottiene maggiore diversità angolare!).
2. **Grafico 2 — Ridondanza Collineare (`max_neighbor_cosine_sim`) e Bilanciamento Classi al variare di $\alpha$**:
   - Barplot / curve nel tempo che mostrano come BADGE Euclideo e valori alti di $\alpha$ peschino coppie di gradienti quasi paralleli ($\cos\theta \to 1$), mentre Cosine-BADGE con $\alpha \in [0, 2]$ riduca drasticamente i duplicati direzionali migliorando il bilanciamento delle classi.
3. **Grafico 3 — Learning Curves comparative (`Test Accuracy` e `Macro F1` vs `# Etichette`)**:
   - Sovrapposizione diretta di **BADGE Base (Euclideo)** (linea tratteggiata nera di riferimento) contro **Cosine-BADGE** per i vari $\alpha$, con bande di errore sulle repliche.
4. **Grafico 4 — Curva di Ablation: AULC e Accuracy Finale in funzione di $\alpha$ per due Batch Size (`nQuery` piccola vs grande)**:
   - Confronta p.es. `nQuery = 100` contro `nQuery = 500` (o `1000`): evidenzia che quando il batch diventa grande la penalizzazione della ridondanza direzionale diventa cruciale e il picco ottimale di $\alpha$ si sposta verso valori moderati ($\alpha \approx 1\text{–}2$), mentre $\alpha$ troppo grandi degradano.
5. **Grafico 5 — Confronto Tempi di Query (`query_time_s`)**:
   - Verifica empirica che grazie alla fattorizzazione $\langle \hat{p}_x, \hat{p}_c\rangle \langle \hat{z}_x, \hat{z}_c\rangle$ la variante Coseno ha lo stesso costo computazionale (o leggermente inferiore) di BADGE Euclideo.

---

## 4. Piano degli Esperimenti Consigliato (per Kaggle 2× T4 o RX 6800 XT)

Per ottenere differenze nette senza sprecare ore di GPU:

### Esperimento A — Studio completo al variare di $\alpha$ e `nQuery` (Veloce, ~25–35 min su 2× T4)
- **Dataset consigliato**: **`FashionMNIST`** (molto più indicativo di `MNIST` perché non satura subito al 92% e ha forti ambiguità tra classi simili come *Shirt/T-shirt/Pullover/Coat*, pur avendo la stessa identica velocità di calcolo `28×28`!). *(Opzionalmente ripetibile anche su `MNIST`.)*
- **Modello**: `mlp` (`nEmb = 128`, `nStart = 100`, `nEnd = 3100`).
- **Configurazioni da confrontare**:
  - `BADGE_Euclidean` (baseline originale)
  - `Cosine_a0` ($\alpha = 0$), `Cosine_a0.5` ($\alpha = 0.5$), `Cosine_a1` ($\alpha = 1$), `Cosine_a2` ($\alpha = 2$), `Cosine_a4` ($\alpha = 4$), `Cosine_a8` ($\alpha = 8$)
- **Due regimi di batch**: `nQuery = 100` (batch piccolo) e `nQuery = 500` (batch grande).
- **Repliche**: `2` o `3` repliche (con **stesso seed iniziale `nStart`** per replica tra tutte le varianti, così tutte partono esattamente dagli stessi 100 punti etichettati al Round 0 e ogni differenza dal Round 1 in poi è dovuta *esclusivamente* alla metrica di distanza!).

### Esperimento B — Validazione su Rete Convoluzionale Profonda (~1–1.5 ore su 2× T4)
- **Dataset & Modello**: **`CIFAR10` + `resnet` (`ResNet18`)**.
- **Budget**: `nStart = 100`, `nQuery = 1000`, `nEnd = 10100` (10 round).
- **Selezione mirata**: `BADGE_Euclidean` vs `Cosine` con i 3–4 valori più significativi emersi dall'Esperimento A (es. $\alpha \in \{0, 1, 2, 4\}$), `2` repliche con seed iniziale accoppiato.

---

## 5. Step Operativi di Implementazione

1. **Step 1**: Creare `cosine_badge/__init__.py` e `cosine_badge/samplers.py` con `EuclideanBadgeInstrumented` e `CosineBadgeSampling(alpha, first_center)`.
2. **Step 2**: Creare `cosine_badge/run_cosine_experiment.py` con supporto a seed accoppiati per replica (`--seed`), salvataggio di tutte le metriche (incluse le 3 nuove metriche angolari) e zero modifiche ai file originali.
3. **Step 3**: Creare `cosine_badge/analyze_cosine_badge.py` per generare i 5 grafici comparativi e la tabella riassuntiva LaTeX/CSV.
4. **Step 4**: Fornire le celle pronte per lanciare gli esperimenti in parallelo sulle **2× T4 di Kaggle** puntando direttamente alla repo clonata in `/kaggle/working/prog_ML` (con output e dataset salvati in `/kaggle/working/...` fuori dalla cartella Git, così i `git pull` restano sempre puliti).
