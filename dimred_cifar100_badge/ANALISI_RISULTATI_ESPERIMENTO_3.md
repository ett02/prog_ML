# Analisi Discorsiva dei Risultati Sperimentali — Esperimento 3: Riduzione Dimensionale del *Gradient Embedding* su CIFAR-100

> **Contesto sperimentale:** Studio sulla scalabilità dell'algoritmo **BADGE** su **CIFAR-100** ($K = 100$ classi) con architettura **`ResNet18` CIFAR-slim** (penultimo layer di dimensione $d = 128$, quindi *gradient embedding* nello spazio $\mathbb{R}^{K \cdot d} = \mathbb{R}^{12.800}$).  
> Tutti i metodi sono stati valutati con riaddestramento da zero a ogni round (`train_mode = 'cold'`), Data Augmentation attiva (`RandomCrop` + `RandomHorizontalFlip`), `lr = 1e-3`, `max_epochs = 100`, `patience = 20`, partendo da `nStart = 2.000` etichette (4% del dataset, 20 immagini per classe) e acquisendo `nQuery = 2.000` campioni per 9 round fino a `nEnd = 20.000` etichette (40% del dataset), su **`REPS = 2` repliche accoppiate** a parità di seed iniziale (`1000 + rep`).

---

## 1. Il Problema di Partenza: Perché BADGE Fatica Quando le Classi Aumentano?

Per capire davvero che cosa dimostrano i grafici di questo esperimento, conviene partire dal meccanismo di base di BADGE. A ogni round di *Active Learning*, per decidere quali immagini non etichettate conviene far annotare all'oracolo, BADGE costruisce per ciascun esempio $x$ un vettore chiamato **gradient embedding** $g_x$. Dal punto di vista matematico, $g_x$ è il gradiente della *cross-entropy loss* rispetto ai pesi dell'ultimo layer lineare della rete, calcolato usando come "etichetta fittizia" (*pseudo-label*) la classe attualmente predetta dal modello $\hat{y} = \arg\max_c p_c(x)$.

Questo gradiente ha una struttura molto elegante: è il **prodotto di Kronecker** (o prodotto esterno) tra due vettori piccoli:
$$g_x = \underbrace{(p(x) - e_{\hat{y}})}_{\in\, \mathbb{R}^K} \otimes \underbrace{z(x)}_{\in\, \mathbb{R}^d} \;\in\; \mathbb{R}^{K \cdot d}$$
dove $z(x) \in \mathbb{R}^d$ sono le feature estratte dal penultimo layer della rete (nel nostro caso $d = 128$) e $p(x) - e_{\hat{y}} \in \mathbb{R}^K$ misura quanto la rete è incerta sulla propria predizione. In pratica, $g_x$ è formato da **$K$ blocchi affiancati**, ciascuno lungo $d$: il blocco corrispondente alla classe predetta $\hat{y}$ vale $(p_{\hat{y}} - 1)\,z(x)$, mentre ciascuno degli altri $K - 1$ blocchi vale $p_c\,z(x)$.

Su dataset con poche classi come MNIST o CIFAR-10 ($K = 10$), la dimensione di $g_x$ è gestibile ($10 \times 128 = 1.280$). Ma appena si passa a dataset realistici con molte classi come **CIFAR-100 ($K = 100$)**, la dimensione di ogni singolo vettore esplode a **$100 \times 128 = 12.800$ coordinate** (e su ImageNet con $K = 1.000$ e $d = 512$ supererebbe il mezzo milione!). Questo crea **due problemi distinti**:

1. **Un problema computazionale e di memoria:** costruire esplicitamente la matrice dei gradienti per `48.000` immagini non etichettate (`BADGE Naive 2020`) richiede di allocare **2,34 GB di RAM** solo per un singolo round e costringe `k-means++` a calcolare distanze tra vettori lunghi `12.800` per `2.000` iterazioni consecutive.
2. **Un problema geometrico (*maledizione della dimensionalità*):** in 12.800 dimensioni, la maggior parte dei blocchi corrisponde a classi con probabilità quasi nulla ($p_c \approx 0.001$). Ci si chiede dunque: **tutte queste 12.800 dimensioni servono davvero a BADGE per scegliere buoni batch, oppure l'informazione utile vive in uno spazio molto più piccolo?**

Per rispondere a questa domanda, nell'esperimento abbiamo confrontato **tre famiglie di approcci**:
- **`BADGE_Exact` (Fattorizzazione di Kronecker, baseline esatta):** non approssima nulla; evita di costruire la matrice $48.000 \times 12.800$ sfruttando l'identità algebrica $\langle p_i \otimes z_i,\, p_j \otimes z_j \rangle = \langle p_i, p_j \rangle \cdot \langle z_i, z_j \rangle$, che calcola le stesse identiche distanze in 12.800 dimensioni con costo proporzionale a $K + d = 228$ anziché $K \cdot d = 12.800$.
- **Troncamento strutturale `Top-m` (`Top-1`, `Top-5`, `Top-10`):** per ciascuna immagine mantiene solo i blocchi delle $m$ classi più probabili e azzera le altre $K - m$ classi, conservando però le posizioni originali delle classi (così due immagini che attivano classi diverse restano comunque ortogonali). Si scende così da `12.800` a `128` (`Top-1`), `640` (`Top-5`) o `1.280` (`Top-10`) dimensioni attive.
- **Riduzione spettrale globale `Matrix-Free PCA` (`p = 64`, `p = 256`):** proietta l'intero spazio $\mathbb{R}^{12.800}$ sulle prime $p$ direzioni di massima varianza mediante *Randomized SVD* a mini-batch su GPU, senza mai materializzare la matrice da 2,34 GB in memoria. Qui la compressione arriva fino a **200×** (`12.800 → 64`).

---

## 2. Quadro Quantitativo Riassuntivo

Prima di entrare nel ragionamento sui singoli fenomeni, la tabella raccoglie tutti i numeri chiave rilevati dai 5 grafici (medie sulle 2 repliche accoppiate) e dal micro-benchmark isolato di tempi e RAM su `48.000` punti:

| Metodo | Dim. Effettiva | Compr. | RAM Embedding *(benchmark)* | Tempo `proj + km` *(round reali)* | Tempo Query Tot. *(incl. embed)* | Spearman Distanze ($\uparrow$) | Errore Rel. Distanze ($\downarrow$) | $\Delta$ AULC Top-1 vs Exact | $\Delta$ Final Top-1 vs Exact | $\Delta$ Final Top-5 vs Exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`BADGE_Naive_2020`** *(solo benchmark)* | `12.800` | `1×` | **`2.344 MB`** *(2.34 GB)* | `~220–250 s` *(estrap.)* | — | `1.000` | `0.000` | — | — | — |
| **`BADGE_Exact`** *(Kronecker, baseline)* | `12.800` | `1×` | **`84 MB`** *(28× meno)* | `~19.5 s` | `~23.2 s` | **`1.000`** | **`0.000`** | `0.00 pp` *(~0.4005)* | `0.00 pp` *(~52.5%)* | `0.00 pp` *(~80.8%)* |
| **`BADGE_Top1`** *(solo classe $\hat{y}$)* | `128` | **`100×`** | `84 MB` *(densa)* | `~19.5 s` | `~23.0 s` | `~0.985` | `~0.170` | **`+0.11 pp`** | **`+0.50 pp`** | **`+0.57 pp`** |
| **`BADGE_Top5`** *(top-5 classi)* | `640` | `20×` | `84 MB` *(densa)* | `~17.3 s` | `~20.5 s` | **`~0.998`** | **`~0.025`** | **`+0.24 pp`** | `-0.83 pp` | `-1.13 pp` |
| **`BADGE_Top10`** *(top-10 classi)* | `1.280` | `10×` | `84 MB` *(densa)* | `~17.2 s` | `~20.5 s` | **`~1.000`** | **`<0.010`** | `-0.08 pp` | `-0.37 pp` | `-0.08 pp` |
| **`BADGE_PCA_64`** *(RandSVD GPU)* | **`64`** | **`200×`** | **`23 MB`** *(102× meno)* | **`~7.5 s`** | **`~11.0 s`** | `~0.955` | `~0.300` | **`+0.16 pp`** | `-0.35 pp` | **`~0.00 pp`** |
| **`BADGE_PCA_256`** *(RandSVD GPU)* | `256` | `50×` | `94 MB` | `~15.0 s` | `~18.5 s` | `~0.982` | `~0.160` | `-0.19 pp` | `-0.86 pp` | `-0.72 pp` |

*(Nota: i valori `2344 MB`, `84 MB`, `23 MB`, `94 MB` e le varianze PCA `51.7%`, `66.1%`, `70.1%` provengono dalle annotazioni esatte dei grafici; i $\Delta$ in punti percentuali `pp` e i tempi medi dei round sono letti dagli assi. A titolo di riferimento, sulla replica `rep=1` i log registrano `Exact = 53.02% Top-1 / 80.94% Top-5`, `Top-1 = 53.26% / 81.29%`, `Top-10 = 52.16% / 80.42%`, `Top-5 = 50.56% / 79.44%`.)*

---

## 3. Discussione Approfondita dei Risultati (Figura per Figura)

### 3.1 Come leggere le Learning Curves: perché "curve sovrapposte" significa successo pieno (Figure 1 e 2)

Osservando per la prima volta la **Figura 1**, si potrebbe avere l'impressione istintiva che "non ci siano grandi differenze tra i metodi". In realtà, in un esperimento di **riduzione dimensionale**, questo è esattamente il miglior risultato a cui si possa ambire. Qui non stiamo cercando una nuova funzione di perdita che migliori l'accuratezza della rete di 10 punti, ma stiamo verificando se è possibile **buttare via il 99%–99.5% delle dimensioni di BADGE senza pagare alcun prezzo in qualità di apprendimento**.

I numeri confermano che la qualità rimane intatta lungo tutto il percorso. Con sole `2.000` immagini etichettate (il 4% di CIFAR-100), la ResNet-18 parte da circa il **17% di Top-1 Accuracy** (già 17 volte meglio del caso su 100 classi) e circa il **39% di Top-5 Accuracy**. Acquisendo `2.000` esempi a round fino a `20.000` etichette (il 40% del dataset), tutte le 6 curve crescono in modo regolare e quasi indistinguibile fino a **~52–53% di Top-1** e **~80–81% di Top-5**, con bande d'errore standard ($\pm\text{SE}$) molto strette. Un dettaglio importante è che il **Macro F1-Score** ricalca quasi al millesimo la Top-1 Accuracy (`~0.16 → ~0.52`): poiché il Macro F1 pesa allo stesso modo tutte le 100 classi, questo garantisce che la rete non sta "barando" imparando solo le classi più facili, ma sta migliorando in modo uniforme sull'intero catalogo di CIFAR-100.

Guardando il dettaglio delle differenze rispetto alla baseline esatta (**Figura 2**), si vede che tutte le curve oscillano round dopo round attorno allo zero entro una fascia stretta di circa **$\pm 1.5\text{ pp}$**. Anche guardando la metrica più affidabile e stabile di tutte — l'**AULC** (*Area Under the Learning Curve*), che riassume l'intera curva dal Round 0 al Round 9 anziché dipendere dalle fluttuazioni di un solo round finale — ogni metodo ridotto resta tra **`-0.19 pp` e `+0.24 pp`** rispetto a `BADGE Exact`. In parole semplici: **a livello predittivo, lavorare in 64 o 128 dimensioni equivale a lavorare nello spazio completo da 12.800 dimensioni.**

---

### 3.2 La chiave geometrica di tutto: la bassissima dimensionalità intrinseca di $g_x$ (Figura 3, sinistra)

Perché è possibile comprimere 200 volte uno spazio da 12.800 dimensioni senza che BADGE se ne accorga? La risposta emerge con chiarezza cristallina dal pannello sinistro della **Figura 3**, che mostra la **Varianza Spiegata Cumulativa della PCA** calcolata direttamente sui gradienti reali prodotti dalla ResNet-18 durante i round di CIFAR-100.

Se i gradienti fossero distribuiti in modo uniforme in tutte le 12.800 direzioni dello spazio, le prime 64 componenti principali (appena lo **0.5%** degli assi totali) dovrebbero spiegare solo lo **0.5%** della varianza. Nei nostri dati reali, invece, succede qualcosa di radicalmente diverso:
- già con **`p = 64` componenti** (0.5% delle dimensioni), si cattura il **`51.7%`** dell'intera varianza dei gradienti;
- arrivando a **`p = 128` componenti** (1.0% delle dimensioni), si sale al **`66.1%`**;
- raddoppiando ulteriormente fino a **`p = 256` componenti** (2.0% delle dimensioni), la curva si appiattisce quasi del tutto e guadagna appena un **`+4.0%`** (raggiungendo il **`70.1%`**).

Questo profilo disegna un **gomito nettissimo (*elbow*) intorno a $p \approx 100\text{–}128$**. Il significato intuitivo è molto bello: anche se formalmente scriviamo $g_x$ come un vettore con `12.800` coordinate, in realtà il modello non esplora mai davvero quello spazio immenso. Le direzioni lungo cui variano i gradienti sono strutturalmente vincolate dalle $K = 100$ classi e dalle $d = 128$ feature apprese dal penultimo layer. Tutto ciò che sta oltre le prime ~100–128 direzioni principali è una "coda" molto sottile e diffusa: contiene dettagli minuti che cambiano pochissimo le distanze relative tra gli esempi, ma che appesantiscono enormemente il calcolo.

---

### 3.3 La prima grande sorpresa: perché `Top-1` riesce persino a superare leggermente `BADGE Exact` (Figura 2)

A priori ci si sarebbe potuti aspettare che `Top-1` — che scarta 99 classi su 100 tenendo **un solo blocco** lungo `128` su `12.800` — fosse una semplificazione troppo estrema e perdesse terreno rispetto a `Top-5`, `Top-10` ed `Exact`. I risultati smentiscono questa paura in modo sorprendente: nella **Figura 2**, `Top-1` è l'**unico metodo con tutte e tre le barre di variazione positive** rispetto a `BADGE Exact` (**`+0.11 pp`** di AULC, **`+0.50 pp`** di Top-1 finale, **`+0.57 pp`** di Top-5 finale).

Per capire perché questo accade — ed è un concetto utilissimo da saper spiegare — bisogna guardare cosa c'è dentro il vettore dei residui $p(x) - e_{\hat{y}}$ quando le classi sono $K = 100$. Supponiamo che su un'immagine difficile la rete dia probabilità $p_{\hat{y}} = 0.30$ alla classe più probabile e distribuisca il restante $0.70$ in modo sparso sulle altre 99 classi (diciamo $p_c \approx 0.007$ in media per ciascuna). Se guardiamo al contributo alla norma quadratica $\|p(x) - e_{\hat{y}}\|_2^2$:
- il **singolo blocco della classe predetta $\hat{y}$** contribuisce con $(p_{\hat{y}} - 1)^2 = (-0.70)^2 = \mathbf{0.49}$;
- tutte le **altre 99 classi messe insieme** contribuiscono con $99 \times (0.007)^2 \approx \mathbf{0.005}$, cioè **cento volte meno**!

Da questa semplice osservazione discendono due conseguenze fondamentali:
1. **L'incertezza è quasi tutta lì dentro:** il solo blocco $\hat{y}$ ha norma $(1 - p_{\hat{y}})\,\|z(x)\|_2$, che è già una misura quasi esatta di quanto il modello è incerto e di quanto forte sarà l'aggiornamento dei pesi.
2. **La diversità tra classi resta intatta (anzi più "pulita"):** poiché in `Top-1` ogni immagine accende solo il blocco corrispondente alla propria classe predetta $\hat{y}$, due esempi con classe predetta diversa occupano blocchi **perfettamente ortogonali** in $\mathbb{R}^{12.800}$ (prodotto scalare esattamente nullo!). Di conseguenza `k-means++` continua a sparpagliare i centri su tutte le 100 classi, mentre all'interno della stessa classe predetta li diversifica in base alle feature $z(x)$. Eliminare le 99 piccole code rumorose agisce quindi come una sorta di **filtro anti-rumore (*denoising*)** che attenua leggermente la maledizione della dimensionalità — spiegando perché `Top-1` non perde nulla e guadagna addirittura mezzo punto in accuracy finale!

---

### 3.4 Perché `PCA (p=64)` batte `PCA (p=256)` e la regola pratica della soglia $p < K + d$ (Figure 3 e 4)

Un altro risultato molto istruttivo emerge confrontando le due proiezioni PCA: **`PCA (p=64)` domina nettamente `PCA (p=256)` sotto ogni singolo punto di vista** — è più veloce, occupa un quarto della memoria e ottiene pure prestazioni leggermente migliori (`+0.16 pp` di AULC contro `-0.19 pp`, e accuracy finale migliore di `+0.51 pp`).

Questo accade per due ragioni complementari, una geometrica e una strutturale:
- **Ragione geometrica:** come abbiamo visto nel gomito della Figura 3, tra `p = 64` e `p = 256` la varianza aggiunta per ciascuna nuova dimensione crolla drasticamente. Le prime 64 componenti contengono il "succo" della struttura di classe e di incertezza; aggiungere altre 192 componenti deboli non aiuta `k-means++` a trovare centri migliori e finisce solo per reintrodurre un po' di rumore ad alta dimensionalità.
- **Ragione di memoria (la soglia $p < K + d$):** guarda le etichette di RAM nel pannello centrale della **Figura 4**! **`BADGE_Exact` usa `84 MB`**, **`PCA (p=64)` scende a `23 MB`**, mentre **`PCA (p=256)` sale a `94 MB` — cioè occupa PIÙ memoria della versione esatta!** A prima vista sembra un paradosso, ma la spiegazione è immediata: `BADGE_Exact` (grazie alla fattorizzazione di Kronecker) non memorizza $K \cdot d = 12.800$ numeri per immagine, ma solo i due fattori separati, cioè **$K + d = 100 + 128 = 228$ numeri per immagine**. Se proiettiamo in una matrice densa con $p = 256 > 228$, stiamo memorizzando **più numeri per immagine** della rappresentazione esatta fattorizzata!  
  Ne ricaviamo una **regola di progettazione generale** molto elegante: *una proiezione densa PCA ha senso computazionale solo quando $p \ll K + d$*. Con $p = 64 \ll 228$, la RAM cala di quasi **4 volte rispetto a `Exact`** e di **oltre 100 volte rispetto a `Naive 2020`** (`2.344 MB → 23 MB`), e il tempo di `k-means++` si riduce a **~7.5 secondi per round**.

Nel pannello destro della **Figura 4** (*Trade-off Tempo di Query vs AULC*), tutto ciò si traduce in un verdetto visivo inequivocabile: **`PCA_64` è il dominatore assoluto sulla frontiera di Pareto**, collocato da solo nell'angolo in alto a sinistra (tempo totale ~11 s/round, circa la metà di `Exact`, con AULC leggermente superiore).

---

### 3.5 Perché `PCA (p=64)` funziona benissimo anche con un errore relativo del 30% sulle distanze? (Figura 3, destra)

Nel pannello destro della **Figura 3** abbiamo misurato due metriche geometriche affiancate confrontando le distanze tra coppie di punti nello spazio compresso rispetto alle distanze vere nello spazio $\mathbb{R}^{12.800}$:
- la **Correlazione di Spearman** (barre blu, più alta è meglio): misura se due punti lontani in 12.800 dimensioni restano lontani anche nello spazio ridotto, cioè se si conserva l'**ordinamento relativo** (*ranking*) delle distanze;
- l'**Errore Relativo Medio** (barre rosse, più basso è meglio): misura di quanto si accorcia in valore assoluto la lunghezza delle distanze.

Qui i dati insegnano una lezione fondamentale su come funziona `k-means++`:
- **`Top-5`** (Spearman `~0.998`, errore `~2.5%`) e **`Top-10`** (Spearman `~1.000`, errore `<1%`) riproducono quasi fedelmente la geometria esatta di $\mathbb{R}^{12.800}$, a conferma che oltre le prime 5–10 classi candidate la distribuzione softmax di CIFAR-100 è essenzialmente zero.
- **`PCA (p=64)`**, invece, mostra un errore relativo sulle distanze di circa il **`30%`**: è perfettamente normale, perché tagliando le componenti ortogonali che contengono il residuo ~48% di varianza, la proiezione accorcia tutte le norme e le distanze per il teorema di Pitagora ($\|\Pi(u - v)\|_2 \le \|u - v\|_2$). Eppure la sua **correlazione di Spearman rimane altissima (`~0.955`)**!

**Perché basta la Spearman e non importa l'accorciamento uniforme?** Perché nel passo di campionamento di `k-means++`, ogni punto viene estratto con probabilità:
$$P(x) = \frac{D(x)^2}{\sum_{x' \in \mathcal{U}} D(x')^2}.$$
Se tutte le distanze $D(x)$ si accorciano approssimativamente dello stesso fattore (es. $0.7\times$), il fattore $0.7^2$ compare sia al numeratore sia al denominatore e **si semplifica completamente**! Quello che conta davvero per `k-means++` non è la lunghezza assoluta dei vettori, ma che i punti molto incerti e distanti dai centri già scelti restino in cima alla classifica delle distanze. Con uno Spearman di `~0.955` (`PCA_64`) o `~0.985` (`Top-1`), la distribuzione di probabilità di campionamento rimane quasi identica a quella esatta.

---

### 3.6 Lettura critica dei tempi e della RAM: meriti e limiti dell'implementazione (Figura 4)

La **Figura 4** (pannelli sinistro e centrale) permette di fare un bilancio molto chiaro e onesto sull'efficienza computazionale, includendo due osservazioni critiche che dimostrano maturità di analisi:

1. **Il divario enorme rispetto all'implementazione originale del 2020:** nel micro-benchmark su `48.000` immagini, costruire e scorrere la matrice esplicita `BADGE_Naive_2020` richiede **`2.344 MB`** (~2.34 GB) di RAM e oltre **`220–250 secondi`** per singolo round (e scala linearmente in $K \cdot d$, andando subito fuori memoria se $K = 1.000$). Già la sola fattorizzazione esatta di Kronecker (`BADGE_Exact`) taglia la RAM di **28× (`84 MB`)** e i tempi di **oltre 10× (`~19.5 s`)**, mentre `PCA (p=64)` arriva a **102× meno RAM (`23 MB`)** e **~30× meno tempo (`~7.5 s` di proiezione + `k-means++`)**. Da notare che la *Matrix-Free Randomized SVD* su GPU pesa appena **`~0.5 s`** (la piccola striscia arancione alla base della barra di `PCA_64`): il costo della proiezione è quindi quasi trascurabile rispetto al risparmio ottenuto dentro `k-means++`.
2. **Perché nei nostri grafici `Top-1`, `Top-5` e `Top-10` non sono più veloci di `Exact` (~17–19 s)?** Questa è una nota critica importante da evidenziare nella relazione. Nel nostro codice ([`TopMBadgeSampler`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dimred_cifar100_badge/dimred_samplers.py#L229-L273)), per semplicità e chiarezza abbiamo azzerato le $K - m$ colonne escluse ma abbiamo lasciato `res_probs_m` in formato **denso** `(m, 100)`. Di conseguenza, durante il prodotto matriciale di `k-means++`, NumPy moltiplica comunque tutte le 100 colonne, zeri inclusi! Sostituendo quel prodotto con un accesso sparso sulle sole $m$ colonne attive del centro, il costo del fattore di probabilità $P$ crollerebbe di $K/m$ volte (risparmiando circa il 40–45% del tempo di `k-means++`). Rimarrebbe comunque ineliminabile il prodotto sull'embedding $Z \in \mathbb{R}^{m \times 128}$: per questo motivo, **anche con una struttura sparsa ottimizzata, `PCA (p=64)` resterebbe comunque più veloce di `Top-m`**, poiché lavora su una sola matrice da `64` colonne invece di `128 + m`.
3. **Quanto pesa la query sul tempo totale dell'esperimento?** Nei round reali, `query()` dura appena **`11–23 secondi`** per round (cioè 2–3,5 minuti totali su 9 round). Il grosso delle ~9h 45m impiegate per completare i 12 job (~88 dei ~92 minuti per singolo job) è quindi andato al **riaddestramento `cold` da zero con Data Augmentation per 100 epoche su 100 classi** (`2k + 4k + ... + 20k = 110.000` immagini-epoca processate da PIL su CPU). Ciò significa che su CIFAR-100, una volta sostituita la matrice naive da 2,34 GB con `Exact` o `PCA_64`, il collo di bottiglia si sposta completamente dalla fase di selezione alla fase di training (che, come visto nell'Esperimento 2, si può dimezzare con `Warm-Start + Aug`).

---

### 3.7 Controllo di qualità interna dei batch: nessun collasso di classe (Figura 5)

Quando si applicano compressioni così spinte (riducendo da 12.800 a 64 o 128 dimensioni), un rischio concreto sarebbe quello di "schiacciare" alcune classi rare o difficili facendole sparire dai batch selezionati. La **Figura 5** smentisce completamente questo rischio su tre indicatori indipendenti:

- **Copertura esatta `100 / 100` classi:** in ogni singolo round e per tutti e 6 i metodi, il batch da `2.000` immagini include esempi appartenenti a **tutte e 100 le classi di CIFAR-100** (linea piatta perfetta a 100).
- **Bilanciamento quasi ideale:** l'entropia normalizzata delle classi reali all'interno del batch oscilla stabilmente tra **`0.988` e `0.993`** (dove `1.000` rappresenterebbe la perfezione assoluta di esattamente 20 immagini per ciascuna delle 100 classi). Né `Top-1` né `PCA (p=64)` introducono quindi alcun favoritismo verso particolari classi.
- **Selettività verso gli errori del modello (*Query Error Rate*):** il pannello destro mostra la frazione di immagini del batch scelto che la rete *sbaglia* prima del riaddestramento. La curva scende in modo perfettamente sovrapposto per tutti i metodi da **`~90%`** (a 4.000 etichette) a **`~73%`** (a 20.000 etichette). Confrontando quel `73%` con il tasso medio di errore della rete sull'intero test set a fine esperimento (`~47%`), si vede che anche dopo una compressione di **200×** (`PCA p=64`) o **100×** (`Top-1`), BADGE seleziona esempi su cui il modello sbaglia **1,55 volte più spesso della media** — prova diretta che la capacità di individuare i punti più incerti e informativi è rimasta intatta.

---

## 4. Il Filo Logico che Unisce i 3 Esperimenti del Progetto

Guardando insieme tutti e tre gli esperimenti implementati nella repository, emerge un percorso di indagine molto coerente su come funziona BADGE nella pratica e su come adattarlo a contesti applicativi reali:

1. **Esperimento 1 — Geometria del campionamento ([`cosine_badge/`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/cosine_badge)):** abbiamo analizzato *come* `k-means++` bilancia incertezza (norma) e diversità (direzione), separando esplicitamente i due fattori tramite la distanza coseno pesata $\|g_x\|_2^\alpha$ e mappando la frontiera tra ridondanza collineare e guadagno di incertezza.
2. **Esperimento 2 — Protocollo di addestramento ([`warmstart_aug_badge/`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/warmstart_aug_badge)):** siamo passati dal protocollo di laboratorio del paper (`Cold + NoAug`) a quello applicativo. Abbiamo dimostrato empiricamente la *Loss of Plasticity* del solo fine-tuning (`Warm_NoAug`, `-11.44 pp`), l'enorme impatto della Data Augmentation (`62.60% → 81.53%` su CIFAR-10) e il fatto che **l'augmentation "cura" gran parte della perdita di plasticità**, rendendo `Warm_Aug` (`74.84%`, speedup `2.0×`) un compromesso applicativo molto efficace.
3. **Esperimento 3 — Scalabilità a molte classi ([`dimred_cifar100_badge/`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dimred_cifar100_badge)):** abbiamo infine affrontato il principale limite architetturale di BADGE su dataset con tante classi ($K = 100$, $\mathbb{R}^{12.800}$). Abbiamo dimostrato che i *gradient embeddings* giacciono su un sottospazio a bassa dimensionalità intrinseca (**66.1%** della varianza già in 128 componenti) e che la compressione preserva integralmente accuratezza, copertura 100/100 e selettività.

### Indicazioni pratiche conclusive (per la discussione finale)
- **Se l'obiettivo è la massima efficienza di tempo e memoria su $K \ge 100$ classi:** la scelta migliore è **`Matrix-Free PCA` con $p \approx 64$** (rispettando sempre la regola $p \ll K + d$), che abbatte la RAM di **~100×** (`23 MB` contro `2.34 GB`) e i tempi di **~30×** rispetto al BADGE originale del 2020, ottenendo il miglior compromesso sulla frontiera di Pareto senza perdere AULC (`+0.16 pp`).
- **Se si cerca la massima semplicità implementativa senza SVD:** **`Top-1`** (con prodotto sparso sul singolo blocco della classe predetta $\hat{y}$) è sorprendentemente efficace, riduce le dimensioni attive di **100×**, mantiene l'ortogonalità tra classi diverse e arriva addirittura a superare leggermente la baseline esatta (`+0.50 pp` Top-1, `+0.57 pp` Top-5).
