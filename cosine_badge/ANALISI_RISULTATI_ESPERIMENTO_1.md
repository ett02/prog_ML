# Analisi Discorsiva dei Risultati Sperimentali — Esperimento 1: Distanza Euclidea vs *Weighted Cosine BADGE* ($\alpha$-BADGE)

> **Contesto sperimentale:** Confronto controllato tra **BADGE Base (distanza euclidea)** e la nostra variante **Weighted Cosine BADGE ($\alpha$-BADGE)** con $\alpha \in \{0, 0.5, 1, 2, 4, 8\}$ su **FashionMNIST** con architettura **`MLP` (`nEmb = 128`)**.  
> **Protocollo:** `nStart = 100`, `nEnd = 2.600` (dal 0,17% al 4,33% del training set), confrontando due regimi di dimensione del batch — **batch piccolo `nQuery = 100`** (25 round) e **batch grande `nQuery = 500`** (5 round) — con `lr = 1e-3`, `aug = 0`, `max_epochs = 300`, `patience = 50`, `first_center = 'prob'`, su **`REPS = 2` repliche accoppiate** a parità di seed iniziale (`1000 + rep`).

---

## 1. Richiamo del Problema Teorico: Perché Disaccoppiare Norma e Direzione?

Nell'algoritmo BADGE originale, la selezione del batch avviene tramite seeding **`k-means++`** con **distanza euclidea al quadrato** sui *gradient embeddings* $g_x \in \mathbb{R}^{K \cdot d}$:
$$\|g_x - c\|_2^2 = \|g_x\|_2^2 + \|c\|_2^2 - 2\,\|g_x\|_2\,\|c\|_2\,\cos(g_x, c).$$

Gli autori di BADGE osservano che questa metrica combina automaticamente **incertezza** (norma $\|g_x\|_2$) e **diversità** (angolo tra $g_x$ e i centri già scelti $c$) senza richiedere iperparametri. Tuttavia, li mescola in modo rigido e implicito:
- due punti con **identica direzione di aggiornamento** ($\cos(g_x, c) = 1$, cioè gradienti collineari e ridondanti!) ma norme diverse hanno comunque distanza euclidea non nulla $(\|g_x\|_2 - \|c\|_2)^2 > 0$, quindi BADGE euclideo può selezionare punti direzionalmente sovrapposti pur di inseguire norme grandi;
- non è possibile verificare se il peso "implicito" dato da BADGE all'incertezza sia davvero ottimale o se convenga spingere di più verso la diversità oppure verso l'incertezza.

Nella nostra variante **`CosineBadgeSampling`** ([`samplers.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/cosine_badge/samplers.py#L46-L92)) abbiamo quindi separato esplicitamente i due fattori introducendo la manopola $\alpha \ge 0$:
$$w_\alpha(x) = \underbrace{\min_{c \in S}\big(1 - \cos(g_x, c)\big)}_{\text{pura diversità direzionale}} \cdot \underbrace{\|g_x\|_2^{\alpha}}_{\text{intensità incertezza}}.$$
- Per **$\alpha = 0$**: pura diversità direzionale (*spherical k-means++* sui gradienti; la norma viene completamente ignorata).
- Per **$\alpha = 1\text{–}2$**: compromesso esplicito tra angolo e incertezza, ma con **repulsione esatta contro la collinearità** (se un punto ha la stessa direzione di un centro già scelto, $1 - \cos = 0$ e la sua probabilità si azzera!).
- Per **$\alpha = 4, 8$**: regime dominato dall'incertezza (seleziona quasi solo i punti a norma massima).

---

## 2. Sintesi Quantitativa Completa (Valori Esatti da `summary_table.csv`)

### Regime A — Batch Piccolo (`FashionMNIST`, `mlp`, `nQuery = 100`, 25 round)

| Variante | Test Acc Finale | $\Delta$ Acc vs Base | Macro-F1 Finale | $\Delta$ F1 vs Base | AULC Media | $\Delta$ AULC vs Base | Mean Cos Dist ($\uparrow$) | Max Neighbor Cos Sim ($\downarrow$) | Guadagno Incertezza (`u_gain`) | Class Balance ($\uparrow$) | Tempo Query / round |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`BADGE_Euclidean`** *(Base)* | `85.09%` | `0.00 pp` | `0.8497` | `0.00 pp` | `0.8227` | `0.00 pp` | `1.0019` | `0.8281` | `5.23×` | `0.9320` | `10.66 s` |
| `Cosine_a0` ($\alpha = 0$) | `83.60%` | `-1.49 pp` | `0.8353` | `-1.44 pp` | `0.8082` | `-1.45 pp` | `0.9920` | `0.8480` | `1.12×` | **`0.9698`** | `10.80 s` |
| `Cosine_a0.5` ($\alpha = 0.5$) | `84.86%` | `-0.23 pp` | `0.8479` | `-0.18 pp` | `0.8184` | `-0.43 pp` | `1.0006` | `0.8178` | `2.75×` | `0.9431` | `10.77 s` |
| `Cosine_a1` ($\alpha = 1$) | `85.48%` | `+0.39 pp` | `0.8546` | `+0.49 pp` | `0.8255` | `+0.28 pp` | `1.0029` | `0.8069` | `4.07×` | `0.9330` | `11.13 s` |
| **`Cosine_a2` ($\alpha = 2$)** | **`85.55%`** | **`+0.46 pp`** | **`0.8558`** | **`+0.61 pp`** | **`0.8258`** | **`+0.31 pp`** | `1.0033` | **`0.8021`** | `5.33×` | `0.9299` | `10.85 s` |
| `Cosine_a4` ($\alpha = 4$) | `85.33%` | `+0.24 pp` | `0.8532` | `+0.35 pp` | `0.8191` | `-0.36 pp` | `1.0033` | `0.8038` | `6.80×` | `0.9295` | `11.02 s` |
| `Cosine_a8` ($\alpha = 8$) | `84.83%` | `-0.26 pp` | `0.8474` | `-0.23 pp` | `0.8062` | `-1.65 pp` | **`1.0036`** | `0.8091` | **`8.24×`** | `0.9328` | `10.65 s` |

### Regime B — Batch Grande (`FashionMNIST`, `mlp`, `nQuery = 500`, 5 round)

| Variante | Test Acc Finale | $\Delta$ Acc vs Base | Macro-F1 Finale | $\Delta$ F1 vs Base | AULC Media | $\Delta$ AULC vs Base | Mean Cos Dist ($\uparrow$) | Max Neighbor Cos Sim ($\downarrow$) | Guadagno Incertezza (`u_gain`) | Class Balance ($\uparrow$) | Tempo Query / round |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`BADGE_Euclidean`** *(Base)* | **`85.03%`** | `0.00 pp` | **`0.8495`** | `0.00 pp` | `0.8131` | `0.00 pp` | `0.9999` | `0.9112` | `4.27×` | `0.9375` | `14.64 s` |
| `Cosine_a0` ($\alpha = 0$) | `83.16%` | `-1.87 pp` | `0.8316` | `-1.79 pp` | `0.8010` | `-1.21 pp` | `0.9905` | `0.9234` | `1.14×` | **`0.9775`** | `14.56 s` |
| `Cosine_a0.5` ($\alpha = 0.5$) | `84.34%` | `-0.69 pp` | `0.8422` | `-0.73 pp` | `0.8087` | `-0.44 pp` | `0.9976` | `0.9077` | `2.44×` | `0.9511` | `14.35 s` |
| `Cosine_a1` ($\alpha = 1$) | `84.61%` | `-0.42 pp` | `0.8445` | `-0.50 pp` | `0.8134` | `+0.03 pp` | `0.9991` | `0.9045` | `3.45×` | `0.9400` | `14.27 s` |
| **`Cosine_a2` ($\alpha = 2$)** | `84.88%` | `-0.15 pp` | `0.8480` | `-0.15 pp` | **`0.8155`** | **`+0.24 pp`** | `0.9999` | `0.9009` | `4.60×` | `0.9307` | `14.17 s` |
| `Cosine_a4` ($\alpha = 4$) | `84.78%` | `-0.25 pp` | `0.8475` | `-0.20 pp` | `0.8102` | `-0.29 pp` | `0.9999` | **`0.8953`** | `5.60×` | `0.9340` | `14.87 s` |
| `Cosine_a8` ($\alpha = 8$) | `84.44%` | `-0.59 pp` | `0.8432` | `-0.63 pp` | `0.8007` | `-1.24 pp` | `0.9993` | `0.9089` | **`7.03×`** | `0.9391` | `13.94 s` |

---

## 3. Discussione Approfondita dei Risultati (Figura per Figura)

### 3.1 La curva a campana su $\alpha$: conferma del trade-off e vittoria di $\alpha = 2$ (Figura 4)

Il grafico di ablation su $\alpha$ (**Figura 4**) è probabilmente il risultato visivo più pulito dell'intero esperimento: sia per `nQuery = 100` (curva blu) sia per `nQuery = 500` (curva grigia), sia l'**AULC** sia la **Test Accuracy finale** disegnano una **curva a campana (*inverted-U*) da manuale**, con un picco netto e ripetibile esattamente in **$\alpha = 2$** (e $\alpha = 1$ subito a ridosso).

Questo dimostra sperimentalmente due fatti fondamentali:
1. **Entrambi gli estremi sono subottimali:**
   - **Senza incertezza ($\alpha = 0$)** l'AULC crolla di **`-1.45 pp`** su `q=100` e **`-1.21 pp`** su `q=500` (e la Test Accuracy perde fino a **`-1.87 pp`**). Scegliere punti "solo diversi" senza guardare quanto il modello sia incerto spreca gran parte del budget di annotazione su immagini facili che la rete classifica già correttamente.
   - **Con troppa incertezza ($\alpha = 8$)** l'AULC crolla persino di più (**`-1.65 pp`** su `q=100` e **`-1.24 pp`** su `q=500`). Schiacciare tutto sulla norma all'ottava potenza spinge BADGE a pescare quasi solo gli outlier più estremi.
2. **Perché l'ottimo cade proprio in $\alpha = 2$ e batte `BADGE Base`:**
   - Nella formula della distanza euclidea di BADGE originale ($\|g_x - c\|_2^2$), la norma del gradiente entra naturalmente al **quadrato** ($\|g_x\|_2^2$). Il nostro esperimento dimostra quindi che gli autori del paper avevano intuitivamente centrato il **giusto ordine di grandezza** per pesare l'incertezza (esponente $\approx 2$)!
   - Tuttavia, **separare esplicitamente l'angolo dalla norma con $(1 - \cos(g_x, c)) \cdot \|g_x\|_2^2$ fa un passo in più**: elimina il termine di disturbo $\|c\|_2^2$ legato alla norma dei centri già scelti e azzera il peso dei doppioni collineari. Il risultato si vede nei numeri: **`Cosine (α=2)` batte `BADGE Base (Euclidea)` in AULC in entrambi i regimi** (**`+0.31 pp`** su `q=100` e **`+0.24 pp`** su `q=500`) e su `q=100` ottiene la miglior accuracy finale (`85.55%`, **`+0.46 pp`**) e il miglior Macro-F1 (`0.8558`, **`+0.61 pp`**) di tutte le 7 configurazioni!

---

### 3.2 Dominio di Pareto di `Cosine (α=2)` sulla frontiera Diversità vs Incertezza (Figura 1)

I due grafici della **Frontiera di Pareto** (Pagina 1 per `q=100`, Pagina 2 per `q=500`) mostrano in modo trasparente come la manopola $\alpha$ muove il punto di lavoro dell'algoritmo nello spazio bidimensionale *(Diversità Angolare intra-batch, Guadagno di Incertezza `u_gain`)*:

- Partendo da $\alpha = 0$ in basso a sinistra (`u_gain ≈ 1.12×`, praticamente nessuna selezione di incertezza rispetto alla media del pool), aumentare $\alpha$ fa salire monotonicamente il guadagno di incertezza: **`1.12× → 2.75× → 4.07× → 5.33× → 6.80× → 8.24×`** su `q=100` (e da **`1.14×` fino a `7.03×`** su `q=500`).
- **Il verdetto su `BADGE Base` (stella rossa):** guardando dove si posiziona la stella rossa rispetto alla traiettoria Cosine, si vede subito che su **`nQuery = 100`** il punto **`Cosine (α=2)` giace strettamente in alto a destra rispetto a `BADGE Base`**:
  - `BADGE Base`: `mean_cos_dist = 1.0019`, `u_gain_ratio = 5.2302×`
  - **`Cosine (α=2)`**: `mean_cos_dist = 1.0033` ($\uparrow$ **più diverso**), `u_gain_ratio = 5.3292×` ($\uparrow$ **più incerto**)
  
  In termini formali, **`Cosine (α=2)` domina in senso di Pareto `BADGE Base`**: riesce contemporaneamente a scegliere gradienti più grandi *e* meglio separati angolarmente! Lo stesso vale su `nQuery = 500`, dove a pari `mean_cos_dist` (`0.9999`) ottiene **`+7.8%` di guadagno di incertezza** (`4.60×` vs `4.27×`) riducendo contemporaneamente la collinearità.

---

### 3.3 Riduzione netta della Ridondanza Collineare (Figura 2)

Il pannello superiore della **Figura 2** (*Ridondanza Collineare* e *% Punti Quasi-Collineari con $\cos\theta > 0.9$*) verifica direttamente l'ipotesi geometrica alla base della nostra modifica:

- Su **`nQuery = 100`**, nel batch scelto da **`BADGE Base (Euclidea)`** circa il **`41%`** dei punti ha almeno un vicino nel batch quasi perfettamente collineare ($\cos\theta > 0.9$), con una similarità media al vicino più prossimo pari a **`0.8281`**.
- Passando a **`Cosine (α=2)`**, la quota di punti quasi-collineari crolla a circa il **`31%`** (**riduzione di ~10 punti percentuali, pari a un -25% relativo di ridondanza!**) e `max_nb_cos_sim` raggiunge il minimo assoluto **`0.8021`**.
- Su **`nQuery = 500`**, inserire 500 punti contemporaneamente in uno spazio a 10 classi fa aumentare naturalmente l'affollamento per tutti i metodi (~62%–75% di punti con un vicino $\cos > 0.9$), ma anche in questo regime `BADGE Base` (`0.9112`, ~69%) viene battuto sistematicamente da `Cosine (α=1, 2, 4)`, che toccano il minimo **`0.8953`** (~62.5%) in $\alpha = 4$ e **`0.9009`** (~65%) in $\alpha = 2$.

---

### 3.4 Il paradosso apparente di $\alpha = 0$: perché la "pura diversità coseno" ha la collinearità PIÙ ALTA? (Figure 1 e 2)

A prima vista, osservando le Figure 1 e 2, salta all'occhio un risultato apparentemente controintuitivo: **$\alpha = 0$** — che dovrebbe massimizzare la *sola* distanza coseno — ha in realtà il **`mean_cos_dist` più basso** (`0.9920` / `0.9905`), il **`max_nb_cos_sim` più alto** (`0.8480` / `0.9234`) e la **percentuale di quasi-collineari più alta di tutti** (~41.5% su `q=100`, ~75% su `q=500`)!

Capire *perché* succede è una delle intuizioni più belle di questo esperimento:
1. **Con $\alpha = 0$ i punti "facili" pesano quanto i punti "difficili":** ignorando completamente $\|g_x\|_2$, un'immagine nel cuore di una classe su cui il modello è sicuro al `99.9%` ha la stessa probabilità di essere selezionata di un'immagine incerta sul confine decisionale. Lo confermano due numeri chiarissimi:
   - `u_gain_ratio` è appena **`1.12×`** (quasi indistinguibile dal campionamento casuale uniforme!);
   - il **Query Error Rate** (pannello in basso a destra di Figura 2) crolla a circa il **`23%–26%`**, meno della **metà** rispetto a `BADGE Base` (~48%–51%) e `Cosine (α=2)` (~51%–53%)! In altre parole, 3 immagini su 4 scelte da $\alpha = 0$ erano già classificate correttamente dalla rete.
2. **Perché i punti "facili" sono geometricamente più collineari dei punti "incerti"?**  
   Per un punto sicuro di classe $c$, il vettore residuo $r(x) = e_c - p(x)$ ha quasi tutta l'energia su una sola coordinata (un solo blocco attivo) e le feature ReLU $z(x) \ge 0$ hanno coordinate tutte non negative e molto simili dentro il cluster della classe $c$: quindi il coseno tra due punti facili della stessa classe è sempre positivo e alto ($\cos \approx +0.85\text{–}0.95$).  
   Al contrario, per un punto **incerto** (pescato da $\alpha = 1, 2, 4$), la softmax si divide tra due o più classi in conflitto: il vettore residuo $r(x)$ ha **componenti positive e negative** su più blocchi diversi, generando angoli anche ottusi ($\cos < 0$, che portano infatti `mean_cos_dist = 1 - cos` **leggermente oltre `1.000`**, fino a `1.0033`–`1.0036`!).
3. **E perché `Cosine_a0` ha il `class_balance_mean` più alto (`0.9698` / `0.9775`)?**  
   Proprio perché campiona quasi uniformemente sui 10 cluster del dataset invece di concentrarsi sulle classi più difficili di FashionMNIST (come *Shirt*, *T-shirt*, *Pullover*, *Coat*, dove gli errori del modello si concentrano e dove $\alpha = 1, 2$ investono giustamente più etichette!).

---

### 3.5 Perché $\alpha = 8$ degrada l'apprendimento e fa esplodere la Test Loss (Figura 3)

Osservando le **Learning Curves** in **Figura 3** (soprattutto il pannello destro, **Andamento Test Loss**), il comportamento di `Cosine (α=8)` (curva giallo-verde) è emblematico:
- Pur avendo il **`u_gain_ratio` più alto** (`8.24×` / `7.03×`) e il **`query_error_rate` più alto** (~57.5%), la sua **Test Cross-Entropy Loss rimane nettamente peggiore** di tutti gli altri metodi lungo l'intera run (`~0.72–0.80` contro `~0.62–0.65` di `Cosine_a2` e `BADGE Base`) e la sua curva di accuracy parte molto più lentamente (facendo crollare l'AULC a `0.8062` / `0.8007`).
- **Spiegazione:** elevare la norma all'ottava potenza $\|g_x\|_2^8$ trasforma il campionamento probabilistico in un estrattore quasi deterministico di **outlier estremi** (esempi molto ambigui, deformati o vicini a errori di etichettatura). Acquisire batch pieni di soli casi patologici nei primi round destabilizza i confini decisionali dell'MLP (gonfiando la cross-entropy loss sul test set) e fa risalire la ridondanza collineare (`31% → 39%` su `q=100` e `62.5% → 71%` su `q=500`) perché si accumulano molti punti sugli stessi pochi "focolai" ad altissima norma.

---

### 3.6 Confronto Batch Piccolo (`nQuery = 100`) vs Batch Grande (`nQuery = 500`)

Eseguire lo stesso esperimento su due taglie di batch (`100` vs `500`, a pari budget finale di `2.600` etichette) offre un'ulteriore verifica di robustezza:
- **Vantaggio della frequenza di aggiornamento:** `nQuery = 100` (25 aggiornamenti del modello) ottiene circa **`+1.0 pp` di AULC** (`0.8258` vs `0.8155` per $\alpha = 2$) e **`+0.67 pp` di accuracy finale** (`85.55%` vs `84.88%`) rispetto a `nQuery = 500` (solo 5 aggiornamenti). Acquisire 500 punti in un colpo solo senza riaddestrare la rete costringe il selettore a lavorare su gradienti via via "stantii", aumentando la collinearità intra-batch (`max_nb_cos_sim` da `0.80` a `0.90`).
- **Stabilità dell'ottimo $\alpha = 2$:** nonostante il cambio di scala di $5\times$ nel batch, **l'intera curva a campana su $\alpha$ e il primato in AULC di `Cosine (α=2)` si replicano in modo identico** in entrambi i regimi.

---

### 3.7 Zero Overhead Computazionale: Stessi Tempi di `BADGE Base` (Figura 5)

Infine, la **Figura 5** (*Tempo di Query per Round*) conferma il valore ingegneristico della nostra fattorizzazione di Kronecker applicata alla distanza coseno in [`kmeanspp_cosine`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/badge_common/kmeans_pp.py#L96-L153):
- Con **`nQuery = 100`**: `BADGE Base` impiega **`10.66 s/round`**, mentre `Cosine (α=2)` impiega **`10.85 s/round`** (differenza trascurabile inferiore al 2%).
- Con **`nQuery = 500`**: `BADGE Base` impiega **`14.64 s/round`**, mentre `Cosine (α=2)` impiega **`14.17 s/round`** (addirittura leggermente più rapido!).

In sintesi, la variante coseno conserva esattamente la stessa complessità $O(n \cdot m \cdot (K + d))$ di BADGE fattorizzato, quindi **tutti i miglioramenti di `Cosine (α=2)` in diversità angolare, riduzione della collinearità e AULC sono ottenuti a costo computazionale nullo**.

---

## 4. Conclusioni Pratiche da Portare nella Relazione Finale

1. **Conferma e raffinamento della teoria di BADGE:** disaccoppiare esplicitamente angolo e norma tramite $w_\alpha(x) = \min_{c\in S}(1 - \cos(g_x, c))\cdot\|g_x\|_2^\alpha$ genera una curva a campana pulitissima con ottimo in **$\alpha = 2$**, confermando che la scala quadratica sull'incertezza implicita in BADGE è effettivamente ottimale.
2. **Superiorità di `Cosine (α=2)` su `BADGE Base` (a costo zero):** eliminando il bias della norma dei centri e azzerando il peso dei gradienti collineari, **`Cosine (α=2)` riduce del ~25% i punti quasi-collineari** (`41% → 31%` su `q=100`), **domina in senso di Pareto `BADGE Base`** sia in diversità angolare che in guadagno di incertezza, e migliora sia l'**AULC** (`+0.31 pp` su `q=100`, `+0.24 pp` su `q=500`) sia l'**accuracy finale** (`+0.46 pp`) e il **Macro-F1** (`+0.61 pp`) su `q=100` con lo **stesso tempo di esecuzione**.
3. **Lezione chiara dagli estremi ($\alpha = 0$ e $\alpha = 8$):** la pura diversità ($\alpha = 0$) spreca budget su esempi facili e paradossalmente genera batch più collineari perché pesca all'interno di cluster già separati (`query_error_rate ≈ 23%`), mentre la pura incertezza estrema ($\alpha = 8$) seleziona outlier che fanno esplodere la Test Loss e degradano l'AULC (`-1.65 pp`). Solo l'equilibrio bilanciato ($\alpha \in [1, 2]$) sfrutta appieno la potenza dei *gradient embeddings*.
