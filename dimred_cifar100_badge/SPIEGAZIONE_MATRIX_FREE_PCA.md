# Guida Dettagliata alla *Matrix-Free Randomized PCA* sui *Gradient Embeddings* di BADGE

Questo documento spiega in modo approfondito, intuitivo e matematicamente rigoroso come funziona la funzione [`_matrix_free_randomized_pca`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dimred_cifar100_badge/dimred_samplers.py#L31-L119) implementata in [`dimred_samplers.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dimred_cifar100_badge/dimred_samplers.py), capace di ridurre i gradienti di CIFAR-100 da **`12.800` a `64` dimensioni in ~0,5 secondi su GPU**, senza **mai** costruire in memoria la matrice densa $48.000 \times 12.800$ da 2,34 GB.

---

## 1. Richiamo: Cos'è la PCA via SVD e Perché quella Classica Esplode su CIFAR-100

Data una matrice di dati $G \in \mathbb{R}^{m \times D}$ ($m$ campioni, $D$ dimensioni), calcolare la **PCA** (*Principal Component Analysis*) per ridurre i dati da $D$ a $p \ll D$ dimensioni significa eseguire tre operazioni:
1. **Centrare i dati** sottraendo la media $\mu \in \mathbb{R}^{D}$ di tutte le righe: $\tilde{G} = G - \mathbf{1}\mu^T$.
2. **Calcolare la SVD** (*Singular Value Decomposition*) della matrice centrata:
   $$\tilde{G} = U\,\Sigma\,V^T$$
   dove le colonne di $V \in \mathbb{R}^{D \times r}$ sono le **direzioni principali** (autovettori della matrice di covarianza), $\Sigma = \text{diag}(\sigma_1, \sigma_2, \dots)$ contiene i **valori singolari** (tali che $\sigma_j^2$ è la varianza catturata dalla $j$-esima componente), e $U \in \mathbb{R}^{m \times r}$ contiene le direzioni normalizzate nello spazio dei campioni.
3. **Proiettare sulle prime $p$ componenti principali**:
   $$\Phi_{\text{centrata}} = \tilde{G}\,V_p = U_p\,\Sigma_p \in \mathbb{R}^{m \times p}.$$

### Approfondimento: cosa sono le "direzioni normalizzate" in $U$ e come si ottengono?
Per fissare bene l'intuizione, conviene distinguere gli spazi in cui vivono $V$ e $U$:
- **$V \in \mathbb{R}^{D \times r}$** vive nello **spazio delle feature** ($\mathbb{R}^{12.800}$): ogni colonna $v_j$ è un asse principale di lunghezza unitaria ($\|v_j\|_2 = 1$).
- **$U \in \mathbb{R}^{m \times r}$** vive nello **spazio dei campioni** ($\mathbb{R}^{48.000}$): ogni colonna $u_j$ contiene **un numero per ciascuna delle $48.000$ immagini**.

Quando proiettiamo tutti i campioni sul $j$-esimo asse principale $v_j$, otteniamo il vettore delle loro **coordinate PCA** lungo quell'asse: $\phi_j = \tilde{G}\,v_j \in \mathbb{R}^{m}$, la cui lunghezza euclidea è proprio il valore singolare $\sigma_j = \|\phi_j\|_2$. La $j$-esima colonna di $U$ è semplicemente **quel vettore di coordinate diviso per la sua norma**:
$$u_j = \frac{\phi_j}{\|\phi_j\|_2} = \frac{\tilde{G}\,v_j}{\sigma_j} \qquad \Longrightarrow \qquad \|u_j\|_2 = 1 \quad \text{e} \quad u_j \perp u_k \;\; (j \neq k).$$
In parole semplici, $u_j$ cattura il **profilo relativo** dei campioni lungo l'asse $j$ (quali immagini stanno "a destra", "al centro" o "a sinistra"), spogliato della scala reale perché normalizzato a norma `1`; moltiplicandolo poi per $\sigma_j$ ($\phi_j = \sigma_j\,u_j$) si ripristina la scala reale ottenendo le vere coordinate PCA.

**Come si ottengono in pratica?**
- **Nella SVD classica:** le colonne di $U$ sono gli autovettori ortonormali della matrice di Gram $\tilde{G}\tilde{G}^T \in \mathbb{R}^{m \times m}$ (oppure si ricavano come $u_j = \frac{1}{\sigma_j}\tilde{G}v_j$ dopo aver trovato $v_j$). Su CIFAR-100 però $\tilde{G}\tilde{G}^T$ sarebbe $48.000 \times 48.000$ (~9 GB!), quindi impraticabile.
- **Nel nostro approccio Matrix-Free (Step 2–5 sotto):** calcoliamo prima la base ortonormale $Q \in \mathbb{R}^{48.000 \times 84}$ via QR di $Y = \tilde{G}\Omega$, poi facciamo la SVD della matrice minuscola $B = Q^T\tilde{G} \in \mathbb{R}^{84 \times 12.800}$ ricavando $\tilde{U} \in \mathbb{R}^{84 \times 84}$, e infine ricostruiamo le vere colonne normalizzate di $U$ semplicemente con il prodotto:
  $$U_p = Q\,\tilde{U}_p \in \mathbb{R}^{48.000 \times 64}$$
  (automaticamente ortonormali perché sia $Q$ che $\tilde{U}_p$ lo sono), moltiplicato infine per $S_p$ in `Phi_centered = (Q @ U_p) * S_p.unsqueeze(0)`.

### Perché non possiamo fare la PCA classica su BADGE + CIFAR-100?
Nel nostro caso, per CIFAR-100 con ResNet-18 CIFAR-slim:
- $m = 48.000$ immagini non etichettate (al Round 1);
- $K = 100$ classi e $d = 128$ (dimensione del penultimo layer);
- $D = K \cdot d = \mathbf{12.800}$ dimensioni per ciascun *gradient embedding*.

Una PCA standard (es. `sklearn.decomposition.PCA` o `torch.linalg.svd(G)`) richiederebbe:
- **Memoria proibitiva:** già solo allocare $G \in \mathbb{R}^{48.000 \times 12.800}$ occupa **$48.000 \times 12.800 \times 4\text{ byte} \approx 2,34\text{ GB}$** in `float32` (**4,68 GB** in `float64`), e la SVD esatta necessita di più copie interne in memoria; su dataset come ImageNet ($K=1.000, d=512$) si supererebbero i **200 GB** (crash immediato).
- **Costo computazionale enorme:** una SVD esatta di una matrice $m \times D$ costa $O(m \cdot D^2)$ — con $D = 12.800$, si parla di **migliaia di miliardi di operazioni** a ogni singolo round!

---

## 2. La Chiave #1: Sfruttare la Struttura Fattorizzata (Kronecker) di $G$

La nostra fortuna è che $G$ **non è una matrice generica priva di struttura**: ogni sua riga $i$-esima è il **prodotto esterno** (o prodotto di Kronecker) tra due vettori piccoli:
- il vettore dei residui di probabilità $P_i \in \mathbb{R}^{K}$ (`100` numeri);
- l'embedding del penultimo layer $Z_i \in \mathbb{R}^{d}$ (`128` numeri).

In termini di coordinate, l'elemento della riga $i$ corrispondente alla coppia `(classe k, feature j)` è semplicemente il prodotto scalare di due numeri:
$$G_{i,\,(k, j)} = P_{i, k} \cdot Z_{i, j}.$$

### Mini-esempio numerico ($m = 2$ immagini, $K = 2$ classi, $d = 2$ feature $\Rightarrow D = 4$)
Supponiamo che per la prima immagine abbiamo $P_1 = [0.6,\; -0.4]$ e $Z_1 = [2,\; 3]$. La sua riga virtuale in $G$ (lunga $2 \times 2 = 4$) è:
$$G_1 = [\;\underbrace{0.6 \cdot 2,\; 0.6 \cdot 3}_{\text{blocco classe 0}},\; \underbrace{-0.4 \cdot 2,\; -0.4 \cdot 3}_{\text{blocco classe 1}}\;] = [1.2,\; 1.8,\; -0.8,\; -1.2].$$

In memoria, però, **non scriviamo mai $G$**: conserviamo solo le due matrici piccole:
- $P \in \mathbb{R}^{48.000 \times 100}$ (`~19 MB` in `float32`)
- $Z \in \mathbb{R}^{48.000 \times 128}$ (`~24 MB` in `float32`)

Totale: **appena ~43 MB in VRAM** invece di 2.344 MB! Si dice che $G$ è rappresentata in forma **matrix-free** (implicita): non esiste come array in memoria, ma sappiamo calcolare in modo esatto il risultato della sua moltiplicazione per un qualsiasi vettore o matrice.

---

## 3. La Chiave #2: Intuizione della *Randomized SVD* (Halko–Martinsson–Tropp, 2011)

Se $G$ non esiste in memoria, come facciamo a trovarne la SVD? Qui entra in gioco la **Randomized SVD**, uno degli algoritmi più potenti dell'algebra lineare numerica moderna.

### L'idea intuitiva ("sondare lo spazio con ombre casuali")
Immagina una nuvola di `48.000` punti immersa in `12.800` dimensioni, ma che in realtà giace quasi tutta vicino a un sottospazio di poche decine di dimensioni (come abbiamo poi dimostrato sperimentalmente con il gomito della Figura 3!).
Se moltiplichi $\tilde{G}$ a destra per un singolo vettore casuale gaussiano $\omega \in \mathbb{R}^{12.800}$, il vettore risultante $y = \tilde{G}\omega \in \mathbb{R}^{48.000}$ sarà una combinazione lineare casuale delle colonne di $\tilde{G}$ — e quindi punterà **automaticamente lungo le direzioni in cui $\tilde{G}$ ha varianza maggiore** (perché le direzioni con valori singolari grandi $\sigma_1, \sigma_2, \dots$ "amplificano" il vettore casuale molto più delle direzioni di rumore!).

Se ripetiamo questo sondaggio con $r = p + 20$ vettori casuali affiancati in una matrice $\Omega \in \mathbb{R}^{12.800 \times r}$ (dove `+20` è il parametro `oversampling` che garantisce con altissima probabilità di non "mancare" nessuna delle prime $p$ direzioni):
1. Otteniamo una matrice "sottile" $Y = \tilde{G}\Omega \in \mathbb{R}^{48.000 \times r}$ le cui $r$ colonne generano già quasi tutto lo spazio utile delle colonne di $\tilde{G}$.
2. Ortonormalizziamo le colonne di $Y$ con la **fattorizzazione QR** ottenendo $Q \in \mathbb{R}^{48.000 \times r}$ (tale che $Q^T Q = I_r$). Ora abbiamo $\tilde{G} \approx Q Q^T \tilde{G}$.
3. Definiamo la matrice **piccola** $B = Q^T \tilde{G} \in \mathbb{R}^{r \times 12.800}$ (`84 × 12.800`, appena **4 MB**!).
4. Calcoliamo la **SVD esatta sulla sola $B$**: $B = \tilde{U}\,\Sigma\,V^T$.
5. Poiché $\tilde{G} \approx Q B = (Q \tilde{U})\,\Sigma\,V^T$ e $Q$ ha colonne ortonormali, **$(Q\tilde{U})$, $\Sigma$ e $V^T$ sono già la SVD approssimata di $\tilde{G}$**!

### A cosa serve la *Power Iteration* (`n_power_iter = 1`)?
Se lo spettro dei valori singolari di $\tilde{G}$ decade lentamente (come succede nei dati reali di reti neurali), un solo passaggio $Y = \tilde{G}\Omega$ risente ancora un po' della coda dei valori singolari piccoli $\sigma_{p+1}, \dots, \sigma_D$.
Moltiplicando invece per $(\tilde{G}\tilde{G}^T)^q \tilde{G} \Omega$ (che equivale a ripetere $q$ volte: moltiplico a destra per $B^T$, faccio QR, ricalcolo $B = Q^T \tilde{G}$), ogni valore singolare viene elevato alla potenza $2q + 1$:
- con $q = 1$ (`n_power_iter = 1`), i pesi diventano **$\sigma_i^3$**!
- Se un autovalore di segnale è $3\times$ più grande di uno di rumore ($\sigma_1 / \sigma_{\text{noise}} = 3$), dopo 1 sola *power iteration* il rapporto diventa $3^3 = \mathbf{27\times}$! Il rumore viene schiacciato e la precisione della PCA diventa praticamente indistinguibile da quella esatta.

**Punto fondamentale:** tutto questo algoritmo **non legge mai gli elementi di $\tilde{G}$ uno per uno** — gli servono **solo due "scatole nere"**:
- **`_right_mul_centered(Omega)`**: calcola $\tilde{G}\,\Omega$;
- **`_left_mul_centered(Q)`**: calcola $Q^T\,\tilde{G}$.

---

## 4. Diagramma del Flusso Tensoriale (con Dimensioni Reali per `p = 64`)

```mermaid
flowchart TD
    IN["Input su GPU (float32, ~43 MB totali)\nP: (48000, 100)  |  Z: (48000, 128)"]
    S1["Step 1: Media & Varianza Esatte\nmu = (P^T @ Z) / m  ->  (100, 128) [50 KB]\ntotal_var = sum(||P_i||^2 ||Z_i||^2) - m||mu||^2"]
    S2["Step 2: Range Finder (mini-batch b=512)\nOmega ~ N(0,1): (100, 128, 84) [4.3 MB]\nY = (G - 1*mu^T) @ Omega  ->  (48000, 84) [16 MB]\nQ, _ = qr(Y)  ->  Q: (48000, 84) [16 MB]"]
    S3["Step 3: Compressione B + 1 Power Iteration\nB = Q^T @ (G - 1*mu^T)  ->  (84, 100, 128) [4.3 MB]\n(ripete Step 2-3 con B al posto di Omega)"]
    S4["Step 4: SVD Esatta su B Piccola\nB_flat: (84, 12800)\nU_tilde (84, 84), S (84,), Vh (84, 12800)\nspectrum_evr = S^2 / total_var"]
    S5["Step 5: Proiezione Finale + Ripristino Media\nPhi_centered = (Q @ U_p) * S_p  ->  (48000, 64)\nmu_proj = mu_flat @ Vh_p^T  ->  (1, 64)\nPhi_proj = Phi_centered + mu_proj  ->  (48000, 64) [23 MB float64]"]

    IN --> S1 --> S2 --> S3 --> S4 --> S5
```

---

## 5. Analisi Passo-Passo del Codice Riga per Riga

Vediamo esattamente come ogni formula si traduce in PyTorch dentro [`dimred_samplers.py`](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dimred_cifar100_badge/dimred_samplers.py#L31-L119).

### Step 1 — Media esatta $\mu$ e varianza totale esatta ([righe 48–58](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dimred_cifar100_badge/dimred_samplers.py#L48-L58))
```python
P_t = torch.as_tensor(res_probs_np, dtype=torch.float32, device=device)  # (m, K)
Z_t = torch.as_tensor(embs_np, dtype=torch.float32, device=device)       # (m, d)

# Media esatta mu = (1/m) sum_i p_i z_i^T in R^{K x d}
mu = (P_t.T @ Z_t) / float(m)

# Varianza totale esatta ||G - 1 mu^T||_F^2 = sum_i ||p_i||^2 ||z_i||^2 - m ||mu||_F^2
total_sq_norm = float(torch.sum(torch.sum(P_t ** 2, dim=1) * torch.sum(Z_t ** 2, dim=1)).item())
mean_sq_norm = float(m * torch.sum(mu ** 2).item())
total_var = max(total_sq_norm - mean_sq_norm, 1e-12)
```
- **Perché `P_t.T @ Z_t` è esattamente la media di $G$?**  
  L'elemento $(k, j)$ del prodotto matriciale $P^T Z$ è per definizione $\sum_{i=1}^m P_{i,k}\, Z_{i,j} = \sum_{i=1}^m G_{i,(k,j)}$. Dividendo per $m$, otteniamo la matrice $\mu \in \mathbb{R}^{K \times d}$ (appena `100 × 128` = 50 KB!) contenente la media esatta di tutte le `12.800` coordinate.
- **Perché `total_sq_norm - mean_sq_norm` è esattamente la varianza totale?**  
  È l'identità classica $\sum_i \|g_i - \mu\|_2^2 = \sum_i \|g_i\|_2^2 - m\|\mu\|_2^2$, combinata con il fatto che $\|g_i\|_2^2 = \|P_i \otimes Z_i\|_2^2 = \|P_i\|_2^2 \cdot \|Z_i\|_2^2$. Così conosciamo **esattamente** il denominatore della varianza spiegata (usato in Figura 3) senza mai aver costruito $G$!

---

### Step 2 — Moltiplicazione a destra *Matrix-Free*: `_right_mul_centered(Omega)` ([righe 60–73](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dimred_cifar100_badge/dimred_samplers.py#L60-L73))
Vogliamo calcolare $Y = (G - \mathbf{1}\mu^T)\Omega \in \mathbb{R}^{m \times r}$, dove $\Omega$ ha shape `(K, d, r)` (cioè `100 × 128 × 84`).
Per ciascuna immagine $i$ e ciascuna colonna $s \in \{1, \dots, r\}$, l'elemento $Y_{i, s}$ vale:
$$Y_{i, s} = \sum_{k=1}^{K} \sum_{j=1}^{d} \big(P_{i, k}\, Z_{i, j} - \mu_{k, j}\big)\,\Omega_{k, j, s} = \underbrace{\sum_{j=1}^{d} Z_{i, j} \left(\sum_{k=1}^{K} P_{i, k}\,\Omega_{k, j, s}\right)}_{\text{termine }(G\Omega)_{i,s}} - \underbrace{\sum_{k=1}^{K}\sum_{j=1}^{d} \mu_{k, j}\,\Omega_{k, j, s}}_{\text{costante } \mu_{\text{shift}}[s]}.$$

Guarda come quella doppia sommatoria si traduce in **4 righe di PyTorch ultra-veloci su GPU**, processando solo `batch_size = 512` immagini alla volta:
```python
Omega_flat = Omega_kdr.reshape(k_cls, d_emb * r_cur)     # (100, 128*84)
mu_shift = torch.einsum('kd,kdr->r', mu, Omega_kdr)      # (84,) calcolato una sola volta!
Y_out = torch.empty((m, r_cur), dtype=torch.float32, device=device)
for s in range(0, m, batch_size):
    e = min(s + batch_size, m)
    Pb = P_t[s:e]                                        # (512, 100)
    Zb = Z_t[s:e]                                        # (512, 128)
    T = (Pb @ Omega_flat).view(e - s, d_emb, r_cur)      # (512, 128, 84) -> somma su k!
    Y_out[s:e] = torch.einsum('bd,bdr->br', Zb, T) - mu_shift  # (512, 84) -> somma su d!
```
**Perché è così geniale?**
- Moltiplicare prima su $k$ (`Pb @ Omega_flat`) produce un tensore temporaneo `T` di dimensioni `512 × 128 × 84` (~21 MB in VRAM, subito riciclato al batch successivo!).
- Poi `torch.einsum('bd,bdr->br', Zb, T)` moltiplica elemento per elemento lungo `d = 128` e somma, producendo direttamente le `84` coordinate del batch!
- Non si è mai formato neppure per un microsecondo il tensore `512 × 100 × 128` (`G` del mini-batch)!

---

### Step 3 — Moltiplicazione a sinistra *Matrix-Free*: `_left_mul_centered(Q)` ([righe 75–89](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dimred_cifar100_badge/dimred_samplers.py#L75-L89))
Dopo aver ortonormalizzato $Y$ tramite `Q, _ = torch.linalg.qr(Y, mode='reduced')` ottenendo $Q \in \mathbb{R}^{m \times r}$ (`48.000 × 84`), vogliamo calcolare:
$$B = Q^T (G - \mathbf{1}\mu^T) \in \mathbb{R}^{r \times K \times d}.$$
Scrivendo l'elemento $(s, k, j)$ esplicitamente:
$$B_{s, k, j} = \sum_{i=1}^{m} Q_{i, s}\,\big(P_{i, k}\, Z_{i, j} - \mu_{k, j}\big) = \sum_{i=1}^{m} \big(Q_{i, s}\, P_{i, k}\big)\, Z_{i, j} \;-\; \left(\sum_{i=1}^{m} Q_{i, s}\right) \mu_{k, j}.$$

Anche questo si esegue a mini-batch da `512` su GPU in 4 righe:
```python
B_out = torch.zeros((r_cur, k_cls, d_emb), dtype=torch.float32, device=device)
q_sum = torch.sum(Q_mr, dim=0)                           # (84,) = sum_i Q_{i,s}
for s in range(0, m, batch_size):
    e = min(s + batch_size, m)
    Qb, Pb, Zb = Q_mr[s:e], P_t[s:e], Z_t[s:e]           # (512,84), (512,100), (512,128)
    QP = (Qb.unsqueeze(2) * Pb.unsqueeze(1)).reshape(e - s, r_cur * k_cls)  # (512, 8400)
    B_out += (QP.T @ Zb).view(r_cur, k_cls, d_emb)       # (8400, 512) @ (512, 128) -> (84, 100, 128)
B_out -= q_sum[:, None, None] * mu.unsqueeze(0)          # sottrae il termine della media
```
- `QP` combina `Qb` e `Pb` in `(512, 8400)` (~17 MB temporanei), e un singolo GEMM su GPU (`QP.T @ Zb`) accumula il contributo di tutte le `512` immagini dentro `B_out` (`84 × 100 × 128`, soli **4,3 MB**).
- Subito dopo, la **power iteration** ([righe 97–100](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dimred_cifar100_badge/dimred_samplers.py#L97-L100)) non fa altro che ri-passare `B.permute(1, 2, 0)` (cioè $B^T$ di shape `(100, 128, 84)`) dentro `_right_mul_centered`, rifare `qr(Y)`, e ricalcolare `B = _left_mul_centered(Q)`.

---

### Step 4 — SVD esatta sulla matrice minuscola $B$ ([righe 103–104](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dimred_cifar100_badge/dimred_samplers.py#L103-L104))
```python
B_flat = B.reshape(r, full_dim)                          # (84, 12800)
U_tilde, S, Vh = torch.linalg.svd(B_flat, full_matrices=False)
```
- `B_flat` ha solo **`84` righe** (non `48.000`!): la sua SVD su una Tesla T4 dura una manciata di millisecondi.
- **Perché i valori singolari `S` e i vettori destri `Vh` di $B$ sono validi per $\tilde{G}$?**  
  Perché $\tilde{G} \approx Q B = Q (\tilde{U}\,\text{diag}(S)\,V^T) = (Q\tilde{U})\,\text{diag}(S)\,V^T$. Essendo sia $Q$ che $\tilde{U}$ ortonormali ($Q^T Q = I$ e $\tilde{U}^T \tilde{U} = I$), anche il loro prodotto $U = Q\tilde{U}$ ha colonne perfettamente ortonormali: questa è quindi a tutti gli effetti una SVD valida!

---

### Step 5 — Coordinate finali $\Phi$, ripristino della media e spettro ([righe 108–117](file:///home/ettore/Documenti/appunti_uni_secondo_anno/machine_L/repo_prog_ml/badge/dimred_cifar100_badge/dimred_samplers.py#L108-L117))
```python
U_p = U_tilde[:, :p]                                     # (84, 64)
S_p = S[:p]                                              # (64,)
Vh_p = Vh[:p, :]                                         # (64, 12800)
Phi_centered = (Q @ U_p) * S_p.unsqueeze(0)              # (48000, 64)
mu_proj = mu.reshape(1, full_dim) @ Vh_p.T               # (1, 64)
Phi_proj = (Phi_centered + mu_proj).cpu().numpy().astype(np.float64)

s_sq = (S.cpu().numpy().astype(np.float64)) ** 2
spectrum_evr = s_sq / total_var
evr_cum = float(np.clip(np.sum(spectrum_evr[:p]), 0.0, 1.0))
```

Ci sono **due dettagli molto eleganti** in queste ultime righe:
1. **Zero ri-proiezioni costose:** per ottenere $\Phi_{\text{centrata}} = \tilde{G} V_p$, non abbiamo bisogno di fare un altro giro su $\tilde{G}$! Sfruttiamo direttamente il fatto che $\tilde{G} V_p \approx (Q \tilde{U} \Sigma V^T) V_p = (Q \tilde{U}_p)\,\Sigma_p$, che è una moltiplicazione istantanea `(48000 × 84) @ (84 × 64)`!
2. **Perché ri-sommiamo `mu_proj = mu @ Vh_p.T`?**  
   - Aggiungere lo stesso vettore costante `mu_proj` a tutti i `48.000` punti **non cambia minimamente le distanze euclidee tra nessuna coppia di punti** ($\|(\phi_i + \mu_p) - (\phi_j + \mu_p)\|_2 = \|\phi_i - \phi_j\|_2$).
   - Però **ripristina la distanza dall'origine**! Infatti, il passo 0 di `k-means++` in BADGE sceglie come primo centro il punto con norma massima $\|g_x\|_2 = \|g_x - 0\|_2$ (il punto più incerto del pool). Se lasciassimo i dati centrati nell'origine, un punto con gradiente nullo (modello sicurissimo!) sembrerebbe "lontano dalla media" e rischierebbe di essere scelto come primo centro; ri-sommando `mu_proj`, la proiezione è la vera proiezione ortogonale $G V_p^T$ e il punto a norma massima resta un punto genuinamente incerto!

---

## 6. Confronto Memoria e Complessità: PCA Classica vs Matrix-Free Randomized PCA

Per CIFAR-100 ($m = 48.000$, $K = 100$, $d = 128$, $D = 12.800$, $p = 64$, $r = 84$, `batch_size = 512`):

| Aspetto | PCA Standard (`svd(G)`) | Nostra *Matrix-Free Randomized PCA* | Risparmio |
|---|---|---|---|
| **Matrice $G$ in memoria** | `2.344 MB` (`float32`) / `4.688 MB` (`float64`) | **`0 MB`** (mai allocata!) | **$\infty$** |
| **Picco VRAM/RAM durante il calcolo** | `> 5–7 GB` (spesso OOM su GPU/CPU) | **`~90 MB` totali** (`P+Z` 43 MB + `Q/Y` 32 MB + batch 20 MB) | **~60–80× meno** |
| **Output finale per `k-means++`** | `23 MB` (`48.000 × 64` `float64`) | `23 MB` (`48.000 × 64` `float64`) | Identico |
| **Complessità asintotica** | $O(m \cdot (Kd)^2)$ | $O\big(m \cdot r \cdot (K + d) + r^2 \cdot K d\big)$ | **~150× meno FLOPs** |
| **Tempo reale su Tesla T4 (CIFAR-100)** | Decine/centinaia di secondi (o OOM) | **`~0,5 secondi` per round** | **>50× più veloce** |

---

## 7. Riassunto Breve per l'Esposizione Orale

> *"Invece di materializzare la matrice $48.000 \times 12.800$ dei gradienti (oltre 2,3 GB), implementiamo una **Matrix-Free Randomized SVD** (Halko–Martinsson–Tropp) su GPU. Sfruttando la struttura di Kronecker $g_x = r_x \otimes z_x$, calcoliamo prima la media e la varianza esatta senza costruire $G$, poi eseguiamo a mini-batch da 512 immagini solo i due prodotti matriciali $Y = \tilde{G}\Omega$ e $B = Q^T\tilde{G}$ con $r = p + 20$ colonne (più una power iteration per sopprimere il rumore). In questo modo riduciamo la PCA di una matrice $48.000 \times 12.800$ a una minuscola SVD esatta $84 \times 12.800$, ottenendo in ~0,5 secondi sia le coordinate proiettate $\Phi_{\text{proj}}$ (ripristinando la media proiettata per preservare le norme dall'origine) sia lo spettro esatto della varianza spiegata."*
