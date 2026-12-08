# Pipeline Kaggle (2× GPU T4) — BADGE Base vs Weighted Cosine BADGE ($\alpha$-BADGE)

Tutte le celle usano la tua repository clonata in **`/kaggle/working/prog_ML`**, con:
- **Dataset temporanei** in `/tmp/badge_data` (fuori da `/kaggle/working`, così non intasano il pannello Output di Kaggle);
- **Risultati e grafici** in `/kaggle/working/cosine_results` e archivio `/kaggle/working/cosine_results_all.zip`;
- **Working directory del notebook mantenuta sempre in `/kaggle/working`** (niente `%cd`), così a fine Cella 3 compare un **link blu cliccabile diretto (`FileLink`)** per scaricare subito lo `.zip` completo sul tuo PC con un click!

> **Impostazioni Kaggle (Session options):** Accelerator = **GPU T4 x2**, Internet = **ON**.  
> **Consiglio importante:** se lanci una run lunga e ti allontani dal PC, usa **Save Version → Save & Run All** in alto a destra (altrimenti dopo ~40–60 min di inattività Kaggle spegne la *Draft Session* e svuota `/kaggle/working`, lasciando solo le immagini già stampate nella pagina!).

---

## Cella 1 — Clone / Pull della repository in `/kaggle/working/prog_ML` (senza `%cd`)
```python
import os, subprocess

# Mantiene la working directory del notebook in /kaggle/working (necessario per i link di download!)
os.chdir('/kaggle/working')

REPO_URL = 'https://github.com/ett02/prog_ML.git'
REPO_DIR = '/kaggle/working/prog_ML'

if not os.path.exists(REPO_DIR):
    subprocess.run(['git', 'clone', REPO_URL, REPO_DIR], check=True)
else:
    subprocess.run(['git', '-C', REPO_DIR, 'pull'], check=True)

subprocess.run(['git', '-C', REPO_DIR, 'log', '-n', '2', '--oneline'], check=True)
```

---

## Cella 2 — Lancio parallelo sulle 2× Tesla T4 (veloce con tensori pre-normalizzati)
*(Tutte le varianti con la stessa replica `rep` usano lo stesso seed iniziale al Round 0, così partono dagli **stessi identici 100 punti etichettati**.)*

```python
import os, sys, time, subprocess, torch

os.chdir('/kaggle/working')
REPO_DIR    = '/kaggle/working/prog_ML'
DATA_DIR    = '/tmp/badge_data'                 # In /tmp per tenere pulito /kaggle/working!
RESULTS_DIR = '/kaggle/working/cosine_results'
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ===== CONFIGURAZIONE STUDIO SU ALPHA =====
DATA         = 'FashionMNIST'          # 'FashionMNIST', 'MNIST', 'CIFAR10', 'SVHN'
MODEL        = 'mlp'                   # 'mlp' (MNIST/FashionMNIST), 'resnet' o 'vgg' (CIFAR10/SVHN)
N_START      = 100
N_QUERIES    = [100, 500]              # Confronta batch piccolo vs batch grande
N_END        = 2600                    # Budget finale etichette
ALPHAS       = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]
FIRST_CENTER = 'prob'                  # 'prob' oppure 'argmax'
REPS         = 2                       # Numero di repliche accoppiate
LR           = 1e-3 if MODEL == 'mlp' else 1e-4
AUG          = 0
MAX_EPOCHS   = 300
PATIENCE     = 50
# ==========================================

if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)
from dataset import get_dataset
get_dataset(DATA, DATA_DIR)
print(f"Dataset {DATA} pronto in {DATA_DIR}", flush=True)

n_gpus = torch.cuda.device_count()
assert n_gpus >= 1, "Nessuna GPU attiva! Seleziona GPU T4 x2 su Kaggle."
gpu_ids = list(range(n_gpus))
print(f"GPU rilevate ({n_gpus}): {[torch.cuda.get_device_name(i) for i in gpu_ids]}", flush=True)

jobs = []
for nq in N_QUERIES:
    for rep in range(1, REPS + 1):
        jobs.append({'variant': 'euclidean', 'alpha': None, 'nQuery': nq, 'rep': rep, 'tag': 'BADGE_Euclidean'})
        for a in ALPHAS:
            jobs.append({'variant': 'cosine', 'alpha': a, 'nQuery': nq, 'rep': rep, 'tag': f'Cosine_a{a:g}'})

print(f"Totale job in coda: {len(jobs)} (eseguiti {n_gpus} alla volta in parallelo)\n", flush=True)

active = {}
failed = []

def launch_job(gpu_id, job):
    tag, nq, rep = job['tag'], job['nQuery'], job['rep']
    out_dir = os.path.join(RESULTS_DIR, f"{DATA}_{MODEL}_q{nq}_{tag}_rep{rep}")
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, 'output.txt')

    cmd = [
        sys.executable, 'cosine_badge/run_cosine_experiment.py',
        '--variant', job['variant'],
        '--first_center', FIRST_CENTER,
        '--data', DATA,
        '--model', MODEL,
        '--path', DATA_DIR,
        '--out_dir', out_dir,
        '--tag', tag,
        '--nStart', str(N_START),
        '--nQuery', str(nq),
        '--nEnd', str(N_END),
        '--lr', str(LR),
        '--aug', str(AUG),
        '--max_epochs', str(MAX_EPOCHS),
        '--patience', str(PATIENCE),
        '--rep', str(rep),
    ]
    if job['variant'] == 'cosine':
        cmd += ['--alpha', str(job['alpha'])]

    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    env['PYTHONUNBUFFERED'] = '1'
    fh = open(log_path, 'w')
    proc = subprocess.Popen(cmd, cwd=REPO_DIR, env=env, stdout=fh, stderr=subprocess.STDOUT)
    name = f"{tag} | q={nq} | rep={rep}"
    print(f"[GPU {gpu_id}] AVVIATO  {name}", flush=True)
    return (proc, fh, name, log_path, time.time())

idx = 0
while idx < len(jobs) or active:
    for g in gpu_ids:
        if g not in active and idx < len(jobs):
            active[g] = launch_job(g, jobs[idx])
            idx += 1

    time.sleep(3)

    for g in list(active.keys()):
        proc, fh, name, log_path, t0 = active[g]
        ret = proc.poll()
        if ret is not None:
            fh.close()
            dt = (time.time() - t0) / 60.0
            del active[g]
            if ret == 0:
                with open(log_path) as f:
                    lines = [l.strip() for l in f if 'testing accuracy' in l]
                last_info = lines[-1].split('\t')[0] + ' labels -> ' + lines[-1].split('\t')[1] if lines else 'ok'
                print(f"[GPU {g}] FINITO   {name} ({dt:.1f} min) | {last_info}", flush=True)
            else:
                failed.append((name, ret, log_path))
                print(f"[GPU {g}] ERRORE   {name} (code {ret}):", flush=True)
                with open(log_path) as f:
                    print(''.join(f.readlines()[-15:]), flush=True)

print(f"\nCompletati {len(jobs) - len(failed)}/{len(jobs)} job. Cartelle create in {RESULTS_DIR}: {len(os.listdir(RESULTS_DIR))}")
```

---

## Cella 3 — Analisi, Link Diretto di Download `.zip`, Tabella HTML e Grafici
```python
import glob, os, subprocess
import pandas as pd
from IPython.display import FileLink, Image, display

# Fondamentale restare in /kaggle/working affinché FileLink generi un link scaricabile!
os.chdir('/kaggle/working')

subprocess.run([
    'python', '/kaggle/working/prog_ML/cosine_badge/analyze_cosine_badge.py',
    '--results_dir', '/kaggle/working/cosine_results',
    '--focus_alpha', 'auto',   # 'auto' confronta 1-vs-1 il miglior alpha contro k-means++ originale (oppure metti es. '2.0')
    '--make_zip', '1'
], check=True)

print("\n=== SCARICA TUTTI I RISULTATI (CSV + PDF + PNG + LOG) CON UN CLICK QUI SOTTO ===")
display(FileLink('cosine_results_all.zip'))

print("\n=== TABELLA RIASSUNTIVA ===")
display(pd.read_csv('/kaggle/working/cosine_results/summary_table.csv'))

delta_csv = '/kaggle/working/cosine_results/delta_vs_original_summary.csv'
if os.path.exists(delta_csv):
    print("\n=== GUADAGNO / DIFFERENZA RISPETTO AL k-means++ ORIGINALE (punti %) ===")
    display(pd.read_csv(delta_csv))

for png in sorted(glob.glob('/kaggle/working/cosine_results/figures/*.png')):
    print("\n" + "=" * 70)
    print("Figura:", png)
    display(Image(filename=png))
```
