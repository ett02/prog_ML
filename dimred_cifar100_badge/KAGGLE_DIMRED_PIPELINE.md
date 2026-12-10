# Pipeline Kaggle (2× GPU T4) — Riduzione Dimensionale BADGE su CIFAR-100 (`Exact` vs `Top-m` vs `PCA`)

Tutte le celle lavorano con la repository clonata in **`/kaggle/working/prog_ML`**, mantenendo la working directory sempre in **`/kaggle/working`**:
- **Dataset temporanei**: `/tmp/badge_data` (fuori da `/kaggle/working`);
- **Risultati, benchmark e grafici**: `/kaggle/working/dimred_results` + link blu cliccabile diretto **`FileLink('dimred_results_all.zip')`**.

> **Impostazioni Kaggle (Session options):** Accelerator = **GPU T4 x2**, Internet = **ON**.  
> **Consiglio:** per la run completa da 12 job (~60–75 min in `cold`, oppure ~35–40 min con `TRAIN_MODE = 'warm'`), usa **Save Version → Save & Run All** così i file restano salvati in modo permanente anche se chiudi il browser.

---

## Cella 1 — Clone / Pull della repository in `/kaggle/working/prog_ML` (senza `%cd`)
```python
import os, subprocess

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

## Cella 2 — Micro-Benchmark Scalabilità + Lancio Parallelo sulle 2× Tesla T4 (CIFAR-100)
*(Tutti i metodi della stessa replica `rep` partono dallo stesso identico modello al Round 0 grazie al seed accoppiato `1000 + rep`.)*

```python
import os, sys, time, subprocess, torch
from torchvision import datasets

os.chdir('/kaggle/working')
REPO_DIR    = '/kaggle/working/prog_ML'
DATA_DIR    = '/tmp/badge_data'
RESULTS_DIR = '/kaggle/working/dimred_results'
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ===== CONFIGURAZIONE ESPERIMENTO CIFAR-100 =====
DATA       = 'CIFAR100'    # K=100 classi -> g_x in R^{12800}
TRAIN_MODE = 'cold'        # 'cold' (isola la pura riduzione) oppure 'warm' (~2x piu' veloce)
AUG        = 1             # Data augmentation attiva (RandomCrop + Flip)
N_START    = 2000          # 20 esempi iniziali per classe
N_QUERY    = 2000          # Batch da 2000 punti per round
N_END      = 20000         # 9 round di acquisizione (4% -> 40% di CIFAR-100)
REPS       = 2             # Numero di repliche accoppiate (>= 2 per barre d'errore)
LR         = 1e-3
MAX_EPOCHS = 100
PATIENCE   = 20
# ================================================

METHODS = [
    {'method': 'exact', 'top_m': 100, 'proj_dim': 0,   'tag': 'BADGE_Exact'},
    {'method': 'top_m', 'top_m': 1,   'proj_dim': 0,   'tag': 'BADGE_Top1'},
    {'method': 'top_m', 'top_m': 5,   'proj_dim': 0,   'tag': 'BADGE_Top5'},
    {'method': 'top_m', 'top_m': 10,  'proj_dim': 0,   'tag': 'BADGE_Top10'},
    {'method': 'pca',   'top_m': 0,   'proj_dim': 64,  'tag': 'BADGE_PCA_64'},
    {'method': 'pca',   'top_m': 0,   'proj_dim': 256, 'tag': 'BADGE_PCA_256'},
]

# 1. Pre-scarica CIFAR-100 una sola volta (evita conflitti tra le 2 GPU)
datasets.CIFAR100(os.path.join(DATA_DIR, 'CIFAR100'), train=True, download=True)
datasets.CIFAR100(os.path.join(DATA_DIR, 'CIFAR100'), train=False, download=True)
print(f"Dataset {DATA} pronto in {DATA_DIR}", flush=True)

# 2. Micro-benchmark rapido (~15s): misura tempi e RAM vs BADGE Naive Esplicito 2020 (2.56 GB)
subprocess.run([
    sys.executable, 'dimred_cifar100_badge/run_dimred_experiment.py',
    '--method', 'benchmark', '--data', DATA,
    '--nStart', str(N_START), '--nQuery', str(N_QUERY),
    '--out_root', RESULTS_DIR,
], cwd=REPO_DIR, check=True)

# 3. Scheduler parallelo sulle 2x Tesla T4
n_gpus = torch.cuda.device_count()
assert n_gpus >= 1, "Nessuna GPU attiva! Seleziona GPU T4 x2 su Kaggle."
gpu_ids = list(range(n_gpus))
print(f"\nGPU rilevate ({n_gpus}): {[torch.cuda.get_device_name(i) for i in gpu_ids]}", flush=True)

jobs = [dict(m, rep=rep) for rep in range(1, REPS + 1) for m in METHODS]
print(f"Totale job CIFAR-100 in coda: {len(jobs)} (eseguiti {n_gpus} alla volta in parallelo)\n", flush=True)

active = {}
failed = []

def launch_job(gpu_id, job):
    tag, rep = job['tag'], job['rep']
    out_dir = os.path.join(RESULTS_DIR, f"{DATA}_resnet_q{N_QUERY}_{tag}_rep{rep}")
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, 'output.txt')

    cmd = [
        sys.executable, 'dimred_cifar100_badge/run_dimred_experiment.py',
        '--method', job['method'],
        '--top_m', str(job['top_m']),
        '--proj_dim', str(job['proj_dim']),
        '--data', DATA,
        '--train_mode', TRAIN_MODE,
        '--aug', str(AUG),
        '--path', DATA_DIR,
        '--out_dir', out_dir,
        '--tag', tag,
        '--nStart', str(N_START),
        '--nQuery', str(N_QUERY),
        '--nEnd', str(N_END),
        '--lr', str(LR),
        '--max_epochs', str(MAX_EPOCHS),
        '--patience', str(PATIENCE),
        '--rep', str(rep),
    ]

    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    env['PYTHONUNBUFFERED'] = '1'
    fh = open(log_path, 'w')
    proc = subprocess.Popen(cmd, cwd=REPO_DIR, env=env, stdout=fh, stderr=subprocess.STDOUT)
    name = f"{tag} | rep={rep}"
    print(f"[GPU {gpu_id}] AVVIATO  {name}", flush=True)
    return (proc, fh, name, log_path, time.time())

idx = 0
while idx < len(jobs) or active:
    for g in gpu_ids:
        if g not in active and idx < len(jobs):
            active[g] = launch_job(g, jobs[idx])
            idx += 1

    time.sleep(4)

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
                last_info = ' | '.join(lines[-1].split('\t')[:3]) if lines else 'ok'
                print(f"[GPU {g}] FINITO   {name} ({dt:.1f} min) | {last_info}", flush=True)
            else:
                failed.append((name, ret, log_path))
                print(f"[GPU {g}] ERRORE   {name} (code {ret}):", flush=True)
                with open(log_path) as f:
                    print(''.join(f.readlines()[-15:]), flush=True)

print(f"\nCompletati {len(jobs) - len(failed)}/{len(jobs)} job. Risultati in: {RESULTS_DIR}")
```

---

## Cella 3 — Analisi, Link Diretto `.zip`, Tabelle HTML e 5 Grafici
```python
import glob, os, subprocess
import pandas as pd
from IPython.display import FileLink, Image, display

os.chdir('/kaggle/working')

subprocess.run([
    'python', '/kaggle/working/prog_ML/dimred_cifar100_badge/analyze_dimred_badge.py',
    '--results_dir', '/kaggle/working/dimred_results',
    '--make_zip', '1'
], check=True)

print("\n=== SCARICA TUTTI I RISULTATI (CSV + PDF + PNG + LOG) CON UN CLICK QUI SOTTO ===")
display(FileLink('dimred_results_all.zip'))

bm_csv = '/kaggle/working/dimred_results/benchmark_scalability.csv'
if os.path.exists(bm_csv):
    print("\n=== MICRO-BENCHMARK TEMPI & RAM vs BADGE NAIVE 2020 ===")
    display(pd.read_csv(bm_csv))

print("\n=== DIFFERENZE RISPETTO A BADGE EXACT (12.800 dim) ===")
display(pd.read_csv('/kaggle/working/dimred_results/delta_vs_exact_summary.csv'))

for png in sorted(glob.glob('/kaggle/working/dimred_results/figures/*.png')):
    print("\n" + "=" * 70)
    print("Figura:", png)
    display(Image(filename=png))
```
