# Pipeline Kaggle (2× GPU T4) — Studio *Warm-Starting* & *Data Augmentation* su BADGE

Tutte le celle lavorano con la tua repository clonata in **`/kaggle/working/prog_ML`**, mantenendo la working directory del notebook sempre in **`/kaggle/working`**:
- **Dataset temporanei**: `/tmp/badge_data` (fuori da `/kaggle/working` per non sporcare l'Output);
- **Risultati e figure**: `/kaggle/working/warmstart_results` + archivio scaricabile **`/kaggle/working/warmstart_results_all.zip`** tramite link blu cliccabile diretto (`FileLink`).

Con `2` repliche dei 4 regimi di BADGE (`Cold_NoAug`, `Warm_NoAug`, `Cold_Aug`, `Warm_Aug`), ci sono **solo 8 job totali** (4 per ciascuna Tesla T4), che su **CIFAR-10 + ResNet-18** terminano in circa **18–25 minuti**.

> **Impostazioni Kaggle (Session options):** Accelerator = **GPU T4 x2**, Internet = **ON**.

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

## Cella 2 — Lancio parallelo sulle 2× Tesla T4 (Matrice $2 \times 2$ su BADGE)
*(Tutte e 4 le configurazioni della stessa replica `rep` usano lo stesso seed iniziale al Round 0, partendo dagli **stessi identici 1000 campioni etichettati**.)*

```python
import os, sys, time, subprocess, torch

os.chdir('/kaggle/working')
REPO_DIR    = '/kaggle/working/prog_ML'
DATA_DIR    = '/tmp/badge_data'
RESULTS_DIR = '/kaggle/working/warmstart_results'
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ===== CONFIGURAZIONE STUDIO 2x2 SU BADGE =====
DATA            = 'CIFAR10'     # 'CIFAR10', 'SVHN', 'FashionMNIST', 'MNIST'
MODEL           = 'resnet'      # 'resnet' o 'vgg' (per CIFAR10/SVHN), 'mlp' (per FashionMNIST/MNIST)
N_START         = 1000          # 1000 evita il collasso di BatchNorm al Round 0
N_QUERY         = 1000
N_END           = 10000         # 9 round di acquisizione (da 1000 a 10000 etichette)
REPS            = 2             # Numero di repliche accoppiate (>= 2 per barre d'errore)
LR              = 1e-3
WARM_LR_FACTOR  = 0.5           # LR di fine-tuning nei round >= 1 in modalita warm
MAX_EPOCHS_COLD = 120
MIN_EPOCHS_WARM = 20
MAX_EPOCHS_WARM = 60
PATIENCE        = 25
# ==============================================

REGIMES = [
    {'train_mode': 'cold', 'aug': 0, 'tag': 'BADGE_Cold_NoAug'},  # Baseline originale paper
    {'train_mode': 'warm', 'aug': 0, 'tag': 'BADGE_Warm_NoAug'},  # Solo Fine-Tuning
    {'train_mode': 'cold', 'aug': 1, 'tag': 'BADGE_Cold_Aug'},    # Solo Data Augmentation
    {'train_mode': 'warm', 'aug': 1, 'tag': 'BADGE_Warm_Aug'},    # Applicativo Completo
]

if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)
from dataset import get_dataset
get_dataset(DATA, DATA_DIR)
print(f"Dataset {DATA} pronto in {DATA_DIR}", flush=True)

n_gpus = torch.cuda.device_count()
assert n_gpus >= 1, "Nessuna GPU attiva! Seleziona GPU T4 x2 su Kaggle."
gpu_ids = list(range(n_gpus))
print(f"GPU rilevate ({n_gpus}): {[torch.cuda.get_device_name(i) for i in gpu_ids]}", flush=True)

jobs = [dict(reg, rep=rep) for rep in range(1, REPS + 1) for reg in REGIMES]
print(f"Totale job BADGE in coda: {len(jobs)} (eseguiti {n_gpus} alla volta in parallelo)\n", flush=True)

active = {}
failed = []

def launch_job(gpu_id, job):
    tag, rep = job['tag'], job['rep']
    out_dir = os.path.join(RESULTS_DIR, f"{DATA}_{MODEL}_q{N_QUERY}_{tag}_rep{rep}")
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, 'output.txt')

    cmd = [
        sys.executable, 'warmstart_aug_badge/run_warmstart_badge.py',
        '--train_mode', job['train_mode'],
        '--aug', str(job['aug']),
        '--data', DATA,
        '--model', MODEL,
        '--path', DATA_DIR,
        '--out_dir', out_dir,
        '--tag', tag,
        '--nStart', str(N_START),
        '--nQuery', str(N_QUERY),
        '--nEnd', str(N_END),
        '--lr', str(LR),
        '--warm_lr_factor', str(WARM_LR_FACTOR),
        '--max_epochs_cold', str(MAX_EPOCHS_COLD),
        '--min_epochs_warm', str(MIN_EPOCHS_WARM),
        '--max_epochs_warm', str(MAX_EPOCHS_WARM),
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

print(f"\nCompletati {len(jobs) - len(failed)}/{len(jobs)} job. Cartelle in {RESULTS_DIR}: {len(os.listdir(RESULTS_DIR))}")
```

---

## Cella 3 — Analisi, Link Diretto di Download `.zip`, Tabelle HTML e 5 Grafici
```python
import glob, os, subprocess
import pandas as pd
from IPython.display import FileLink, Image, display

os.chdir('/kaggle/working')

subprocess.run([
    'python', '/kaggle/working/prog_ML/warmstart_aug_badge/analyze_warmstart_badge.py',
    '--results_dir', '/kaggle/working/warmstart_results',
    '--make_zip', '1'
], check=True)

print("\n=== SCARICA TUTTI I RISULTATI (CSV + PDF + PNG + LOG) CON UN CLICK QUI SOTTO ===")
display(FileLink('warmstart_results_all.zip'))

print("\n=== CONFRONTO DIRETTO CONTRO BADGE BASE (Cold_NoAug) & SPEEDUP ===")
display(pd.read_csv('/kaggle/working/warmstart_results/delta_vs_base_summary.csv'))

print("\n=== TABELLA METRICHE COMPLETA ===")
display(pd.read_csv('/kaggle/working/warmstart_results/summary_table.csv'))

for png in sorted(glob.glob('/kaggle/working/warmstart_results/figures/*.png')):
    print("\n" + "=" * 70)
    print("Figura:", png)
    display(Image(filename=png))
```
