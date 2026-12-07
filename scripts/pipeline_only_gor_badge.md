Analyzed cose_utili.md:L1-452
Ran verify compilation of BADGE-only metrics scripts
Ran verify syntax of BADGE-only Kaggle cells

Perfetto: se il vostro obiettivo è **studiare e sperimentare esclusivamente su BADGE** ("giocando" con i suoi parametri come batch size `nQuery`, dimensione embedding `nEmb`, learning rate `lr`, data augmentation `aug`, modello o dataset), allora:

1. **Non vi serve più `agg_results.py`**: quello script nasceva solo per confrontare 7 algoritmi diversi contro `rand` e leggeva **una sola metrica** (`testing accuracy`).
2. **Risparmiate il 75% del tempo GPU**: invece di sprecare ore su `rand`, `marg`, `coreset`, usate **entrambe le Tesla T4 solo per run di BADGE** (dividendo tra le 2 GPU le repliche e le diverse configurazioni di BADGE che volete esplorare).

Qui sotto trovi una **pipeline completa in 3 celle dedicata solo a BADGE** che estrae a ogni round **tutte le metriche esterne e interne di BADGE** salvandole in `.csv` + grafici `.pdf`/`.png`:

- **Performance sul Test Set**: `test_acc`, `test_loss`, `precision_macro`, `recall_macro`, `f1_macro`, **AULC** (*Area Under the Learning Curve* normalizzata) e **Confusion Matrix** finale.
- **Metriche interne specifiche di BADGE (sul batch selezionato a ogni round)**:
  - `grad_norm_sel_mean` vs `grad_norm_pool_mean`: norma L2 media dei **gradient embeddings** scelti da BADGE rispetto alla media del pool (mostra quanto BADGE pesca punti ad alto gradiente);
  - `entropy_sel_mean` e `conf_sel_mean` (vs pool): incertezza predittiva sui punti scelti;
  - `query_error_rate`: % di punti scelti da BADGE su cui il modello attuale sbagliava predizione prima del retraining;
  - `batch_class_balance` ($\in [0,1]$) e `batch_unique_classes`: indice di diversità/bilanciamento delle classi reali pescate nel batch (`1.0` = distribuzione perfettamente uniforme su tutte le classi);
  - `kmeanspp_d2_sum`: somma residua delle distanze $D^2$ di `k-means++`.
- **Metriche computazionali**: `train_epochs` (epoche per arrivare al 99%), `train_time_s`, `query_time_s` *(e imposta già `num_workers=0` eliminando il collo di bottiglia CPU)*.

---

### Cella 1 — Setup repo + strumentazione delle metriche interne di BADGE
*(Eseguila una sola volta all'inizio della sessione.)*

```python
import os, shutil

SRC_DIR = '/kaggle/input/datasets/ettorealoe/git-repo-prog-ml'
DST_DIR = '/kaggle/working/badge'

if os.path.exists(DST_DIR):
    shutil.rmtree(DST_DIR)
shutil.copytree(SRC_DIR, DST_DIR)

# 1. Pulisce gli import inutilizzati in bait e baseline (importati da __init__.py)
for fname in ['bait_sampling.py', 'baseline_sampling.py']:
    path = os.path.join(DST_DIR, 'query_strategies', fname)
    with open(path, 'r') as f:
        lines = f.readlines()
    with open(path, 'w') as f:
        f.writelines([l for l in lines if 'torchfile' not in l and 'sklearn' not in l])

# 2. Fix strategy.py (compatibilità VGG/linMod + restituisce il numero di epoche da train())
strat_path = os.path.join(DST_DIR, 'query_strategies', 'strategy.py')
with open(strat_path, 'r') as f:
    txt = f.read()
txt = txt.replace(
    "probs = torch.zeros(len(Y), self.clf.linear.out_features)",
    "probs = torch.zeros(len(Y), len(np.unique(self.Y)))"
).replace(
    "#    attempts = 0",
    "#    attempts = 0\n        return epoch - 1"
)
with open(strat_path, 'w') as f:
    f.write(txt)

# 3. Fix dataset.py per FashionMNIST
ds_path = os.path.join(DST_DIR, 'dataset.py')
with open(ds_path, 'r') as f:
    txt = f.read()
txt = txt.replace(
    "x = Image.fromarray(x.numpy(), mode='L')",
    "x = Image.fromarray(x if isinstance(x, np.ndarray) else x.numpy(), mode='L')"
)
with open(ds_path, 'w') as f:
    f.write(txt)

# 4. Aggiorna badge_sampling.py: veloce + salva le statistiche interne di BADGE a ogni query
with open(os.path.join(DST_DIR, 'query_strategies', 'badge_sampling.py'), 'w') as f:
    f.write("""import numpy as np
from .strategy import Strategy


def distance(X1, X2, mu):
    Y1, Y2 = mu
    X1_vec, X1_norm_square = X1
    X2_vec, X2_norm_square = X2
    Y1_vec, Y1_norm_square = Y1
    Y2_vec, Y2_norm_square = Y2
    dist = X1_norm_square * X2_norm_square + Y1_norm_square * Y2_norm_square - 2 * (X1_vec @ Y1_vec) * (X2_vec @ Y2_vec)
    assert np.min(dist) / np.max(dist) > -1e-4
    return np.sqrt(np.clip(dist, a_min=0, a_max=None))


def init_centers(X1, X2, chosen, chosen_list, mu, D2):
    if len(chosen) == 0:
        ind = int(np.argmax(X1[1] * X2[1]))
        mu = [((X1[0][ind], X1[1][ind]), (X2[0][ind], X2[1][ind]))]
        D2 = distance(X1, X2, mu[0]).ravel().astype(float)
        D2[ind] = 0
    else:
        newD = distance(X1, X2, mu[-1]).ravel().astype(float)
        D2 = np.minimum(D2, newD)
        D2[chosen_list] = 0
        D2_sq = D2 ** 2
        s_d2 = np.sum(D2_sq)
        if s_d2 > 0:
            Ddist = D2_sq / s_d2
            ind = int(np.random.choice(len(Ddist), p=Ddist))
            while ind in chosen:
                ind = int(np.random.choice(len(Ddist), p=Ddist))
        else:
            avail = [i for i in range(len(D2)) if i not in chosen]
            ind = int(np.random.choice(avail))
        mu.append(((X1[0][ind], X1[1][ind]), (X2[0][ind], X2[1][ind])))
    chosen.add(ind)
    chosen_list.append(ind)
    return chosen, chosen_list, mu, D2


class BadgeSampling(Strategy):
    def __init__(self, X, Y, idxs_lb, net, handler, args):
        super(BadgeSampling, self).__init__(X, Y, idxs_lb, net, handler, args)
        self.last_query_stats = {}

    def query(self, n):
        idxs_unlabeled = np.arange(self.n_pool)[~self.idxs_lb]
        embs, probs = self.get_embedding(self.X[idxs_unlabeled], self.Y.numpy()[idxs_unlabeled], return_probs=True)
        embs = embs.numpy()
        raw_probs = probs.numpy()

        pred_labels = np.argmax(raw_probs, axis=-1)
        conf = np.max(raw_probs, axis=-1)
        ent = -np.sum(raw_probs * np.log(np.clip(raw_probs, 1e-12, 1.0)), axis=-1)

        m = (~self.idxs_lb).sum()
        mu, D2, chosen, chosen_list = None, None, set(), []
        emb_norms_square = np.sum(embs ** 2, axis=-1)

        res_probs = -1.0 * raw_probs.copy()
        res_probs[np.arange(m), pred_labels] += 1.0
        prob_norms_square = np.sum(res_probs ** 2, axis=-1)
        grad_norms = np.sqrt(prob_norms_square * emb_norms_square)

        for _ in range(n):
            chosen, chosen_list, mu, D2 = init_centers(
                (res_probs, prob_norms_square), (embs, emb_norms_square),
                chosen, chosen_list, mu, D2
            )

        sel = np.array(chosen_list)
        true_y_sel = self.Y.numpy()[idxs_unlabeled[sel]]
        pred_y_sel = pred_labels[sel]
        n_classes = raw_probs.shape[1]
        counts = np.bincount(true_y_sel, minlength=n_classes)
        p_cls = counts[counts > 0] / float(len(true_y_sel))
        class_balance = float(-np.sum(p_cls * np.log(p_cls)) / np.log(n_classes)) if n_classes > 1 else 1.0

        self.last_query_stats = {
            'grad_norm_sel_mean': float(np.mean(grad_norms[sel])),
            'grad_norm_pool_mean': float(np.mean(grad_norms)),
            'conf_sel_mean': float(np.mean(conf[sel])),
            'conf_pool_mean': float(np.mean(conf)),
            'entropy_sel_mean': float(np.mean(ent[sel])),
            'entropy_pool_mean': float(np.mean(ent)),
            'query_error_rate': float(np.mean(pred_y_sel != true_y_sel)),
            'batch_unique_classes': int(np.sum(counts > 0)),
            'batch_class_balance': class_balance,
            'kmeanspp_d2_sum': float(np.sum(D2)) if D2 is not None else 0.0,
        }
        return idxs_unlabeled[chosen_list]
""")

# 5. Crea run_badge_metrics.py: esegue BADGE e salva metrics.csv + confusion_matrix.npy
with open(os.path.join(DST_DIR, 'run_badge_metrics.py'), 'w') as f:
    f.write("""import argparse, csv, gc, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

from dataset import get_dataset, get_handler
import resnet, vgg
from query_strategies import BadgeSampling

parser = argparse.ArgumentParser()
parser.add_argument('--data', type=str, required=True)
parser.add_argument('--model', type=str, default='mlp')
parser.add_argument('--path', type=str, default='data')
parser.add_argument('--out_dir', type=str, required=True)
parser.add_argument('--tag', type=str, default='badge')
parser.add_argument('--rep', type=int, default=1)
parser.add_argument('--lr', type=float, default=1e-4)
parser.add_argument('--nStart', type=int, default=100)
parser.add_argument('--nQuery', type=int, default=100)
parser.add_argument('--nEnd', type=int, default=2000)
parser.add_argument('--nEmb', type=int, default=128)
parser.add_argument('--rounds', type=int, default=0)
parser.add_argument('--aug', type=int, default=0)
opts = parser.parse_args()

os.makedirs(opts.out_dir, exist_ok=True)
os.makedirs(opts.path, exist_ok=True)

args_pool = {
    'MNIST': {
        'n_epoch': 10,
        'transform': transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]),
        'loader_tr_args': {'batch_size': 64, 'num_workers': 0},
        'loader_te_args': {'batch_size': 1000, 'num_workers': 0},
    },
    'FashionMNIST': {
        'n_epoch': 10,
        'transform': transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]),
        'loader_tr_args': {'batch_size': 64, 'num_workers': 0},
        'loader_te_args': {'batch_size': 1000, 'num_workers': 0},
    },
    'SVHN': {
        'n_epoch': 20,
        'transform': transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970))]),
        'loader_tr_args': {'batch_size': 64, 'num_workers': 0},
        'loader_te_args': {'batch_size': 1000, 'num_workers': 0},
    },
    'CIFAR10': {
        'n_epoch': 3,
        'transform': transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
        ]),
        'loader_tr_args': {'batch_size': 128, 'num_workers': 0},
        'loader_te_args': {'batch_size': 1000, 'num_workers': 0},
        'transformTest': transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))]),
    },
}
for k in ['MNIST', 'FashionMNIST', 'SVHN']:
    args_pool[k]['transformTest'] = args_pool[k]['transform']
if opts.aug == 0:
    args_pool['CIFAR10']['transform'] = args_pool['CIFAR10']['transformTest']

args = args_pool[opts.data]
args['lr'] = opts.lr
args['modelType'] = opts.model

X_tr, Y_tr, X_te, Y_te = get_dataset(opts.data, opts.path)
if not isinstance(X_tr[0], np.ndarray):
    X_tr = X_tr.numpy()
if isinstance(X_te, torch.Tensor):
    X_te = X_te.numpy()

n_classes = int(len(np.unique(Y_tr.numpy())))
dim = np.shape(X_tr)[1:]
handler = get_handler(opts.data)

class linMod(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = int(np.prod(dim))
        self.lm = nn.Linear(self.dim, n_classes)
    def forward(self, x):
        x = x.view(-1, self.dim)
        return self.lm(x), x
    def get_embedding_dim(self):
        return self.dim

class mlpMod(nn.Module):
    def __init__(self, dim, embSize=128):
        super().__init__()
        self.embSize = embSize
        self.dim = int(np.prod(dim))
        self.lm1 = nn.Linear(self.dim, embSize)
        self.linear = nn.Linear(embSize, n_classes, bias=False)
    def forward(self, x):
        x = x.view(-1, self.dim)
        emb = F.relu(self.lm1(x))
        return self.linear(emb), emb
    def get_embedding_dim(self):
        return self.embSize

if opts.model == 'mlp':
    net = mlpMod(dim, embSize=opts.nEmb)
elif opts.model == 'resnet':
    net = resnet.ResNet18()
elif opts.model == 'vgg':
    net = vgg.VGG('VGG16')
elif opts.model == 'lin':
    net = linMod(dim)
else:
    raise ValueError(f'Modello non valido: {opts.model}')

n_pool = len(Y_tr)
idxs_lb = np.zeros(n_pool, dtype=bool)
idxs_tmp = np.arange(n_pool)
np.random.shuffle(idxs_tmp)
idxs_lb[idxs_tmp[:opts.nStart]] = True

strategy = BadgeSampling(X_tr, Y_tr, idxs_lb, net, handler, args)
num_round = int((opts.nEnd - opts.nStart) / opts.nQuery)

csv_path = os.path.join(opts.out_dir, 'metrics.csv')
fieldnames = [
    'tag', 'data', 'model', 'nStart', 'nQuery', 'nEmb', 'lr', 'aug', 'rep',
    'round', 'n_labeled', 'n_unlabeled',
    'test_acc', 'test_loss', 'precision_macro', 'recall_macro', 'f1_macro',
    'train_epochs', 'train_time_s', 'query_time_s',
    'grad_norm_sel_mean', 'grad_norm_pool_mean',
    'entropy_sel_mean', 'entropy_pool_mean',
    'conf_sel_mean', 'conf_pool_mean',
    'query_error_rate', 'batch_unique_classes', 'batch_class_balance', 'kmeanspp_d2_sum'
]

def evaluate():
    logits = strategy.predict_prob(X_te, Y_te, exp=False)
    test_loss = float(F.cross_entropy(logits, Y_te.long()).item())
    preds = logits.argmax(dim=1).numpy()
    y_true = Y_te.numpy()
    acc = float((preds == y_true).mean())
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, preds, average='macro', zero_division=0)
    return acc, test_loss, float(prec), float(rec), float(f1), y_true, preds

with open(csv_path, 'w', newline='') as cf:
    writer = csv.DictWriter(cf, fieldnames=fieldnames)
    writer.writeheader()

    t0 = time.time()
    epochs = strategy.train(verbose=False)
    tr_time = time.time() - t0
    acc, loss, prec, rec, f1, y_true, preds = evaluate()
    print(f"{int(idxs_lb.sum())}\\ttesting accuracy {acc:.4f}\\tf1 {f1:.4f}\\tloss {loss:.4f}\\tepochs {epochs}", flush=True)

    writer.writerow({
        'tag': opts.tag, 'data': opts.data, 'model': opts.model,
        'nStart': opts.nStart, 'nQuery': opts.nQuery, 'nEmb': opts.nEmb,
        'lr': opts.lr, 'aug': opts.aug, 'rep': opts.rep,
        'round': 0, 'n_labeled': int(idxs_lb.sum()), 'n_unlabeled': int((~idxs_lb).sum()),
        'test_acc': acc, 'test_loss': loss,
        'precision_macro': prec, 'recall_macro': rec, 'f1_macro': f1,
        'train_epochs': epochs, 'train_time_s': round(tr_time, 3), 'query_time_s': 0.0,
        'grad_norm_sel_mean': np.nan, 'grad_norm_pool_mean': np.nan,
        'entropy_sel_mean': np.nan, 'entropy_pool_mean': np.nan,
        'conf_sel_mean': np.nan, 'conf_pool_mean': np.nan,
        'query_error_rate': np.nan, 'batch_unique_classes': np.nan,
        'batch_class_balance': np.nan, 'kmeanspp_d2_sum': np.nan,
    })
    cf.flush()

    for rd in range(1, num_round + 1):
        torch.cuda.empty_cache()
        gc.collect()

        tq = time.time()
        q_idxs = strategy.query(opts.nQuery)
        q_time = time.time() - tq
        q_stats = strategy.last_query_stats

        idxs_lb[q_idxs] = True
        strategy.update(idxs_lb)

        t0 = time.time()
        epochs = strategy.train(verbose=False)
        tr_time = time.time() - t0

        acc, loss, prec, rec, f1, y_true, preds = evaluate()
        print(
            f"{int(idxs_lb.sum())}\\ttesting accuracy {acc:.4f}\\tf1 {f1:.4f}\\tloss {loss:.4f}"
            f"\\tq_err {q_stats['query_error_rate']:.3f}\\tq_time {q_time:.2f}s\\ttr_time {tr_time:.2f}s",
            flush=True
        )

        row = {
            'tag': opts.tag, 'data': opts.data, 'model': opts.model,
            'nStart': opts.nStart, 'nQuery': opts.nQuery, 'nEmb': opts.nEmb,
            'lr': opts.lr, 'aug': opts.aug, 'rep': opts.rep,
            'round': rd, 'n_labeled': int(idxs_lb.sum()), 'n_unlabeled': int((~idxs_lb).sum()),
            'test_acc': acc, 'test_loss': loss,
            'precision_macro': prec, 'recall_macro': rec, 'f1_macro': f1,
            'train_epochs': epochs, 'train_time_s': round(tr_time, 3), 'query_time_s': round(q_time, 3),
        }
        row.update(q_stats)
        writer.writerow(row)
        cf.flush()

        if int((~strategy.idxs_lb).sum()) < opts.nQuery:
            break
        if opts.rounds > 0 and rd >= opts.rounds:
            break

np.save(os.path.join(opts.out_dir, 'confusion_matrix.npy'), confusion_matrix(y_true, preds))
""")

print("Pipeline BADGE pronta in:", DST_DIR)
```

---

### Cella 2 — Lancia esperimenti SOLO su BADGE sulle 2 GPU T4 in parallelo
*(In `CONFIGS` puoi mettere **1 sola configurazione** — le 2 GPU faranno le 2 repliche contemporaneamente — oppure **più varianti di BADGE** per vedere come cambia al variare di `nQuery`, `nEmb`, `lr`, `model`, `data`!)*

```python
import os, sys, time, subprocess, torch

BADGE_DIR   = '/kaggle/working/badge'
RESULTS_DIR = '/kaggle/working/badge_results'
os.makedirs(RESULTS_DIR, exist_ok=True)

# ===== GIOCA CON LE CONFIGURAZIONI DI BADGE QUI =====
CONFIGS = [
    # Esempio: confronta l'effetto della dimensione del batch (nQuery) su BADGE
    {'tag': 'BADGE_q100', 'data': 'MNIST', 'model': 'mlp', 'nStart': 100, 'nQuery': 100, 'nEnd': 2000, 'nEmb': 128, 'lr': 1e-4, 'aug': 0, 'rounds': 0},
    {'tag': 'BADGE_q250', 'data': 'MNIST', 'model': 'mlp', 'nStart': 100, 'nQuery': 250, 'nEnd': 2000, 'nEmb': 128, 'lr': 1e-4, 'aug': 0, 'rounds': 0},
    {'tag': 'BADGE_q500', 'data': 'MNIST', 'model': 'mlp', 'nStart': 100, 'nQuery': 500, 'nEnd': 2000, 'nEmb': 128, 'lr': 1e-4, 'aug': 0, 'rounds': 0},
    # Esempio CIFAR-10 + ResNet18 (decommenta se vuoi lanciarlo):
    # {'tag': 'BADGE_CIFAR_q1000', 'data': 'CIFAR10', 'model': 'resnet', 'nStart': 100, 'nQuery': 1000, 'nEnd': 15100, 'nEmb': 128, 'lr': 1e-4, 'aug': 0, 'rounds': 0},
]
REPS = 2   # Repliche per ogni configurazione (distribuite sulle 2 T4)
# ====================================================

if BADGE_DIR not in sys.path:
    sys.path.insert(0, BADGE_DIR)
from dataset import get_dataset
for ds_name in sorted({c['data'] for c in CONFIGS}):
    get_dataset(ds_name, os.path.join(BADGE_DIR, 'data'))
    print(f"Dataset {ds_name} pronto.", flush=True)

n_gpus = torch.cuda.device_count()
assert n_gpus >= 1, "Nessuna GPU rilevata! Attiva GPU T4 x2."
gpu_ids = list(range(n_gpus))
print(f"GPU attive ({n_gpus}): {[torch.cuda.get_device_name(i) for i in gpu_ids]}", flush=True)

jobs = [(cfg, rep) for cfg in CONFIGS for rep in range(1, REPS + 1)]
active = {}
failed = []

def launch(gpu_id, cfg, rep):
    out_dir = os.path.join(RESULTS_DIR, f"{cfg['tag']}_rep{rep}")
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, 'output.txt')
    cmd = [
        sys.executable, 'run_badge_metrics.py',
        '--tag', cfg['tag'], '--data', cfg['data'], '--model', cfg['model'],
        '--nStart', str(cfg['nStart']), '--nQuery', str(cfg['nQuery']),
        '--nEnd', str(cfg['nEnd']), '--nEmb', str(cfg.get('nEmb', 128)),
        '--lr', str(cfg.get('lr', 1e-4)), '--aug', str(cfg.get('aug', 0)),
        '--rounds', str(cfg.get('rounds', 0)), '--rep', str(rep),
        '--out_dir', out_dir,
    ]
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    env['PYTHONUNBUFFERED'] = '1'
    fh = open(log_path, 'w')
    proc = subprocess.Popen(cmd, cwd=BADGE_DIR, env=env, stdout=fh, stderr=subprocess.STDOUT)
    name = f"{cfg['tag']} (rep {rep})"
    print(f"[GPU {gpu_id}] AVVIATO {name}", flush=True)
    return (proc, fh, name, log_path, time.time())

idx = 0
while idx < len(jobs) or active:
    for g in gpu_ids:
        if g not in active and idx < len(jobs):
            cfg, rep = jobs[idx]
            active[g] = launch(g, cfg, rep)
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
                print(f"[GPU {g}] COMPLETATO {name} ({dt:.1f} min) | {lines[-1] if lines else ''}", flush=True)
            else:
                failed.append((name, ret, log_path))
                print(f"[GPU {g}] ERRORE {name} (code {ret}):", flush=True)
                with open(log_path) as f:
                    print(''.join(f.readlines()[-15:]), flush=True)

print(f"\nTerminati {len(jobs) - len(failed)}/{len(jobs)} job BADGE.")
```

---

### Cella 3 — Report metriche BADGE (CSV + Dashboard Grafici PDF/PNG + ZIP)
```python
import glob, os, shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

RESULTS_DIR = '/kaggle/working/badge_results'
FIGS_DIR = os.path.join(RESULTS_DIR, 'figures')
os.makedirs(FIGS_DIR, exist_ok=True)

csv_files = sorted(glob.glob(os.path.join(RESULTS_DIR, '*_rep*', 'metrics.csv')))
assert len(csv_files) > 0, "Nessun metrics.csv trovato!"
df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
df.to_csv(os.path.join(RESULTS_DIR, 'all_badge_metrics.csv'), index=False)

trapz_fn = getattr(np, 'trapezoid', getattr(np, 'trapz', None))

# 1. Tabella riassuntiva per configurazione (media +/- std sulle repliche)
rep_summaries = []
for (tag, rep), g in df.groupby(['tag', 'rep']):
    g = g.sort_values('n_labeled')
    x, y = g['n_labeled'].values, g['test_acc'].values
    aulc = float(trapz_fn(y, x) / (x[-1] - x[0])) if len(x) > 1 and x[-1] > x[0] else float(y[-1])
    gq = g[g['round'] > 0]
    rep_summaries.append({
        'tag': tag, 'data': g['data'].iloc[0], 'model': g['model'].iloc[0],
        'nQuery': int(g['nQuery'].iloc[0]), 'rep': rep,
        'final_acc': float(y[-1]), 'final_f1': float(g['f1_macro'].iloc[-1]),
        'final_loss': float(g['test_loss'].iloc[-1]), 'AULC': aulc,
        'avg_query_err': float(gq['query_error_rate'].mean()) if len(gq) else np.nan,
        'avg_class_balance': float(gq['batch_class_balance'].mean()) if len(gq) else np.nan,
        'avg_query_time_s': float(gq['query_time_s'].mean()) if len(gq) else 0.0,
        'total_train_time_s': float(g['train_time_s'].sum()),
    })

rep_df = pd.DataFrame(rep_summaries)
summary_df = rep_df.groupby(['tag', 'data', 'model', 'nQuery'], as_index=False).agg(
    reps=('rep', 'count'),
    final_acc_mean=('final_acc', 'mean'), final_acc_std=('final_acc', 'std'),
    final_f1_mean=('final_f1', 'mean'), final_f1_std=('final_f1', 'std'),
    final_loss_mean=('final_loss', 'mean'),
    AULC_mean=('AULC', 'mean'), AULC_std=('AULC', 'std'),
    query_err_mean=('avg_query_err', 'mean'),
    class_balance_mean=('avg_class_balance', 'mean'),
    avg_query_time_s=('avg_query_time_s', 'mean'),
    avg_total_train_s=('total_train_time_s', 'mean'),
).fillna(0.0)

summary_df.to_csv(os.path.join(RESULTS_DIR, 'summary_badge.csv'), index=False)
print("=== RIEPILOGO METRICHE BADGE ===")
print(summary_df.to_string(index=False))

def plot_band(ax, data_df, col, ylabel, title):
    for tag, gt in data_df.groupby('tag'):
        s = gt.groupby('n_labeled')[col].agg(['mean', 'std', 'count']).reset_index()
        se = s['std'].fillna(0.0) / np.sqrt(s['count'])
        ax.plot(s['n_labeled'], s['mean'], marker='o', markersize=4, linewidth=2, label=tag)
        ax.fill_between(s['n_labeled'], s['mean'] - se, s['mean'] + se, alpha=0.2)
    ax.set_title(title)
    ax.set_xlabel('# Etichette acquisite')
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend()

# 2. Dashboard 1: Performance predittive & tempi di query
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
plot_band(axes[0, 0], df, 'test_acc', 'Test Accuracy', 'Learning Curve (Accuracy)')
plot_band(axes[0, 1], df, 'f1_macro', 'Macro F1-Score', 'Macro F1-Score sul Test Set')
plot_band(axes[1, 0], df, 'test_loss', 'Cross-Entropy Loss', 'Test Loss')
plot_band(axes[1, 1], df[df['round'] > 0], 'query_time_s', 'Secondi / round', 'Tempo di Query BADGE per Round')
plt.tight_layout()
fig.savefig(os.path.join(FIGS_DIR, '1_badge_performance.pdf'))
fig.savefig(os.path.join(FIGS_DIR, '1_badge_performance.png'), dpi=150)
plt.show()

# 3. Dashboard 2: Dinamica interna di BADGE (Gradienti, Incertezza, Diversità)
df_q = df[df['round'] > 0]
if len(df_q) > 0:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for tag, gt in df_q.groupby('tag'):
        s_sel = gt.groupby('n_labeled')['grad_norm_sel_mean'].mean().reset_index()
        s_pool = gt.groupby('n_labeled')['grad_norm_pool_mean'].mean().reset_index()
        line, = axes[0, 0].plot(s_sel['n_labeled'], s_sel['grad_norm_sel_mean'], marker='o', linewidth=2, label=f'{tag} (batch scelto)')
        axes[0, 0].plot(s_pool['n_labeled'], s_pool['grad_norm_pool_mean'], linestyle='--', color=line.get_color(), alpha=0.7, label=f'{tag} (media pool)')
    axes[0, 0].set_title('Norma Gradient Embeddings (Batch scelto vs Pool)')
    axes[0, 0].set_xlabel('# Etichette acquisite')
    axes[0, 0].set_ylabel('Norma L2 media ||g_x||')
    axes[0, 0].grid(True, linestyle='--', alpha=0.5)
    axes[0, 0].legend()

    plot_band(axes[0, 1], df_q, 'entropy_sel_mean', 'Entropia di Shannon', 'Incertezza (Entropia) dei Punti Scelti')
    plot_band(axes[1, 0], df_q, 'query_error_rate', 'Frazione errata pre-retrain', 'Query Error Rate sul Batch Scelto')
    plot_band(axes[1, 1], df_q, 'batch_class_balance', 'Entropia classi [0, 1]', 'Diversità Classi Reali nel Batch Scelto')
    plt.tight_layout()
    fig.savefig(os.path.join(FIGS_DIR, '2_badge_internal_metrics.pdf'))
    fig.savefig(os.path.join(FIGS_DIR, '2_badge_internal_metrics.png'), dpi=150)
    plt.show()

# 4. Confusion Matrix media finale per configurazione
tags = sorted(df['tag'].unique())
fig, axes = plt.subplots(1, len(tags), figsize=(6 * len(tags), 5), squeeze=False)
for idx_t, tag in enumerate(tags):
    cm_files = sorted(glob.glob(os.path.join(RESULTS_DIR, f'{tag}_rep*', 'confusion_matrix.npy')))
    if cm_files:
        cm_avg = np.mean([np.load(f) for f in cm_files], axis=0)
        sns.heatmap(cm_avg, annot=True, fmt='.0f', cmap='Blues', ax=axes[0, idx_t], cbar=False)
        axes[0, idx_t].set_title(f'Confusion Matrix Finale ({tag})')
        axes[0, idx_t].set_xlabel('Classe Predetta')
        axes[0, idx_t].set_ylabel('Classe Reale')
plt.tight_layout()
fig.savefig(os.path.join(FIGS_DIR, '3_badge_confusion_matrices.pdf'))
fig.savefig(os.path.join(FIGS_DIR, '3_badge_confusion_matrices.png'), dpi=150)
plt.show()

zip_path = shutil.make_archive('/kaggle/working/badge_results_all', 'zip', RESULTS_DIR)
print("\nArchivio pronto da scaricare:", zip_path)
```