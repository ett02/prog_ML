"""
Entry-point CLI standalone per confrontare BADGE Base (distanza euclidea)
e la variante Weighted Cosine BADGE (alpha-BADGE) senza modificare alcun file
originale della repository.

Percorsi di default ottimizzati per Kaggle (/kaggle/working/prog_ML):
- Dataset scaricati in /kaggle/working/data (o ./data in locale)
- Risultati salvati in /kaggle/working/cosine_results (o ./cosine_results in locale)

Esempi:
  python cosine_badge/run_cosine_experiment.py --variant euclidean --data FashionMNIST --model mlp --nQuery 100 --nEnd 2100 --rep 1
  python cosine_badge/run_cosine_experiment.py --variant cosine --alpha 2.0 --data FashionMNIST --model mlp --nQuery 100 --nEnd 2100 --rep 1
"""

import argparse
import csv
import gc
import json
import os
import sys
import time

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
from PIL import Image
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision import transforms

from cosine_badge import CosineBadgeSampling, EuclideanBadgeInstrumented
from dataset import get_dataset, get_handler
import resnet
import vgg

_ON_KAGGLE = os.path.exists('/kaggle/working')
_DEFAULT_DATA_PATH = '/tmp/badge_data' if _ON_KAGGLE else 'data'
_DEFAULT_OUT_ROOT = '/kaggle/working/cosine_results' if _ON_KAGGLE else 'cosine_results'


class _FastTensorHandler(Dataset):
    """Dataset veloce in memoria su tensori già normalizzati (evita PIL a ogni epoca)."""

    def __init__(self, X, Y, transform=None):
        self.X = X
        self.Y = Y

    def __getitem__(self, index):
        return self.X[index], self.Y[index], index

    def __len__(self):
        return len(self.X)


def _precompute_tensors(X, Y, raw_handler, transform):
    ds = raw_handler(X, Y, transform=transform)
    xs = [ds[i][0] for i in range(len(ds))]
    return torch.stack(xs, dim=0)


class _SafeGrayscaleHandler(Dataset):
    """Wrapper non invasivo per FashionMNIST (evita il bug x.numpy() di DataHandler1)."""

    def __init__(self, X, Y, transform=None):
        self.X = X
        self.Y = Y
        self.transform = transform

    def __getitem__(self, index):
        x, y = self.X[index], self.Y[index]
        if self.transform is not None:
            arr = x if isinstance(x, np.ndarray) else x.numpy()
            x = Image.fromarray(arr, mode='L')
            x = self.transform(x)
        return x, y, index

    def __len__(self):
        return len(self.X)


def build_parser():
    p = argparse.ArgumentParser(description='Esperimenti BADGE Euclideo vs Weighted Cosine BADGE')
    p.add_argument('--variant', type=str, choices=['euclidean', 'cosine'], required=True,
                   help="Variante da eseguire: 'euclidean' (BADGE base) o 'cosine' (alpha-BADGE)")
    p.add_argument('--alpha', type=float, default=2.0,
                   help="Esponente alpha >= 0 su ||g_x||_2 per --variant cosine")
    p.add_argument('--first_center', type=str, choices=['prob', 'argmax'], default='prob',
                   help="Scelta del 1° centro per --variant cosine ('prob' o 'argmax')")
    p.add_argument('--data', type=str, choices=['MNIST', 'FashionMNIST', 'SVHN', 'CIFAR10'], default='FashionMNIST')
    p.add_argument('--model', type=str, choices=['mlp', 'resnet', 'vgg', 'lin'], default='mlp')
    p.add_argument('--path', type=str, default=_DEFAULT_DATA_PATH, help='Cartella dataset torchvision')
    p.add_argument('--out_root', type=str, default=_DEFAULT_OUT_ROOT, help='Cartella radice risultati')
    p.add_argument('--out_dir', type=str, default='', help='Cartella specifica output (opzionale)')
    p.add_argument('--tag', type=str, default='', help='Etichetta configurazione nei grafici (opzionale)')
    p.add_argument('--rep', type=int, default=1, help='Indice replica (1, 2, ...)')
    p.add_argument('--seed', type=int, default=-1,
                   help='Seed iniziale (-1 usa 1000+rep per accoppiare il Round 0 tra varianti; 0 disabilita)')
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--nStart', type=int, default=100)
    p.add_argument('--nQuery', type=int, default=100)
    p.add_argument('--nEnd', type=int, default=2100)
    p.add_argument('--nEmb', type=int, default=128)
    p.add_argument('--rounds', type=int, default=0)
    p.add_argument('--aug', type=int, default=0)
    p.add_argument('--num_workers', type=int, default=0)
    p.add_argument('--max_epochs', type=int, default=300)
    p.add_argument('--patience', type=int, default=50,
                   help='Early stopping se train acc >= 0.90 e non migliora per N epoche (0 disabilita)')
    return p


def main():
    opts = build_parser().parse_args()

    if opts.data in ('MNIST', 'FashionMNIST') and opts.model in ('resnet', 'vgg'):
        raise ValueError(f"{opts.data} (1x28x28) richiede --model mlp o lin (resnet/vgg sono per RGB 3x32x32).")

    # Tag leggibile automatico
    if opts.tag:
        tag = opts.tag
    elif opts.variant == 'euclidean':
        tag = 'BADGE_Euclidean'
    else:
        a_str = f"{opts.alpha:g}"
        tag = f"Cosine_a{a_str}"

    out_dir = opts.out_dir if opts.out_dir else os.path.join(
        opts.out_root, f"{opts.data}_{opts.model}_q{opts.nQuery}_{tag}_rep{opts.rep}"
    )
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(opts.path, exist_ok=True)

    # Seed accoppiato per replica: tutte le varianti con stesso rep partono dagli stessi nStart campioni
    effective_seed = (1000 + opts.rep) if opts.seed < 0 else opts.seed
    if effective_seed > 0:
        np.random.seed(effective_seed)
        torch.manual_seed(effective_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(effective_seed)

    with open(os.path.join(out_dir, 'config.json'), 'w') as jf:
        cfg_dump = vars(opts).copy()
        cfg_dump['effective_seed'] = effective_seed
        cfg_dump['resolved_tag'] = tag
        json.dump(cfg_dump, jf, indent=2)

    nw = opts.num_workers
    args_pool = {
        'MNIST': {
            'transform': transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]),
            'loader_tr_args': {'batch_size': 64, 'num_workers': nw},
            'loader_te_args': {'batch_size': 1000, 'num_workers': nw},
        },
        'FashionMNIST': {
            'transform': transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]),
            'loader_tr_args': {'batch_size': 64, 'num_workers': nw},
            'loader_te_args': {'batch_size': 1000, 'num_workers': nw},
        },
        'SVHN': {
            'transform': transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)),
            ]),
            'loader_tr_args': {'batch_size': 64, 'num_workers': nw},
            'loader_te_args': {'batch_size': 1000, 'num_workers': nw},
        },
        'CIFAR10': {
            'transform': transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
            ]),
            'loader_tr_args': {'batch_size': 128, 'num_workers': nw},
            'loader_te_args': {'batch_size': 1000, 'num_workers': nw},
            'transformTest': transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
            ]),
        },
    }
    for k in ('MNIST', 'FashionMNIST', 'SVHN'):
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

    raw_handler = _SafeGrayscaleHandler if opts.data == 'FashionMNIST' else get_handler(opts.data)
    n_classes = int(len(np.unique(Y_tr.numpy())))
    dim = np.shape(X_tr)[1:]

    # Se non c'è data augmentation casuale, pre-normalizza i tensori una sola volta (~15x più veloce)
    if opts.aug == 0:
        X_tr = _precompute_tensors(X_tr, Y_tr, raw_handler, args['transformTest'])
        X_te = _precompute_tensors(X_te, Y_te, raw_handler, args['transformTest'])
        handler = _FastTensorHandler
    else:
        handler = raw_handler

    class LinMod(nn.Module):
        def __init__(self, in_dim):
            super().__init__()
            self.dim = int(np.prod(in_dim))
            self.lm = nn.Linear(self.dim, n_classes)

        def forward(self, x):
            x = x.view(-1, self.dim)
            return self.lm(x), x

        def get_embedding_dim(self):
            return self.dim

    class MlpMod(nn.Module):
        def __init__(self, in_dim, emb_size=128):
            super().__init__()
            self.embSize = emb_size
            self.dim = int(np.prod(in_dim))
            self.lm1 = nn.Linear(self.dim, emb_size)
            self.linear = nn.Linear(emb_size, n_classes, bias=False)

        def forward(self, x):
            x = x.view(-1, self.dim)
            emb = F.relu(self.lm1(x))
            return self.linear(emb), emb

        def get_embedding_dim(self):
            return self.embSize

    if opts.model == 'mlp':
        net = MlpMod(dim, emb_size=opts.nEmb)
    elif opts.model == 'resnet':
        net = resnet.ResNet18()
    elif opts.model == 'vgg':
        net = vgg.VGG('VGG16')
    else:
        net = LinMod(dim)

    n_pool = len(Y_tr)
    idxs_lb = np.zeros(n_pool, dtype=bool)
    idxs_tmp = np.arange(n_pool)
    np.random.shuffle(idxs_tmp)
    idxs_lb[idxs_tmp[:opts.nStart]] = True

    if opts.variant == 'euclidean':
        strategy = EuclideanBadgeInstrumented(X_tr, Y_tr, idxs_lb, net, handler, args)
        alpha_val = np.nan
    else:
        strategy = CosineBadgeSampling(
            X_tr, Y_tr, idxs_lb, net, handler, args,
            alpha=opts.alpha, first_center=opts.first_center,
        )
        alpha_val = float(opts.alpha)

    num_round = int((opts.nEnd - opts.nStart) / opts.nQuery)
    print(f"=== {tag} | data={opts.data} model={opts.model} nQuery={opts.nQuery} rep={opts.rep} device={strategy.device} ===", flush=True)

    fieldnames = [
        'tag', 'variant', 'alpha', 'first_center',
        'data', 'model', 'nStart', 'nQuery', 'nEmb', 'lr', 'aug', 'rep', 'seed',
        'round', 'n_labeled', 'n_unlabeled',
        'test_acc', 'test_loss', 'precision_macro', 'recall_macro', 'f1_macro',
        'train_epochs', 'train_time_s', 'query_time_s',
        'grad_norm_sel_mean', 'grad_norm_pool_mean', 'uncertainty_gain_ratio',
        'entropy_sel_mean', 'entropy_pool_mean',
        'conf_sel_mean', 'conf_pool_mean',
        'query_error_rate',
        'mean_pairwise_cosine_dist', 'max_neighbor_cosine_sim', 'frac_collinear_gt09',
        'batch_unique_classes', 'batch_class_balance', 'potential_sum',
    ]

    def evaluate_test():
        logits = strategy.predict_prob(X_te, Y_te, exp=False)
        loss_val = float(F.cross_entropy(logits, Y_te.long()).item())
        preds = logits.argmax(dim=1).numpy()
        y_true = Y_te.numpy()
        acc_val = float((preds == y_true).mean())
        prec, rec, f1, _ = precision_recall_fscore_support(y_true, preds, average='macro', zero_division=0)
        return acc_val, loss_val, float(prec), float(rec), float(f1), y_true, preds

    csv_path = os.path.join(out_dir, 'metrics.csv')
    empty_q_stats = {
        'grad_norm_sel_mean': np.nan, 'grad_norm_pool_mean': np.nan, 'uncertainty_gain_ratio': np.nan,
        'entropy_sel_mean': np.nan, 'entropy_pool_mean': np.nan,
        'conf_sel_mean': np.nan, 'conf_pool_mean': np.nan,
        'query_error_rate': np.nan,
        'mean_pairwise_cosine_dist': np.nan, 'max_neighbor_cosine_sim': np.nan, 'frac_collinear_gt09': np.nan,
        'batch_unique_classes': np.nan, 'batch_class_balance': np.nan, 'potential_sum': np.nan,
    }

    with open(csv_path, 'w', newline='') as cf:
        writer = csv.DictWriter(cf, fieldnames=fieldnames)
        writer.writeheader()

        # Round 0
        t0 = time.time()
        epochs = strategy.train(verbose=False, max_epochs=opts.max_epochs, patience=opts.patience)
        tr_time = time.time() - t0
        acc, loss, prec, rec, f1, y_true, preds = evaluate_test()
        print(f"{int(idxs_lb.sum())}\ttesting accuracy {acc:.4f}\tf1 {f1:.4f}\tloss {loss:.4f}\tepochs {epochs}", flush=True)

        row0 = {
            'tag': tag, 'variant': opts.variant, 'alpha': alpha_val, 'first_center': opts.first_center,
            'data': opts.data, 'model': opts.model,
            'nStart': opts.nStart, 'nQuery': opts.nQuery, 'nEmb': opts.nEmb,
            'lr': opts.lr, 'aug': opts.aug, 'rep': opts.rep, 'seed': effective_seed,
            'round': 0, 'n_labeled': int(idxs_lb.sum()), 'n_unlabeled': int((~idxs_lb).sum()),
            'test_acc': acc, 'test_loss': loss,
            'precision_macro': prec, 'recall_macro': rec, 'f1_macro': f1,
            'train_epochs': epochs, 'train_time_s': round(tr_time, 3), 'query_time_s': 0.0,
        }
        row0.update(empty_q_stats)
        writer.writerow(row0)
        cf.flush()

        for rd in range(1, num_round + 1):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

            tq = time.time()
            q_idxs = strategy.query(opts.nQuery)
            q_time = time.time() - tq
            q_stats = strategy.last_query_stats

            idxs_lb[q_idxs] = True
            strategy.update(idxs_lb)

            t0 = time.time()
            epochs = strategy.train(verbose=False, max_epochs=opts.max_epochs, patience=opts.patience)
            tr_time = time.time() - t0

            acc, loss, prec, rec, f1, y_true, preds = evaluate_test()
            print(
                f"{int(idxs_lb.sum())}\ttesting accuracy {acc:.4f}\tf1 {f1:.4f}"
                f"\tcos_dist {q_stats['mean_pairwise_cosine_dist']:.3f}"
                f"\tmax_sim {q_stats['max_neighbor_cosine_sim']:.3f}"
                f"\tu_gain {q_stats['uncertainty_gain_ratio']:.2f}x"
                f"\tq_time {q_time:.2f}s\ttr_time {tr_time:.2f}s",
                flush=True,
            )

            row = {
                'tag': tag, 'variant': opts.variant, 'alpha': alpha_val, 'first_center': opts.first_center,
                'data': opts.data, 'model': opts.model,
                'nStart': opts.nStart, 'nQuery': opts.nQuery, 'nEmb': opts.nEmb,
                'lr': opts.lr, 'aug': opts.aug, 'rep': opts.rep, 'seed': effective_seed,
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

    np.save(os.path.join(out_dir, 'confusion_matrix.npy'), confusion_matrix(y_true, preds))


if __name__ == '__main__':
    main()
