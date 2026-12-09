"""
Entry-point CLI standalone per studiare l'effetto di Warm-Starting (fine-tuning)
e Data Augmentation (random crop + flip) su BADGE, confrontando la matrice 2x2:
  1. BADGE_Cold_NoAug  (versione base del paper: --train_mode cold --aug 0)
  2. BADGE_Warm_NoAug  (solo fine-tuning:        --train_mode warm --aug 0)
  3. BADGE_Cold_Aug    (solo data augmentation:  --train_mode cold --aug 1)
  4. BADGE_Warm_Aug    (applicativo completo:    --train_mode warm --aug 1)

Percorsi di default ottimizzati per Kaggle (/kaggle/working/prog_ML):
  - Dataset temporanei in /tmp/badge_data (o ./data in locale)
  - Risultati salvati in /kaggle/working/warmstart_results (o ./warmstart_results in locale)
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

from dataset import get_dataset, get_handler
import resnet
import vgg
from warmstart_aug_badge import WarmColdBadgeSampling

_ON_KAGGLE = os.path.exists('/kaggle/working')
_DEFAULT_DATA_PATH = '/tmp/badge_data' if _ON_KAGGLE else 'data'
_DEFAULT_OUT_ROOT = '/kaggle/working/warmstart_results' if _ON_KAGGLE else 'warmstart_results'


class _FastTrainTensorHandler(Dataset):
    """Dataset in memoria quando aug=0 (nessuna conversione PIL durante le epoche)."""

    def __init__(self, X, Y, transform=None):
        self.X = X
        self.Y = Y

    def __getitem__(self, index):
        return self.X[index], self.Y[index], index

    def __len__(self):
        return len(self.X)


class _SafeGrayscaleHandler(Dataset):
    """Handler sicuro per MNIST / FashionMNIST compatibile con ndarray e Tensor."""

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


def _precompute_eval_tensors(X, Y, raw_handler, eval_transform):
    ds = raw_handler(X, Y, transform=eval_transform)
    return torch.stack([ds[i][0] for i in range(len(ds))], dim=0)


def build_parser():
    p = argparse.ArgumentParser(description='Studio 2x2 Warm-Starting e Data Augmentation su BADGE')
    p.add_argument('--train_mode', type=str, choices=['cold', 'warm'], required=True,
                   help="'cold' (retrain da zero a ogni round) o 'warm' (fine-tuning dai pesi precedenti)")
    p.add_argument('--aug', type=int, choices=[0, 1], required=True,
                   help='0 = nessuna augmentation, 1 = RandomCrop + RandomHorizontalFlip')
    p.add_argument('--data', type=str, choices=['CIFAR10', 'SVHN', 'FashionMNIST', 'MNIST'], default='CIFAR10')
    p.add_argument('--model', type=str, choices=['resnet', 'vgg', 'mlp', 'lin'], default='resnet')
    p.add_argument('--path', type=str, default=_DEFAULT_DATA_PATH)
    p.add_argument('--out_root', type=str, default=_DEFAULT_OUT_ROOT)
    p.add_argument('--out_dir', type=str, default='')
    p.add_argument('--tag', type=str, default='')
    p.add_argument('--rep', type=int, default=1)
    p.add_argument('--seed', type=int, default=-1,
                   help='Seed iniziale (-1 usa 1000+rep per accoppiare il Round 0 tra i 4 regimi)')
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--warm_lr_factor', type=float, default=0.5,
                   help='Fattore moltiplicativo del LR nei round >= 1 in modalita warm (default 0.5)')
    p.add_argument('--nStart', type=int, default=1000)
    p.add_argument('--nQuery', type=int, default=1000)
    p.add_argument('--nEnd', type=int, default=10000)
    p.add_argument('--nEmb', type=int, default=128)
    p.add_argument('--rounds', type=int, default=0)
    p.add_argument('--max_epochs_cold', type=int, default=120)
    p.add_argument('--min_epochs_warm', type=int, default=20)
    p.add_argument('--max_epochs_warm', type=int, default=60)
    p.add_argument('--patience', type=int, default=25)
    p.add_argument('--num_workers', type=int, default=0)
    return p


def main():
    opts = build_parser().parse_args()

    if opts.data in ('MNIST', 'FashionMNIST') and opts.model in ('resnet', 'vgg'):
        raise ValueError(f"{opts.data} (1x28x28) richiede --model mlp o lin (resnet/vgg sono per RGB 3x32x32).")

    mode_str = 'Cold' if opts.train_mode == 'cold' else 'Warm'
    aug_str = 'Aug' if opts.aug == 1 else 'NoAug'
    tag = opts.tag if opts.tag else f"BADGE_{mode_str}_{aug_str}"

    out_dir = opts.out_dir if opts.out_dir else os.path.join(
        opts.out_root, f"{opts.data}_{opts.model}_q{opts.nQuery}_{tag}_rep{opts.rep}"
    )
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(opts.path, exist_ok=True)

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
    norm_stats = {
        'MNIST': ((0.1307,), (0.3081,), 28, 64),
        'FashionMNIST': ((0.1307,), (0.3081,), 28, 64),
        'SVHN': ((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970), 32, 64),
        'CIFAR10': ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616), 32, 128),
    }
    mean_v, std_v, img_sz, tr_bs = norm_stats[opts.data]

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean_v, std_v),
    ])
    transform_aug = transforms.Compose([
        transforms.RandomCrop(img_sz, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean_v, std_v),
    ])

    args = {
        'transform': transform_aug if opts.aug == 1 else transform_test,
        'transformTest': transform_test,
        'loader_tr_args': {'batch_size': tr_bs, 'num_workers': nw},
        'loader_te_args': {'batch_size': 1000, 'num_workers': 0},
        'lr': opts.lr,
        'modelType': opts.model,
    }

    X_tr_raw, Y_tr, X_te_raw, Y_te = get_dataset(opts.data, opts.path)
    if not isinstance(X_tr_raw[0], np.ndarray):
        X_tr_raw = X_tr_raw.numpy()
    if isinstance(X_te_raw, torch.Tensor):
        X_te_raw = X_te_raw.numpy()

    raw_handler = _SafeGrayscaleHandler if opts.data in ('MNIST', 'FashionMNIST') else get_handler(opts.data)
    n_classes = int(len(np.unique(Y_tr.numpy())))
    dim = np.shape(X_tr_raw)[1:]

    # Pre-calcola sempre i tensori normalizzati per test ed estrazione embedding BADGE (~20x più veloce)
    X_tr_eval = _precompute_eval_tensors(X_tr_raw, Y_tr, raw_handler, transform_test)
    X_te_eval = _precompute_eval_tensors(X_te_raw, Y_te, raw_handler, transform_test)

    if opts.aug == 0:
        X_train_input = X_tr_eval
        train_handler = _FastTrainTensorHandler
    else:
        X_train_input = X_tr_raw
        train_handler = raw_handler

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

    if opts.model == 'resnet':
        net = resnet.ResNet18()
    elif opts.model == 'vgg':
        net = vgg.VGG('VGG16')
    elif opts.model == 'mlp':
        net = MlpMod(dim, emb_size=opts.nEmb)
    else:
        net = LinMod(dim)

    n_pool = len(Y_tr)
    idxs_lb = np.zeros(n_pool, dtype=bool)
    idxs_tmp = np.arange(n_pool)
    np.random.shuffle(idxs_tmp)
    idxs_lb[idxs_tmp[:opts.nStart]] = True

    strategy = WarmColdBadgeSampling(
        X_train_input, Y_tr, idxs_lb, net, train_handler, args,
        X_eval_tensor=X_tr_eval, train_mode=opts.train_mode,
    )

    num_round = int((opts.nEnd - opts.nStart) / opts.nQuery)
    print(
        f"=== {tag} | data={opts.data} model={opts.model} mode={opts.train_mode} aug={opts.aug} "
        f"nQuery={opts.nQuery} rep={opts.rep} device={strategy.device} ===",
        flush=True,
    )

    fieldnames = [
        'tag', 'train_mode', 'aug', 'data', 'model',
        'nStart', 'nQuery', 'nEmb', 'lr', 'warm_lr_factor', 'rep', 'seed',
        'round', 'n_labeled', 'n_unlabeled',
        'train_acc', 'train_loss', 'test_acc', 'test_loss', 'gen_gap',
        'precision_macro', 'recall_macro', 'f1_macro',
        'train_epochs', 'cum_train_epochs', 'train_time_s', 'cum_train_time_s', 'query_time_s',
        'grad_norm_sel_mean', 'grad_norm_pool_mean', 'uncertainty_gain_ratio',
        'entropy_sel_mean', 'entropy_pool_mean',
        'conf_sel_mean', 'conf_pool_mean',
        'query_error_rate', 'mean_pairwise_cosine_dist', 'max_neighbor_cosine_sim',
        'batch_unique_classes', 'batch_class_balance', 'kmeanspp_d2_sum',
    ]

    def evaluate_test():
        logits = strategy.predict_logits_tensor(X_te_eval, Y_te)
        loss_val = float(F.cross_entropy(logits, Y_te.long()).item())
        preds = logits.argmax(dim=1).numpy()
        y_true = Y_te.numpy()
        acc_val = float((preds == y_true).mean())
        prec, rec, f1, _ = precision_recall_fscore_support(y_true, preds, average='macro', zero_division=0)
        return acc_val, loss_val, float(prec), float(rec), float(f1), y_true, preds

    empty_q_stats = {
        'grad_norm_sel_mean': np.nan, 'grad_norm_pool_mean': np.nan, 'uncertainty_gain_ratio': np.nan,
        'entropy_sel_mean': np.nan, 'entropy_pool_mean': np.nan,
        'conf_sel_mean': np.nan, 'conf_pool_mean': np.nan,
        'query_error_rate': np.nan, 'mean_pairwise_cosine_dist': np.nan, 'max_neighbor_cosine_sim': np.nan,
        'batch_unique_classes': np.nan, 'batch_class_balance': np.nan, 'kmeanspp_d2_sum': np.nan,
    }

    cum_epochs = 0
    cum_train_time = 0.0
    csv_path = os.path.join(out_dir, 'metrics.csv')

    with open(csv_path, 'w', newline='') as cf:
        writer = csv.DictWriter(cf, fieldnames=fieldnames)
        writer.writeheader()

        # Round 0
        t0 = time.time()
        ep, tr_acc, tr_loss = strategy.train_round(
            round_idx=0,
            max_epochs_cold=opts.max_epochs_cold,
            min_epochs_warm=opts.min_epochs_warm,
            max_epochs_warm=opts.max_epochs_warm,
            patience=opts.patience,
            warm_lr_factor=opts.warm_lr_factor,
        )
        tr_time = time.time() - t0
        cum_epochs += ep
        cum_train_time += tr_time

        te_acc, te_loss, prec, rec, f1, y_true, preds = evaluate_test()
        print(
            f"{int(idxs_lb.sum())}\ttesting accuracy {te_acc:.4f}\tf1 {f1:.4f}"
            f"\tte_loss {te_loss:.4f}\tep {ep}\ttr_time {tr_time:.2f}s",
            flush=True,
        )

        row0 = {
            'tag': tag, 'train_mode': opts.train_mode, 'aug': opts.aug,
            'data': opts.data, 'model': opts.model,
            'nStart': opts.nStart, 'nQuery': opts.nQuery, 'nEmb': opts.nEmb,
            'lr': opts.lr, 'warm_lr_factor': opts.warm_lr_factor, 'rep': opts.rep, 'seed': effective_seed,
            'round': 0, 'n_labeled': int(idxs_lb.sum()), 'n_unlabeled': int((~idxs_lb).sum()),
            'train_acc': round(tr_acc, 5), 'train_loss': round(tr_loss, 5),
            'test_acc': te_acc, 'test_loss': te_loss, 'gen_gap': round(tr_acc - te_acc, 5),
            'precision_macro': prec, 'recall_macro': rec, 'f1_macro': f1,
            'train_epochs': ep, 'cum_train_epochs': cum_epochs,
            'train_time_s': round(tr_time, 3), 'cum_train_time_s': round(cum_train_time, 3),
            'query_time_s': 0.0,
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
            ep, tr_acc, tr_loss = strategy.train_round(
                round_idx=rd,
                max_epochs_cold=opts.max_epochs_cold,
                min_epochs_warm=opts.min_epochs_warm,
                max_epochs_warm=opts.max_epochs_warm,
                patience=opts.patience,
                warm_lr_factor=opts.warm_lr_factor,
            )
            tr_time = time.time() - t0
            cum_epochs += ep
            cum_train_time += tr_time

            te_acc, te_loss, prec, rec, f1, y_true, preds = evaluate_test()
            print(
                f"{int(idxs_lb.sum())}\ttesting accuracy {te_acc:.4f}\tf1 {f1:.4f}"
                f"\tte_loss {te_loss:.4f}\tep {ep}\ttr_time {tr_time:.2f}s\tq_time {q_time:.2f}s",
                flush=True,
            )

            row = {
                'tag': tag, 'train_mode': opts.train_mode, 'aug': opts.aug,
                'data': opts.data, 'model': opts.model,
                'nStart': opts.nStart, 'nQuery': opts.nQuery, 'nEmb': opts.nEmb,
                'lr': opts.lr, 'warm_lr_factor': opts.warm_lr_factor, 'rep': opts.rep, 'seed': effective_seed,
                'round': rd, 'n_labeled': int(idxs_lb.sum()), 'n_unlabeled': int((~idxs_lb).sum()),
                'train_acc': round(tr_acc, 5), 'train_loss': round(tr_loss, 5),
                'test_acc': te_acc, 'test_loss': te_loss, 'gen_gap': round(tr_acc - te_acc, 5),
                'precision_macro': prec, 'recall_macro': rec, 'f1_macro': f1,
                'train_epochs': ep, 'cum_train_epochs': cum_epochs,
                'train_time_s': round(tr_time, 3), 'cum_train_time_s': round(cum_train_time, 3),
                'query_time_s': round(q_time, 3),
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
