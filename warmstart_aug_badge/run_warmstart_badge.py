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
import os
import sys
import time

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
from sklearn.metrics import confusion_matrix
import torch

from badge_common.data_models import (
    build_model,
    default_data_path,
    default_out_root,
    evaluate_logits,
    init_labeled_mask,
    load_vision_dataset,
    save_run_config,
    set_coupled_seed,
    validate_data_model,
)
from warmstart_aug_badge import WarmColdBadgeSampling

_DEFAULT_DATA_PATH = default_data_path()
_DEFAULT_OUT_ROOT = default_out_root('warmstart_results')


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
    validate_data_model(opts.data, opts.model)

    mode_str = 'Cold' if opts.train_mode == 'cold' else 'Warm'
    aug_str = 'Aug' if opts.aug == 1 else 'NoAug'
    tag = opts.tag if opts.tag else f"BADGE_{mode_str}_{aug_str}"

    out_dir = opts.out_dir if opts.out_dir else os.path.join(
        opts.out_root, f"{opts.data}_{opts.model}_q{opts.nQuery}_{tag}_rep{opts.rep}"
    )
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(opts.path, exist_ok=True)

    effective_seed = set_coupled_seed(opts.rep, opts.seed)
    save_run_config(out_dir, opts, effective_seed, tag)

    ds = load_vision_dataset(opts.data, opts.path, aug=opts.aug, num_workers=opts.num_workers)
    args = ds['strategy_args']
    args['lr'] = opts.lr
    args['modelType'] = opts.model

    net = build_model(opts.model, ds['in_dim'], ds['n_classes'], n_emb=opts.nEmb)
    idxs_lb = init_labeled_mask(len(ds['Y_train']), opts.nStart)

    strategy = WarmColdBadgeSampling(
        ds['X_train'], ds['Y_train'], idxs_lb, net, ds['train_handler'], args,
        X_eval_tensor=ds['X_tr_eval'], train_mode=opts.train_mode,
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

    empty_q_stats = {
        'grad_norm_sel_mean': np.nan, 'grad_norm_pool_mean': np.nan, 'uncertainty_gain_ratio': np.nan,
        'entropy_sel_mean': np.nan, 'entropy_pool_mean': np.nan,
        'conf_sel_mean': np.nan, 'conf_pool_mean': np.nan,
        'query_error_rate': np.nan, 'mean_pairwise_cosine_dist': np.nan, 'max_neighbor_cosine_sim': np.nan,
        'batch_unique_classes': np.nan, 'batch_class_balance': np.nan, 'kmeanspp_d2_sum': np.nan,
    }

    def eval_test():
        logits = strategy.predict_logits_tensor(ds['X_te_eval'], ds['Y_test'])
        return evaluate_logits(logits, ds['Y_test'], ds['n_classes'])

    def make_row(rd, tr_acc, tr_loss, ev, ep, cum_ep, tr_time, cum_tr_time, q_time, q_stats):
        row = {
            'tag': tag, 'train_mode': opts.train_mode, 'aug': opts.aug,
            'data': opts.data, 'model': opts.model,
            'nStart': opts.nStart, 'nQuery': opts.nQuery, 'nEmb': opts.nEmb,
            'lr': opts.lr, 'warm_lr_factor': opts.warm_lr_factor, 'rep': opts.rep, 'seed': effective_seed,
            'round': rd, 'n_labeled': int(idxs_lb.sum()), 'n_unlabeled': int((~idxs_lb).sum()),
            'train_acc': round(tr_acc, 5), 'train_loss': round(tr_loss, 5),
            'test_acc': ev['acc'], 'test_loss': ev['loss'], 'gen_gap': round(tr_acc - ev['acc'], 5),
            'precision_macro': ev['precision_macro'], 'recall_macro': ev['recall_macro'], 'f1_macro': ev['f1_macro'],
            'train_epochs': ep, 'cum_train_epochs': cum_ep,
            'train_time_s': round(tr_time, 3), 'cum_train_time_s': round(cum_tr_time, 3),
            'query_time_s': round(q_time, 3),
        }
        row.update(q_stats)
        return row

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

        ev = eval_test()
        print(
            f"{int(idxs_lb.sum())}\ttesting accuracy {ev['acc']:.4f}\tf1 {ev['f1_macro']:.4f}"
            f"\tte_loss {ev['loss']:.4f}\tep {ep}\ttr_time {tr_time:.2f}s",
            flush=True,
        )
        writer.writerow(make_row(0, tr_acc, tr_loss, ev, ep, cum_epochs, tr_time, cum_train_time, 0.0, empty_q_stats))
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

            ev = eval_test()
            print(
                f"{int(idxs_lb.sum())}\ttesting accuracy {ev['acc']:.4f}\tf1 {ev['f1_macro']:.4f}"
                f"\tte_loss {ev['loss']:.4f}\tep {ep}\ttr_time {tr_time:.2f}s\tq_time {q_time:.2f}s",
                flush=True,
            )
            writer.writerow(make_row(rd, tr_acc, tr_loss, ev, ep, cum_epochs, tr_time, cum_train_time, q_time, q_stats))
            cf.flush()

            if int((~strategy.idxs_lb).sum()) < opts.nQuery:
                break
            if opts.rounds > 0 and rd >= opts.rounds:
                break

    np.save(os.path.join(out_dir, 'confusion_matrix.npy'), confusion_matrix(ev['y_true'], ev['preds']))


if __name__ == '__main__':
    main()
