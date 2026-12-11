"""
Entry-point CLI standalone per confrontare BADGE Base (distanza euclidea)
e la variante Weighted Cosine BADGE (alpha-BADGE) senza modificare alcun file
originale della repository.

Percorsi di default ottimizzati per Kaggle (/kaggle/working/prog_ML):
- Dataset scaricati in /tmp/badge_data (o ./data in locale)
- Risultati salvati in /kaggle/working/cosine_results (o ./cosine_results in locale)

Esempi:
  python cosine_badge/run_cosine_experiment.py --variant euclidean --data FashionMNIST --model mlp --nQuery 100 --nEnd 2100 --rep 1
  python cosine_badge/run_cosine_experiment.py --variant cosine --alpha 2.0 --data FashionMNIST --model mlp --nQuery 100 --nEnd 2100 --rep 1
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
from cosine_badge import CosineBadgeSampling, EuclideanBadgeInstrumented

_DEFAULT_DATA_PATH = default_data_path()
_DEFAULT_OUT_ROOT = default_out_root('cosine_results')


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
    validate_data_model(opts.data, opts.model)

    if opts.tag:
        tag = opts.tag
    elif opts.variant == 'euclidean':
        tag = 'BADGE_Euclidean'
    else:
        tag = f"Cosine_a{opts.alpha:g}"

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

    if opts.variant == 'euclidean':
        strategy = EuclideanBadgeInstrumented(
            ds['X_train'], ds['Y_train'], idxs_lb, net, ds['train_handler'], args,
            X_eval_tensor=ds['X_tr_eval'],
        )
        alpha_val = np.nan
    else:
        strategy = CosineBadgeSampling(
            ds['X_train'], ds['Y_train'], idxs_lb, net, ds['train_handler'], args,
            alpha=opts.alpha, first_center=opts.first_center, X_eval_tensor=ds['X_tr_eval'],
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

    empty_q_stats = {
        'grad_norm_sel_mean': np.nan, 'grad_norm_pool_mean': np.nan, 'uncertainty_gain_ratio': np.nan,
        'entropy_sel_mean': np.nan, 'entropy_pool_mean': np.nan,
        'conf_sel_mean': np.nan, 'conf_pool_mean': np.nan,
        'query_error_rate': np.nan,
        'mean_pairwise_cosine_dist': np.nan, 'max_neighbor_cosine_sim': np.nan, 'frac_collinear_gt09': np.nan,
        'batch_unique_classes': np.nan, 'batch_class_balance': np.nan, 'potential_sum': np.nan,
    }

    def eval_test():
        logits = strategy.predict_logits_tensor(ds['X_te_eval'], ds['Y_test'])
        return evaluate_logits(logits, ds['Y_test'], ds['n_classes'])

    def make_row(rd, ev, epochs, tr_time, q_time, q_stats):
        row = {
            'tag': tag, 'variant': opts.variant, 'alpha': alpha_val, 'first_center': opts.first_center,
            'data': opts.data, 'model': opts.model,
            'nStart': opts.nStart, 'nQuery': opts.nQuery, 'nEmb': opts.nEmb,
            'lr': opts.lr, 'aug': opts.aug, 'rep': opts.rep, 'seed': effective_seed,
            'round': rd, 'n_labeled': int(idxs_lb.sum()), 'n_unlabeled': int((~idxs_lb).sum()),
            'test_acc': ev['acc'], 'test_loss': ev['loss'],
            'precision_macro': ev['precision_macro'], 'recall_macro': ev['recall_macro'], 'f1_macro': ev['f1_macro'],
            'train_epochs': epochs, 'train_time_s': round(tr_time, 3), 'query_time_s': round(q_time, 3),
        }
        row.update(q_stats)
        return row

    csv_path = os.path.join(out_dir, 'metrics.csv')
    with open(csv_path, 'w', newline='') as cf:
        writer = csv.DictWriter(cf, fieldnames=fieldnames)
        writer.writeheader()

        # Round 0
        t0 = time.time()
        epochs, _, _ = strategy.train_round(
            round_idx=0, max_epochs=opts.max_epochs, patience=opts.patience, patience_min_acc=0.90,
        )
        tr_time = time.time() - t0
        ev = eval_test()
        print(
            f"{int(idxs_lb.sum())}\ttesting accuracy {ev['acc']:.4f}\tf1 {ev['f1_macro']:.4f}"
            f"\tloss {ev['loss']:.4f}\tepochs {epochs}",
            flush=True,
        )
        writer.writerow(make_row(0, ev, epochs, tr_time, 0.0, empty_q_stats))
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
            epochs, _, _ = strategy.train_round(
                round_idx=rd, max_epochs=opts.max_epochs, patience=opts.patience, patience_min_acc=0.90,
            )
            tr_time = time.time() - t0

            ev = eval_test()
            print(
                f"{int(idxs_lb.sum())}\ttesting accuracy {ev['acc']:.4f}\tf1 {ev['f1_macro']:.4f}"
                f"\tcos_dist {q_stats['mean_pairwise_cosine_dist']:.3f}"
                f"\tmax_sim {q_stats['max_neighbor_cosine_sim']:.3f}"
                f"\tu_gain {q_stats['uncertainty_gain_ratio']:.2f}x"
                f"\tq_time {q_time:.2f}s\ttr_time {tr_time:.2f}s",
                flush=True,
            )
            writer.writerow(make_row(rd, ev, epochs, tr_time, q_time, q_stats))
            cf.flush()

            if int((~strategy.idxs_lb).sum()) < opts.nQuery:
                break
            if opts.rounds > 0 and rd >= opts.rounds:
                break

    np.save(os.path.join(out_dir, 'confusion_matrix.npy'), confusion_matrix(ev['y_true'], ev['preds']))


if __name__ == '__main__':
    main()
