"""
Entry-point CLI standalone per lo studio sulla riduzione dimensionale del
gradient embedding g_x in R^{K * d} su CIFAR-100 (K = 100, d = 128 -> 12.800 dim):
  - exact     : BADGE Esatto (baseline fattorizzata O(m*(K+d)))
  - top_m     : Troncamento sparso alle top-m classi piu' probabili (--top_m 1|5|10)
  - pca       : Matrix-Free Randomized PCA su GPU (--proj_dim 64|256)
  - benchmark : Esegue il micro-benchmark isolato di tempi/RAM vs BADGE Naive 2020

Non modifica alcun file originale della repository (usa resnet.ResNet(..., num_classes=100)
e torchvision.datasets.CIFAR100).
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
)
from dimred_cifar100_badge import (
    ExactBadgeSampler,
    PCABadgeSampler,
    TopMBadgeSampler,
    run_scalability_benchmark,
)

_DEFAULT_DATA_PATH = default_data_path()
_DEFAULT_OUT_ROOT = default_out_root('dimred_results')


def build_parser():
    p = argparse.ArgumentParser(description='Riduzione dimensionale BADGE su CIFAR-100 (Exact vs Top-m vs PCA)')
    p.add_argument('--method', type=str, choices=['exact', 'top_m', 'pca', 'benchmark'], required=True)
    p.add_argument('--top_m', type=int, default=5, help='Numero classi mantenute per --method top_m')
    p.add_argument('--proj_dim', type=int, default=256, help='Dimensione proiettata p per --method pca')
    p.add_argument('--data', type=str, choices=['CIFAR100', 'CIFAR10'], default='CIFAR100')
    p.add_argument('--train_mode', type=str, choices=['cold', 'warm'], default='cold',
                   help="'cold' (retrain da zero) o 'warm' (fine-tuning ~2x piu' veloce)")
    p.add_argument('--aug', type=int, choices=[0, 1], default=1)
    p.add_argument('--path', type=str, default=_DEFAULT_DATA_PATH)
    p.add_argument('--out_root', type=str, default=_DEFAULT_OUT_ROOT)
    p.add_argument('--out_dir', type=str, default='')
    p.add_argument('--tag', type=str, default='')
    p.add_argument('--rep', type=int, default=1)
    p.add_argument('--seed', type=int, default=-1, help='-1 usa 1000+rep (Round 0 accoppiato tra metodi)')
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--warm_lr_factor', type=float, default=0.5)
    p.add_argument('--nStart', type=int, default=2000)
    p.add_argument('--nQuery', type=int, default=2000)
    p.add_argument('--nEnd', type=int, default=20000)
    p.add_argument('--rounds', type=int, default=0)
    p.add_argument('--max_epochs', type=int, default=100)
    p.add_argument('--min_epochs_warm', type=int, default=20)
    p.add_argument('--max_epochs_warm', type=int, default=50)
    p.add_argument('--patience', type=int, default=20)
    p.add_argument('--num_workers', type=int, default=0)
    return p


def main():
    opts = build_parser().parse_args()
    os.makedirs(opts.out_root, exist_ok=True)

    # Modalita' micro-benchmark isolato tempi/RAM (confronto col BADGE Naive Esplicito 2020)
    if opts.method == 'benchmark':
        n_cls = 100 if opts.data == 'CIFAR100' else 10
        print(f"=== Micro-Benchmark Scalabilita' ({opts.data}, K={n_cls}, d=128, nQuery={opts.nQuery}) ===", flush=True)
        rows = run_scalability_benchmark(
            n_unlabeled=50000 - opts.nStart,
            n_classes=n_cls,
            emb_dim=128,
            n_query=opts.nQuery,
            top_m_list=(1, 5, 10) if n_cls == 100 else (1, 2, 5),
            pca_dims=(64, 256),
        )
        bm_path = os.path.join(opts.out_root, 'benchmark_scalability.csv')
        with open(bm_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        for r in rows:
            print(
                f"  {r['method']:18s} | dim={r['effective_dim']:5d} | RAM={r['ram_embedding_mb']:7.1f} MB "
                f"| proj={r['prep_or_proj_time_s']:5.2f}s | km={r['kmeans_time_s']:6.2f}s "
                f"| tot={r['total_query_time_s']:6.2f}s | spearman={r['dist_corr_spearman']:.4f}",
                flush=True,
            )
        print("Benchmark salvato in:", bm_path, flush=True)
        return

    if opts.tag:
        tag = opts.tag
    elif opts.method == 'exact':
        tag = 'BADGE_Exact'
    elif opts.method == 'top_m':
        tag = f'BADGE_Top{opts.top_m}'
    else:
        tag = f'BADGE_PCA_{opts.proj_dim}'

    out_dir = opts.out_dir if opts.out_dir else os.path.join(
        opts.out_root, f"{opts.data}_resnet_q{opts.nQuery}_{tag}_rep{opts.rep}"
    )
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(opts.path, exist_ok=True)

    effective_seed = set_coupled_seed(opts.rep, opts.seed)
    save_run_config(out_dir, opts, effective_seed, tag)

    ds = load_vision_dataset(opts.data, opts.path, aug=opts.aug, num_workers=opts.num_workers)
    n_classes = ds['n_classes']
    args = ds['strategy_args']
    args['lr'] = opts.lr
    args['modelType'] = 'resnet'

    net = build_model('resnet', ds['in_dim'], n_classes)
    idxs_lb = init_labeled_mask(len(ds['Y_train']), opts.nStart)

    if opts.method == 'exact':
        strategy = ExactBadgeSampler(
            ds['X_train'], ds['Y_train'], idxs_lb, net, ds['train_handler'], args,
            X_eval_tensor=ds['X_tr_eval'], train_mode=opts.train_mode,
        )
        param_val = n_classes
    elif opts.method == 'top_m':
        strategy = TopMBadgeSampler(
            ds['X_train'], ds['Y_train'], idxs_lb, net, ds['train_handler'], args,
            top_m=opts.top_m, X_eval_tensor=ds['X_tr_eval'], train_mode=opts.train_mode,
        )
        param_val = opts.top_m
    else:
        strategy = PCABadgeSampler(
            ds['X_train'], ds['Y_train'], idxs_lb, net, ds['train_handler'], args,
            proj_dim=opts.proj_dim, X_eval_tensor=ds['X_tr_eval'], train_mode=opts.train_mode,
        )
        param_val = opts.proj_dim

    num_round = int((opts.nEnd - opts.nStart) / opts.nQuery)
    print(
        f"=== {tag} | data={opts.data} (K={n_classes}) mode={opts.train_mode} aug={opts.aug} "
        f"nQuery={opts.nQuery} rep={opts.rep} device={strategy.device} ===",
        flush=True,
    )

    fieldnames = [
        'tag', 'method', 'param_val', 'data', 'n_classes', 'train_mode', 'aug',
        'nStart', 'nQuery', 'lr', 'rep', 'seed',
        'round', 'n_labeled', 'n_unlabeled',
        'train_acc', 'train_loss', 'top1_acc', 'top5_acc', 'test_loss',
        'precision_macro', 'recall_macro', 'f1_macro',
        'train_epochs', 'train_time_s', 'query_time_s',
        'effective_dim', 'embed_time_s', 'proj_time_s', 'kmeans_time_s',
        'dist_corr_spearman', 'dist_rel_error', 'pca_explained_var_ratio',
        'grad_norm_sel_mean', 'grad_norm_pool_mean', 'uncertainty_gain_ratio',
        'conf_sel_mean', 'entropy_sel_mean', 'query_error_rate',
        'batch_unique_classes', 'batch_class_coverage_pct', 'batch_class_balance', 'potential_sum',
    ]

    empty_q = {
        'effective_dim': np.nan, 'embed_time_s': 0.0, 'proj_time_s': 0.0, 'kmeans_time_s': 0.0,
        'dist_corr_spearman': np.nan, 'dist_rel_error': np.nan, 'pca_explained_var_ratio': np.nan,
        'grad_norm_sel_mean': np.nan, 'grad_norm_pool_mean': np.nan, 'uncertainty_gain_ratio': np.nan,
        'conf_sel_mean': np.nan, 'entropy_sel_mean': np.nan, 'query_error_rate': np.nan,
        'batch_unique_classes': np.nan, 'batch_class_coverage_pct': np.nan, 'batch_class_balance': np.nan,
        'potential_sum': np.nan,
    }

    def eval_test():
        logits = strategy.predict_logits_tensor(ds['X_te_eval'], ds['Y_test'])
        return evaluate_logits(logits, ds['Y_test'], n_classes, include_top5=True)

    def make_row(rd, tr_acc, tr_loss, ev, ep, tr_time, q_time, q_stats):
        row = {
            'tag': tag, 'method': opts.method, 'param_val': param_val,
            'data': opts.data, 'n_classes': n_classes, 'train_mode': opts.train_mode, 'aug': opts.aug,
            'nStart': opts.nStart, 'nQuery': opts.nQuery, 'lr': opts.lr, 'rep': opts.rep, 'seed': effective_seed,
            'round': rd, 'n_labeled': int(idxs_lb.sum()), 'n_unlabeled': int((~idxs_lb).sum()),
            'train_acc': round(tr_acc, 5), 'train_loss': round(tr_loss, 5),
            'top1_acc': ev['acc'], 'top5_acc': ev['top5'], 'test_loss': ev['loss'],
            'precision_macro': ev['precision_macro'], 'recall_macro': ev['recall_macro'], 'f1_macro': ev['f1_macro'],
            'train_epochs': ep, 'train_time_s': round(tr_time, 3), 'query_time_s': round(q_time, 3),
        }
        row.update(q_stats)
        return row

    pca_spectra = []
    csv_path = os.path.join(out_dir, 'metrics.csv')

    with open(csv_path, 'w', newline='') as cf:
        writer = csv.DictWriter(cf, fieldnames=fieldnames)
        writer.writeheader()

        # Round 0
        t0 = time.time()
        ep, tr_acc, tr_loss = strategy.train_round(
            round_idx=0,
            max_epochs=opts.max_epochs,
            min_epochs_warm=opts.min_epochs_warm,
            max_epochs_warm=opts.max_epochs_warm,
            patience=opts.patience,
            warm_lr_factor=opts.warm_lr_factor,
        )
        tr_time = time.time() - t0
        ev = eval_test()
        print(
            f"{int(idxs_lb.sum())}\ttesting accuracy {ev['acc']:.4f}\ttop5 {ev['top5']:.4f}"
            f"\tf1 {ev['f1_macro']:.4f}\tep {ep}\ttr_time {tr_time:.1f}s",
            flush=True,
        )
        writer.writerow(make_row(0, tr_acc, tr_loss, ev, ep, tr_time, 0.0, empty_q))
        cf.flush()

        for rd in range(1, num_round + 1):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

            tq = time.time()
            q_idxs = strategy.query(opts.nQuery)
            q_time = time.time() - tq
            q_stats = strategy.last_query_stats
            if strategy.last_pca_spectrum is not None:
                pca_spectra.append(strategy.last_pca_spectrum)

            idxs_lb[q_idxs] = True
            strategy.update(idxs_lb)

            t0 = time.time()
            ep, tr_acc, tr_loss = strategy.train_round(
                round_idx=rd,
                max_epochs=opts.max_epochs,
                min_epochs_warm=opts.min_epochs_warm,
                max_epochs_warm=opts.max_epochs_warm,
                patience=opts.patience,
                warm_lr_factor=opts.warm_lr_factor,
            )
            tr_time = time.time() - t0
            ev = eval_test()
            print(
                f"{int(idxs_lb.sum())}\ttesting accuracy {ev['acc']:.4f}\ttop5 {ev['top5']:.4f}\tf1 {ev['f1_macro']:.4f}"
                f"\tcls={q_stats['batch_unique_classes']}/{n_classes}"
                f"\tspearman={q_stats['dist_corr_spearman']:.3f}"
                f"\tq_time={q_time:.2f}s\ttr_time={tr_time:.1f}s",
                flush=True,
            )
            writer.writerow(make_row(rd, tr_acc, tr_loss, ev, ep, tr_time, q_time, q_stats))
            cf.flush()

            if int((~strategy.idxs_lb).sum()) < opts.nQuery:
                break
            if opts.rounds > 0 and rd >= opts.rounds:
                break

    if pca_spectra:
        min_len = min(len(s) for s in pca_spectra)
        arr = np.stack([s[:min_len] for s in pca_spectra], axis=0)
        np.save(os.path.join(out_dir, 'variance_spectrum.npy'), arr)


if __name__ == '__main__':
    main()
