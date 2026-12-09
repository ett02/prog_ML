"""
Script di analisi e generazione grafici per lo studio 2x2 su BADGE:
Warm-Starting (fine-tuning) e Data Augmentation (RandomCrop + Flip)
rispetto alla versione base del paper (BADGE_Cold_NoAug).

Produce:
  - all_metrics.csv, summary_table.csv, delta_vs_base_summary.csv
  - Grafico 1: Learning Curves 2x2 (Test Accuracy, Macro-F1, Test Loss)
  - Grafico 2: Guadagno/Differenza vs BADGE Base + Analisi Perdita di Plasticità (Cold - Warm)
  - Grafico 3: Speedup Computazionale (Epoche cumulative, Tempo totale, Frontiera Tempo vs AULC)
  - Grafico 4: Dinamica Interna di BADGE (Overfitting Gap, Norma Gradienti, Entropia, Query Error)
  - Grafico 5: Griglia delle Confusion Matrix finali
"""

import argparse
import glob
import os
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

_ON_KAGGLE = os.path.exists('/kaggle/working')
_DEFAULT_RESULTS_DIR = '/kaggle/working/warmstart_results' if _ON_KAGGLE else 'warmstart_results'

_CANONICAL_ORDER = [
    ('cold', 0),
    ('warm', 0),
    ('cold', 1),
    ('warm', 1),
]

_STYLE_BY_KEY = {
    ('cold', 0): {
        'color': '#111111', 'linestyle': '--', 'marker': 's', 'linewidth': 2.5, 'zorder': 10,
        'label': 'BADGE Base (Cold + NoAug)',
    },
    ('warm', 0): {
        'color': '#d62728', 'linestyle': '-', 'marker': '^', 'linewidth': 2.1, 'zorder': 6,
        'label': 'BADGE Warm + NoAug (Solo Fine-Tuning)',
    },
    ('cold', 1): {
        'color': '#1f77b4', 'linestyle': '-', 'marker': 'o', 'linewidth': 2.2, 'zorder': 8,
        'label': 'BADGE Cold + Aug (Solo Data Aug)',
    },
    ('warm', 1): {
        'color': '#2ca02c', 'linestyle': '-', 'marker': 'D', 'linewidth': 2.3, 'zorder': 9,
        'label': 'BADGE Warm + Aug (Applicativo Completo)',
    },
}


def _ordered_regimes(sub_df):
    meta = sub_df[['tag', 'train_mode', 'aug']].drop_duplicates()
    key_to_tag = {(r['train_mode'], int(r['aug'])): r['tag'] for _, r in meta.iterrows()}
    ordered = []
    for k in _CANONICAL_ORDER:
        if k in key_to_tag:
            ordered.append((k, key_to_tag[k]))
    for _, r in meta.iterrows():
        k = (r['train_mode'], int(r['aug']))
        if (k, r['tag']) not in ordered:
            ordered.append((k, r['tag']))
    return ordered


def _get_style(key, tag):
    if key in _STYLE_BY_KEY:
        return _STYLE_BY_KEY[key]
    return {'color': '#7f7f7f', 'linestyle': '-', 'marker': 'o', 'linewidth': 2.0, 'zorder': 5, 'label': tag}


def _save_both(fig, figs_dir, stem):
    fig.savefig(os.path.join(figs_dir, f"{stem}.pdf"), bbox_inches='tight')
    fig.savefig(os.path.join(figs_dir, f"{stem}.png"), dpi=160, bbox_inches='tight')
    plt.close(fig)


def build_summary(df):
    trapz_fn = getattr(np, 'trapezoid', getattr(np, 'trapz', None))
    rep_rows = []
    grp_cols = ['data', 'model', 'nQuery', 'tag', 'train_mode', 'aug', 'rep']

    for keys, g in df.groupby(grp_cols):
        data, model, nq, tag, t_mode, aug, rep = keys
        g = g.sort_values('n_labeled')
        x = g['n_labeled'].values
        y = g['test_acc'].values
        aulc = float(trapz_fn(y, x) / (x[-1] - x[0])) if len(x) > 1 and x[-1] > x[0] else float(y[-1])
        gq = g[g['round'] > 0]

        rep_rows.append({
            'data': data,
            'model': model,
            'nQuery': int(nq),
            'tag': tag,
            'train_mode': t_mode,
            'aug': int(aug),
            'rep': int(rep),
            'final_acc': float(y[-1]),
            'final_f1': float(g['f1_macro'].iloc[-1]),
            'final_loss': float(g['test_loss'].iloc[-1]),
            'final_gen_gap': float(g['gen_gap'].iloc[-1]),
            'AULC': aulc,
            'total_epochs': float(g['cum_train_epochs'].iloc[-1]),
            'total_train_s': float(g['cum_train_time_s'].iloc[-1]),
            'query_time_s': float(gq['query_time_s'].mean()) if len(gq) else 0.0,
            'grad_norm_sel': float(gq['grad_norm_sel_mean'].mean()) if len(gq) else np.nan,
            'u_gain_ratio': float(gq['uncertainty_gain_ratio'].mean()) if len(gq) else np.nan,
            'entropy_sel': float(gq['entropy_sel_mean'].mean()) if len(gq) else np.nan,
            'query_err': float(gq['query_error_rate'].mean()) if len(gq) else np.nan,
            'mean_cos_dist': float(gq['mean_pairwise_cosine_dist'].mean()) if len(gq) else np.nan,
            'class_balance': float(gq['batch_class_balance'].mean()) if len(gq) else np.nan,
        })

    rep_df = pd.DataFrame(rep_rows)

    def _se(s):
        return float(s.std(ddof=1) / np.sqrt(len(s))) if len(s) > 1 else 0.0

    agg_rows = []
    for (data, model, nq, tag, t_mode, aug), g in rep_df.groupby(['data', 'model', 'nQuery', 'tag', 'train_mode', 'aug']):
        ord_idx = _CANONICAL_ORDER.index((t_mode, int(aug))) if (t_mode, int(aug)) in _CANONICAL_ORDER else 99
        agg_rows.append({
            '_ord': ord_idx,
            'data': data,
            'model': model,
            'nQuery': int(nq),
            'tag': tag,
            'train_mode': t_mode,
            'aug': int(aug),
            'reps': int(len(g)),
            'final_acc_mean': float(g['final_acc'].mean()),
            'final_acc_se': _se(g['final_acc']),
            'final_f1_mean': float(g['final_f1'].mean()),
            'final_f1_se': _se(g['final_f1']),
            'final_loss_mean': float(g['final_loss'].mean()),
            'final_gen_gap_mean': float(g['final_gen_gap'].mean()),
            'AULC_mean': float(g['AULC'].mean()),
            'AULC_se': _se(g['AULC']),
            'total_epochs_mean': float(g['total_epochs'].mean()),
            'total_train_s_mean': float(g['total_train_s'].mean()),
            'total_train_s_se': _se(g['total_train_s']),
            'query_time_s_mean': float(g['query_time_s'].mean()),
            'grad_norm_sel_mean': float(g['grad_norm_sel'].mean()),
            'u_gain_ratio_mean': float(g['u_gain_ratio'].mean()),
            'entropy_sel_mean': float(g['entropy_sel'].mean()),
            'query_err_mean': float(g['query_err'].mean()),
            'mean_cos_dist_mean': float(g['mean_cos_dist'].mean()),
            'class_balance_mean': float(g['class_balance'].mean()),
        })

    summary = pd.DataFrame(agg_rows).sort_values(['data', 'model', 'nQuery', '_ord']).drop(columns=['_ord'])
    return rep_df, summary


def build_delta_vs_base(summary):
    """Calcola guadagni in punti % rispetto a BADGE_Cold_NoAug e speedup rispetto al Cold con pari aug."""
    rows = []
    for (data, model, nq), g in summary.groupby(['data', 'model', 'nQuery']):
        base_rows = g[(g['train_mode'] == 'cold') & (g['aug'] == 0)]
        base = base_rows.iloc[0] if len(base_rows) > 0 else g.iloc[0]

        for _, r in g.iterrows():
            same_aug_cold = g[(g['train_mode'] == 'cold') & (g['aug'] == r['aug'])]
            cold_time = float(same_aug_cold['total_train_s_mean'].iloc[0]) if len(same_aug_cold) else float(r['total_train_s_mean'])
            speedup = cold_time / max(float(r['total_train_s_mean']), 1e-6)

            rows.append({
                'data': data,
                'model': model,
                'nQuery': int(nq),
                'tag': r['tag'],
                'train_mode': r['train_mode'],
                'aug': int(r['aug']),
                'final_acc': float(r['final_acc_mean']),
                'delta_final_acc_pp': float((r['final_acc_mean'] - base['final_acc_mean']) * 100.0),
                'AULC': float(r['AULC_mean']),
                'delta_AULC_pp': float((r['AULC_mean'] - base['AULC_mean']) * 100.0),
                'final_loss': float(r['final_loss_mean']),
                'total_epochs': float(r['total_epochs_mean']),
                'total_train_min': float(r['total_train_s_mean'] / 60.0),
                'speedup_vs_cold_x': float(speedup),
            })
    return pd.DataFrame(rows)


def generate_plots(df, summary, results_dir, figs_dir):
    for (data, model, nq), g_sum in summary.groupby(['data', 'model', 'nQuery']):
        g_df = df[(df['data'] == data) & (df['model'] == model) & (df['nQuery'] == nq)]
        ordered = _ordered_regimes(g_df)
        suffix = f"{data}_{model}_q{nq}"

        def _plot_curve(ax, col, ylab, ttl, only_query_rounds=False):
            src = g_df[g_df['round'] > 0] if only_query_rounds else g_df
            for key, tag in ordered:
                st = _get_style(key, tag)
                gt = src[src['tag'] == tag]
                if len(gt) == 0:
                    continue
                s = gt.groupby('n_labeled')[col].agg(['mean', 'std', 'count']).reset_index()
                se = s['std'].fillna(0.0) / np.sqrt(s['count'])
                ax.plot(
                    s['n_labeled'], s['mean'],
                    color=st['color'], linestyle=st['linestyle'], marker=st['marker'],
                    markersize=4.5, linewidth=st['linewidth'], zorder=st['zorder'], label=st['label'],
                )
                ax.fill_between(
                    s['n_labeled'], s['mean'] - se, s['mean'] + se,
                    color=st['color'], alpha=0.15, zorder=st['zorder'] - 1,
                )
            ax.set_title(ttl)
            ax.set_xlabel('# Etichette acquisite')
            ax.set_ylabel(ylab)
            ax.grid(True, linestyle='--', alpha=0.5)

        # --- GRAFICO 1: Learning Curves 2x2 (Accuracy, Macro-F1, Test Loss) ---
        fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2))
        _plot_curve(axes[0], 'test_acc', 'Test Accuracy', 'Test Accuracy vs # Etichette')
        _plot_curve(axes[1], 'f1_macro', 'Macro F1-Score', 'Macro F1-Score vs # Etichette')
        _plot_curve(axes[2], 'test_loss', 'Test Cross-Entropy Loss', 'Test Loss (Overfitting) vs # Etichette')
        axes[0].legend(fontsize=8.5)
        fig.suptitle(f"BADGE nei 4 Regimi di Training: Cold/Warm \u00d7 NoAug/Aug ({data}, {model}, nQuery={nq})", fontsize=13.5)
        fig.tight_layout()
        _save_both(fig, figs_dir, f"1_learning_curves_2x2_{suffix}")

        # --- GRAFICO 2: Differenza vs BADGE Base + Analisi Perdita di Plasticità ---
        fig, axes = plt.subplots(1, 3, figsize=(18, 5.3))
        base_df = g_df[(g_df['train_mode'] == 'cold') & (g_df['aug'] == 0)]
        if len(base_df) > 0:
            base_acc = base_df.groupby('n_labeled')['test_acc'].mean()
            for key, tag in ordered:
                if key == ('cold', 0):
                    continue
                st = _get_style(key, tag)
                cur_acc = g_df[g_df['tag'] == tag].groupby('n_labeled')['test_acc'].mean()
                common = sorted(set(base_acc.index).intersection(set(cur_acc.index)))
                if common:
                    delta_pp = (cur_acc.loc[common].values - base_acc.loc[common].values) * 100.0
                    axes[0].plot(common, delta_pp, color=st['color'], marker=st['marker'],
                                 linewidth=2.1, label=st['label'])
            axes[0].axhline(0.0, color='black', linestyle='--', linewidth=1.2, label='BADGE Base (0%)')
            axes[0].set_title('\u0394 Accuracy per Round rispetto a BADGE Base')
            axes[0].set_xlabel('# Etichette acquisite')
            axes[0].set_ylabel('\u0394 Test Accuracy (punti %)')
            axes[0].grid(True, linestyle='--', alpha=0.5)
            axes[0].legend(fontsize=8)

        base_sum_rows = g_sum[(g_sum['train_mode'] == 'cold') & (g_sum['aug'] == 0)]
        if len(base_sum_rows) > 0:
            b_row = base_sum_rows.iloc[0]
            other_sum = g_sum[~((g_sum['train_mode'] == 'cold') & (g_sum['aug'] == 0))]
            if len(other_sum) > 0:
                x_b = np.arange(len(other_sum))
                w = 0.36
                d_aulc = (other_sum['AULC_mean'].values - float(b_row['AULC_mean'])) * 100.0
                d_facc = (other_sum['final_acc_mean'].values - float(b_row['final_acc_mean'])) * 100.0
                axes[1].bar(x_b - w / 2, d_aulc, width=w, color='#1f77b4', edgecolor='black', label='\u0394 AULC (punti %)')
                axes[1].bar(x_b + w / 2, d_facc, width=w, color='#2ca02c', edgecolor='black', label='\u0394 Final Acc (punti %)')
                axes[1].axhline(0.0, color='black', linestyle='--', linewidth=1.1)
                axes[1].set_xticks(x_b)
                axes[1].set_xticklabels([r['tag'].replace('BADGE_', '') for _, r in other_sum.iterrows()], rotation=20, ha='right')
                axes[1].set_title('Variazione Globale vs BADGE Base (Cold_NoAug)')
                axes[1].set_ylabel('Differenza (punti percentuali %)')
                axes[1].grid(True, axis='y', linestyle='--', alpha=0.5)
                axes[1].legend(fontsize=8.5)

        # Pannello 3: Warm-Start Gap (Cold - Warm) con e senza Augmentation
        for aug_val, col_gap, lbl_gap in [(0, '#d62728', 'Senza Aug (Cold_NoAug \u2212 Warm_NoAug)'),
                                          (1, '#2ca02c', 'Con Aug (Cold_Aug \u2212 Warm_Aug)')]:
            c_sub = g_df[(g_df['train_mode'] == 'cold') & (g_df['aug'] == aug_val)]
            w_sub = g_df[(g_df['train_mode'] == 'warm') & (g_df['aug'] == aug_val)]
            if len(c_sub) > 0 and len(w_sub) > 0:
                ca = c_sub.groupby('n_labeled')['test_acc'].mean()
                wa = w_sub.groupby('n_labeled')['test_acc'].mean()
                common = sorted(set(ca.index).intersection(set(wa.index)))
                if common:
                    gap_pp = (ca.loc[common].values - wa.loc[common].values) * 100.0
                    axes[2].plot(common, gap_pp, marker='o', linewidth=2.1, color=col_gap, label=lbl_gap)
        axes[2].axhline(0.0, color='black', linestyle='--', linewidth=1.1)
        axes[2].set_title('Warm-Start Gap (Cold \u2212 Warm): Perdita di Plasticit\u00e0')
        axes[2].set_xlabel('# Etichette acquisite')
        axes[2].set_ylabel('Penalit\u00e0 del Warm-Start (punti %)')
        axes[2].grid(True, linestyle='--', alpha=0.5)
        axes[2].legend(fontsize=8.5)

        fig.suptitle(f"Analisi Differenziale vs BADGE Base e Effetto Plasticit\u00e0 ({data}, {model}, nQuery={nq})", fontsize=13.5)
        fig.tight_layout()
        _save_both(fig, figs_dir, f"2_delta_and_plasticity_{suffix}")

        # --- GRAFICO 3: Efficienza Computazionale & Frontiera Tempo-AULC ---
        fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2))
        _plot_curve(axes[0], 'cum_train_epochs', 'Epoche totali accumulate', 'Epoche di Training Cumulative')
        axes[0].legend(fontsize=8)

        ord_tags = [t for _, t in ordered]
        g_sum_ord = g_sum.set_index('tag').loc[ord_tags].reset_index()
        x_p = np.arange(len(g_sum_ord))
        b_cols = [_get_style((r['train_mode'], int(r['aug'])), r['tag'])['color'] for _, r in g_sum_ord.iterrows()]
        t_mins = g_sum_ord['total_train_s_mean'].values / 60.0
        t_mins_se = g_sum_ord['total_train_s_se'].values / 60.0

        bars = axes[1].bar(x_p, t_mins, yerr=t_mins_se, color=b_cols, edgecolor='black', alpha=0.86, capsize=3)
        axes[1].set_xticks(x_p)
        axes[1].set_xticklabels([t.replace('BADGE_', '') for t in g_sum_ord['tag']], rotation=20, ha='right')
        axes[1].set_ylabel('Minuti totali di training')
        axes[1].set_title('Costo Totale di Addestramento (Speedup Warm-Start)')
        axes[1].grid(True, axis='y', linestyle='--', alpha=0.5)

        for bar_item, (_, r) in zip(bars, g_sum_ord.iterrows()):
            same_cold = g_sum_ord[(g_sum_ord['train_mode'] == 'cold') & (g_sum_ord['aug'] == r['aug'])]
            if len(same_cold) > 0 and r['train_mode'] == 'warm':
                sp = float(same_cold['total_train_s_mean'].iloc[0]) / max(float(r['total_train_s_mean']), 1e-6)
                axes[1].text(
                    bar_item.get_x() + bar_item.get_width() / 2.0,
                    bar_item.get_height(),
                    f"{sp:.1f}x fast",
                    ha='center', va='bottom', fontsize=9, fontweight='bold',
                )

        # Pannello 3: Frontiera Tempo Totale vs AULC
        for _, r in g_sum_ord.iterrows():
            st = _get_style((r['train_mode'], int(r['aug'])), r['tag'])
            axes[2].errorbar(
                r['total_train_s_mean'] / 60.0, r['AULC_mean'],
                xerr=r['total_train_s_se'] / 60.0, yerr=r['AULC_se'],
                fmt=st['marker'], markersize=10, color=st['color'], capsize=4, label=st['label'],
            )
            axes[2].annotate(
                r['tag'].replace('BADGE_', ''),
                (r['total_train_s_mean'] / 60.0, r['AULC_mean']),
                textcoords='offset points', xytext=(6, 5), fontsize=9, fontweight='bold',
            )
        axes[2].set_title('Trade-off Applicativo: Tempo Totale vs AULC')
        axes[2].set_xlabel('Tempo totale di training (minuti)  [\u2190 pi\u00f9 veloce]')
        axes[2].set_ylabel('AULC media  [\u2191 pi\u00f9 accurato]')
        axes[2].grid(True, linestyle='--', alpha=0.5)

        fig.suptitle(f"Analisi Efficienza Computazionale e Speedup ({data}, {model}, nQuery={nq})", fontsize=13.5)
        fig.tight_layout()
        _save_both(fig, figs_dir, f"3_speedup_and_cost_tradeoff_{suffix}")

        # --- GRAFICO 4: Dinamica Interna di BADGE (Overfitting e Batch Selezionato) ---
        fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
        _plot_curve(axes[0, 0], 'gen_gap', 'Train Acc \u2212 Test Acc', 'Gap di Overfitting (Train \u2212 Test Accuracy)')
        _plot_curve(axes[0, 1], 'grad_norm_sel_mean', 'Norma media ||g_x||_2', 'Norma Gradient Embeddings Scelti da BADGE', only_query_rounds=True)
        _plot_curve(axes[1, 0], 'entropy_sel_mean', 'Entropia di Shannon', 'Incertezza (Entropia) dei Punti Scelti', only_query_rounds=True)
        _plot_curve(axes[1, 1], 'query_error_rate', 'Frazione errata pre-retrain', 'Query Error Rate sul Batch Scelto', only_query_rounds=True)
        axes[0, 0].legend(fontsize=8.5)
        fig.suptitle(f"Effetto del Regime di Training sulla Selezione Interna di BADGE ({data}, {model}, nQuery={nq})", fontsize=13.5)
        fig.tight_layout()
        _save_both(fig, figs_dir, f"4_badge_internal_dynamics_{suffix}")

        # --- GRAFICO 5: Confusion Matrix finali dei regimi presenti ---
        cm_entries = []
        for key, tag in ordered:
            cm_files = sorted(glob.glob(os.path.join(results_dir, f"{data}_{model}_q{nq}_{tag}_rep*", 'confusion_matrix.npy')))
            if not cm_files:
                cm_files = sorted(glob.glob(os.path.join(results_dir, f"*{tag}_rep*", 'confusion_matrix.npy')))
            if cm_files:
                cm_entries.append((tag, np.mean([np.load(f) for f in cm_files], axis=0)))

        if cm_entries:
            n_cm = len(cm_entries)
            ncols = min(2, n_cm)
            nrows = int(np.ceil(n_cm / ncols))
            fig, axes_cm = plt.subplots(nrows, ncols, figsize=(6.2 * ncols, 5.2 * nrows), squeeze=False)
            for idx_c, (tag, cm_avg) in enumerate(cm_entries):
                r_i, c_i = divmod(idx_c, ncols)
                sns.heatmap(cm_avg, annot=True, fmt='.0f', cmap='Blues', ax=axes_cm[r_i, c_i], cbar=False)
                axes_cm[r_i, c_i].set_title(f"Confusion Matrix Finale — {tag}")
                axes_cm[r_i, c_i].set_xlabel('Classe Predetta')
                axes_cm[r_i, c_i].set_ylabel('Classe Reale')
            for idx_empty in range(n_cm, nrows * ncols):
                r_i, c_i = divmod(idx_empty, ncols)
                axes_cm[r_i, c_i].axis('off')
            fig.tight_layout()
            _save_both(fig, figs_dir, f"5_confusion_matrices_{suffix}")


def main():
    p = argparse.ArgumentParser(description='Analisi 2x2 Warm-Starting e Data Augmentation su BADGE')
    p.add_argument('--results_dir', type=str, default=_DEFAULT_RESULTS_DIR)
    p.add_argument('--make_zip', type=int, default=1 if _ON_KAGGLE else 0)
    opts = p.parse_args()

    csv_files = sorted(glob.glob(os.path.join(opts.results_dir, '*', 'metrics.csv')))
    if not csv_files:
        raise FileNotFoundError(f"Nessun file metrics.csv trovato in {opts.results_dir}/*/")

    df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
    df.to_csv(os.path.join(opts.results_dir, 'all_metrics.csv'), index=False)

    _, summary = build_summary(df)
    summary.to_csv(os.path.join(opts.results_dir, 'summary_table.csv'), index=False)

    delta_df = build_delta_vs_base(summary)
    delta_df.to_csv(os.path.join(opts.results_dir, 'delta_vs_base_summary.csv'), index=False)

    print("\n=== RIEPILOGO BADGE NEI 4 REGIMI DI TRAINING ===")
    print(delta_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    figs_dir = os.path.join(opts.results_dir, 'figures')
    os.makedirs(figs_dir, exist_ok=True)
    generate_plots(df, summary, opts.results_dir, figs_dir)

    generated = sorted(glob.glob(os.path.join(figs_dir, '*.pdf')))
    print(f"\nGenerati {len(generated)} grafici (in PDF + PNG) in: {figs_dir}")
    for g in generated:
        print(" -", os.path.basename(g))

    if opts.make_zip:
        parent = os.path.dirname(os.path.abspath(opts.results_dir))
        zip_base = os.path.join(parent, os.path.basename(os.path.abspath(opts.results_dir)) + '_all')
        zip_path = shutil.make_archive(zip_base, 'zip', opts.results_dir)
        print("Archivio ZIP pronto per il download:", zip_path)


if __name__ == '__main__':
    main()
