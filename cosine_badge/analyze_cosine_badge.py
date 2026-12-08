"""
Script di analisi e generazione grafici per evidenziare le differenze tra
BADGE Base (Distanza Euclidea) e Weighted Cosine BADGE (alpha-BADGE).

Legge tutti i file metrics.csv in --results_dir (default /kaggle/working/cosine_results
su Kaggle, oppure ./cosine_results in locale) e genera:
- all_metrics.csv e summary_table.csv
- Grafico 1: Frontiera di Pareto 2D (Diversità angolare vs Guadagno di Incertezza)
- Grafico 2: Ridondanza Collineare (max_neighbor_cosine_sim, cos>0.9), Class Balance e Query Error
- Grafico 3: Learning Curves comparative (Accuracy, Macro-F1, Test Loss vs # Etichette)
- Grafico 4: Curva di Ablation su alpha (AULC e Final Accuracy vs alpha, rispetto a BADGE Base)
- Grafico 5: Confronto tempi medi di Query (secondi/round)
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

_ON_KAGGLE = os.path.exists('/kaggle/working')
_DEFAULT_RESULTS_DIR = '/kaggle/working/cosine_results' if _ON_KAGGLE else 'cosine_results'


def _sort_variants(sub_df):
    """Ordina le varianti mettendo BADGE Euclideo per primo e poi Cosine ordinato per alpha crescente."""
    meta = sub_df[['tag', 'variant', 'alpha']].drop_duplicates().copy()
    meta['is_cos'] = (meta['variant'] == 'cosine').astype(int)
    meta['alpha_sort'] = meta['alpha'].fillna(-1.0)
    meta = meta.sort_values(['is_cos', 'alpha_sort', 'tag'])
    return list(meta['tag'])


def _variant_styles(ordered_tags, sub_df):
    """Restituisce mappa tag -> dict(color, linestyle, marker, label, linewidth, zorder)."""
    meta = sub_df[['tag', 'variant', 'alpha']].drop_duplicates().set_index('tag')
    cos_tags = [t for t in ordered_tags if meta.loc[t, 'variant'] == 'cosine']
    cmap = plt.cm.viridis(np.linspace(0.1, 0.92, max(len(cos_tags), 1)))

    styles = {}
    cos_idx = 0
    for t in ordered_tags:
        v = meta.loc[t, 'variant']
        if v == 'euclidean':
            styles[t] = {
                'color': '#111111',
                'linestyle': '--',
                'marker': 's',
                'linewidth': 2.6,
                'zorder': 10,
                'label': 'BADGE Base (Euclidea)',
            }
        else:
            a = meta.loc[t, 'alpha']
            styles[t] = {
                'color': cmap[cos_idx],
                'linestyle': '-',
                'marker': 'o',
                'linewidth': 2.0,
                'zorder': 5,
                'label': f'Cosine (\u03b1={a:g})',
            }
            cos_idx += 1
    return styles


def build_summary(df):
    trapz_fn = getattr(np, 'trapezoid', getattr(np, 'trapz', None))
    rep_rows = []
    group_cols = ['data', 'model', 'nQuery', 'tag', 'variant', 'rep']

    for keys, g in df.groupby(group_cols):
        data, model, nq, tag, variant, rep = keys
        g = g.sort_values('n_labeled')
        x = g['n_labeled'].values
        y = g['test_acc'].values
        aulc = float(trapz_fn(y, x) / (x[-1] - x[0])) if len(x) > 1 and x[-1] > x[0] else float(y[-1])
        alpha_val = g['alpha'].iloc[0] if variant == 'cosine' else np.nan
        gq = g[g['round'] > 0]

        rep_rows.append({
            'data': data,
            'model': model,
            'nQuery': int(nq),
            'tag': tag,
            'variant': variant,
            'alpha': alpha_val,
            'rep': int(rep),
            'final_acc': float(y[-1]),
            'final_f1': float(g['f1_macro'].iloc[-1]),
            'final_loss': float(g['test_loss'].iloc[-1]),
            'AULC': aulc,
            'mean_cos_dist': float(gq['mean_pairwise_cosine_dist'].mean()) if len(gq) else np.nan,
            'max_nb_cos_sim': float(gq['max_neighbor_cosine_sim'].mean()) if len(gq) else np.nan,
            'frac_collinear_09': float(gq['frac_collinear_gt09'].mean()) if len(gq) else np.nan,
            'u_gain_ratio': float(gq['uncertainty_gain_ratio'].mean()) if len(gq) else np.nan,
            'grad_norm_sel': float(gq['grad_norm_sel_mean'].mean()) if len(gq) else np.nan,
            'entropy_sel': float(gq['entropy_sel_mean'].mean()) if len(gq) else np.nan,
            'query_err': float(gq['query_error_rate'].mean()) if len(gq) else np.nan,
            'class_balance': float(gq['batch_class_balance'].mean()) if len(gq) else np.nan,
            'query_time_s': float(gq['query_time_s'].mean()) if len(gq) else 0.0,
            'total_train_s': float(g['train_time_s'].sum()),
        })

    rep_df = pd.DataFrame(rep_rows)

    def _se(s):
        return float(s.std(ddof=1) / np.sqrt(len(s))) if len(s) > 1 else 0.0

    agg_rows = []
    for (data, model, nq, tag, variant), g in rep_df.groupby(['data', 'model', 'nQuery', 'tag', 'variant']):
        alpha_val = g['alpha'].iloc[0] if variant == 'cosine' else np.nan
        agg_rows.append({
            'data': data,
            'model': model,
            'nQuery': int(nq),
            'tag': tag,
            'variant': variant,
            'alpha': alpha_val,
            'reps': int(len(g)),
            'final_acc_mean': float(g['final_acc'].mean()),
            'final_acc_se': _se(g['final_acc']),
            'final_f1_mean': float(g['final_f1'].mean()),
            'final_f1_se': _se(g['final_f1']),
            'AULC_mean': float(g['AULC'].mean()),
            'AULC_se': _se(g['AULC']),
            'mean_cos_dist': float(g['mean_cos_dist'].mean()),
            'mean_cos_dist_se': _se(g['mean_cos_dist']),
            'max_nb_cos_sim': float(g['max_nb_cos_sim'].mean()),
            'max_nb_cos_sim_se': _se(g['max_nb_cos_sim']),
            'frac_collinear_09': float(g['frac_collinear_09'].mean()),
            'u_gain_ratio': float(g['u_gain_ratio'].mean()),
            'u_gain_ratio_se': _se(g['u_gain_ratio']),
            'query_err_mean': float(g['query_err'].mean()),
            'class_balance_mean': float(g['class_balance'].mean()),
            'query_time_s': float(g['query_time_s'].mean()),
            'query_time_se': _se(g['query_time_s']),
        })

    summary = pd.DataFrame(agg_rows)
    summary['is_cos'] = (summary['variant'] == 'cosine').astype(int)
    summary['alpha_sort'] = summary['alpha'].fillna(-1.0)
    summary = summary.sort_values(['data', 'model', 'nQuery', 'is_cos', 'alpha_sort']).drop(columns=['is_cos', 'alpha_sort'])
    return rep_df, summary


def _save_both(fig, figs_dir, stem):
    fig.savefig(os.path.join(figs_dir, f"{stem}.pdf"), bbox_inches='tight')
    fig.savefig(os.path.join(figs_dir, f"{stem}.png"), dpi=160, bbox_inches='tight')
    plt.close(fig)


def plot_per_setting(df, summary, figs_dir):
    for (data, model, nq), g_sum in summary.groupby(['data', 'model', 'nQuery']):
        g_df = df[(df['data'] == data) & (df['model'] == model) & (df['nQuery'] == nq)]
        ordered_tags = _sort_variants(g_df)
        styles = _variant_styles(ordered_tags, g_df)
        suffix = f"{data}_{model}_q{nq}"

        # --- GRAFICO 1: Frontiera di Pareto Incertezza vs Diversità Angolare ---
        fig, ax = plt.subplots(figsize=(8.5, 6))
        cos_sub = g_sum[g_sum['variant'] == 'cosine'].sort_values('alpha')
        if len(cos_sub) > 1:
            ax.plot(
                cos_sub['mean_cos_dist'], cos_sub['u_gain_ratio'],
                linestyle='-', color='#666666', linewidth=1.4, alpha=0.6, zorder=2,
                label='Traiettoria Cosine al variare di \u03b1',
            )
        for _, r in cos_sub.iterrows():
            st = styles[r['tag']]
            ax.errorbar(
                r['mean_cos_dist'], r['u_gain_ratio'],
                xerr=r['mean_cos_dist_se'], yerr=r['u_gain_ratio_se'],
                fmt='o', markersize=9, color=st['color'], capsize=3, zorder=5,
                label=st['label'],
            )
            ax.annotate(
                f"\u03b1={r['alpha']:g}",
                (r['mean_cos_dist'], r['u_gain_ratio']),
                textcoords='offset points', xytext=(6, 5), fontsize=9.5, fontweight='bold',
            )

        euc_sub = g_sum[g_sum['variant'] == 'euclidean']
        for _, r in euc_sub.iterrows():
            ax.errorbar(
                r['mean_cos_dist'], r['u_gain_ratio'],
                xerr=r['mean_cos_dist_se'], yerr=r['u_gain_ratio_se'],
                fmt='*', markersize=16, color='#d62728', markeredgecolor='black', capsize=4, zorder=10,
                label='BADGE Base (Euclidea)',
            )
            ax.annotate(
                'BADGE Base',
                (r['mean_cos_dist'], r['u_gain_ratio']),
                textcoords='offset points', xytext=(8, -10), fontsize=10, fontweight='bold', color='#b01010',
            )

        ax.set_title(f"Frontiera Incertezza vs Diversit\u00e0 Direzionale ({data}, {model}, nQuery={nq})", fontsize=12.5)
        ax.set_xlabel("Diversit\u00e0 Angolare Intra-Batch: Mean Pairwise Cosine Distance (1 - cos \u03b8)  \u2192", fontsize=11)
        ax.set_ylabel("Guadagno di Incertezza: ||g_x||_batch / ||g_x||_pool  \u2192", fontsize=11)
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend(fontsize=9)
        _save_both(fig, figs_dir, f"1_pareto_diversity_uncertainty_{suffix}")

        # --- GRAFICO 2: Ridondanza Collineare, Class Balance e Query Error ---
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 9))
        g_sum_ord = g_sum.set_index('tag').loc[ordered_tags].reset_index()
        x_pos = np.arange(len(g_sum_ord))
        bar_labels = [styles[t]['label'].replace('BADGE Base (Euclidea)', 'Euclidea') for t in g_sum_ord['tag']]
        bar_colors = ['#d62728' if v == 'euclidean' else styles[t]['color']
                      for t, v in zip(g_sum_ord['tag'], g_sum_ord['variant'])]

        axes[0, 0].bar(x_pos, g_sum_ord['max_nb_cos_sim'], yerr=g_sum_ord['max_nb_cos_sim_se'],
                       color=bar_colors, edgecolor='black', alpha=0.88, capsize=3)
        axes[0, 0].set_title("Ridondanza Collineare: Max Cosine Sim col Vicino nel Batch (\u2193 meglio)")
        axes[0, 0].set_ylabel("Media max_{j!=i} cos(g_i, g_j)")

        axes[0, 1].bar(x_pos, 100.0 * g_sum_ord['frac_collinear_09'],
                       color=bar_colors, edgecolor='black', alpha=0.88)
        axes[0, 1].set_title("% Punti nel Batch Quasi-Collineari (cos \u03b8 > 0.9) (\u2193 meglio)")
        axes[0, 1].set_ylabel("Percentuale nel batch (%)")

        axes[1, 0].bar(x_pos, g_sum_ord['class_balance_mean'],
                       color=bar_colors, edgecolor='black', alpha=0.88)
        axes[1, 0].set_title("Bilanciamento Classi Reali nel Batch (\u2191 pi\u00f9 uniforme)")
        axes[1, 0].set_ylabel("Entropia di classe normalizzata [0, 1]")
        axes[1, 0].set_ylim(0.0, 1.05)

        axes[1, 1].bar(x_pos, 100.0 * g_sum_ord['query_err_mean'],
                       color=bar_colors, edgecolor='black', alpha=0.88)
        axes[1, 1].set_title("Query Error Rate (% Punti Scelti Sbagliati dal Modello Attuale)")
        axes[1, 1].set_ylabel("Errore pre-retraining (%)")

        for ax in axes.ravel():
            ax.set_xticks(x_pos)
            ax.set_xticklabels(bar_labels, rotation=25, ha='right', fontsize=9)
            ax.grid(True, axis='y', linestyle='--', alpha=0.5)

        fig.suptitle(f"Analisi Geometrica del Batch Selezionato ({data}, {model}, nQuery={nq})", fontsize=13.5)
        fig.tight_layout()
        _save_both(fig, figs_dir, f"2_collinearity_and_balance_{suffix}")

        # --- GRAFICO 3: Learning Curves (Accuracy, Macro-F1, Test Loss) ---
        fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
        metrics_cfg = [
            ('test_acc', 'Test Accuracy', 'Learning Curve — Test Accuracy'),
            ('f1_macro', 'Macro F1-Score', 'Learning Curve — Macro F1'),
            ('test_loss', 'Test Cross-Entropy Loss', 'Andamento Test Loss'),
        ]
        for ax, (col, ylab, ttl) in zip(axes, metrics_cfg):
            for t in ordered_tags:
                st = styles[t]
                gt = g_df[g_df['tag'] == t]
                s = gt.groupby('n_labeled')[col].agg(['mean', 'std', 'count']).reset_index()
                se = s['std'].fillna(0.0) / np.sqrt(s['count'])
                ax.plot(
                    s['n_labeled'], s['mean'],
                    color=st['color'], linestyle=st['linestyle'], marker=st['marker'],
                    markersize=4, linewidth=st['linewidth'], zorder=st['zorder'], label=st['label'],
                )
                ax.fill_between(s['n_labeled'], s['mean'] - se, s['mean'] + se,
                                color=st['color'], alpha=0.15, zorder=st['zorder'] - 1)
            ax.set_title(ttl)
            ax.set_xlabel('# Etichette acquisite')
            ax.set_ylabel(ylab)
            ax.grid(True, linestyle='--', alpha=0.5)
        axes[0].legend(fontsize=8.5)
        fig.suptitle(f"Confronto Performance Predittive ({data}, {model}, nQuery={nq})", fontsize=13.5)
        fig.tight_layout()
        _save_both(fig, figs_dir, f"3_learning_curves_{suffix}")

        # --- GRAFICO 5: Confronto Tempi di Query ---
        fig, ax = plt.subplots(figsize=(8, 4.8))
        ax.bar(x_pos, g_sum_ord['query_time_s'], yerr=g_sum_ord['query_time_se'],
               color=bar_colors, edgecolor='black', alpha=0.88, capsize=3)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(bar_labels, rotation=25, ha='right')
        ax.set_ylabel('Secondi medi per round')
        ax.set_title(f"Tempo di Query per Round ({data}, {model}, nQuery={nq})")
        ax.grid(True, axis='y', linestyle='--', alpha=0.5)
        fig.tight_layout()
        _save_both(fig, figs_dir, f"5_query_times_{suffix}")


def plot_alpha_ablation(summary, figs_dir):
    """Grafico 4: AULC e Accuracy Finale in funzione di alpha, per ciascuna nQuery."""
    for (data, model), g_dm in summary.groupby(['data', 'model']):
        cos_dm = g_dm[g_dm['variant'] == 'cosine']
        if len(cos_dm) == 0:
            continue

        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
        nqueries = sorted(g_dm['nQuery'].unique())
        nq_colors = plt.cm.tab10(np.linspace(0, 0.7, max(len(nqueries), 1)))

        for c_i, nq in enumerate(nqueries):
            col = nq_colors[c_i]
            sub_c = cos_dm[cos_dm['nQuery'] == nq].sort_values('alpha')
            sub_e = g_dm[(g_dm['nQuery'] == nq) & (g_dm['variant'] == 'euclidean')]

            if len(sub_c) > 0:
                axes[0].errorbar(
                    sub_c['alpha'], sub_c['AULC_mean'], yerr=sub_c['AULC_se'],
                    marker='o', linewidth=2, capsize=3, color=col, label=f'Cosine (nQuery={nq})',
                )
                axes[1].errorbar(
                    sub_c['alpha'], sub_c['final_acc_mean'], yerr=sub_c['final_acc_se'],
                    marker='o', linewidth=2, capsize=3, color=col, label=f'Cosine (nQuery={nq})',
                )

            if len(sub_e) > 0:
                e_aulc = float(sub_e['AULC_mean'].iloc[0])
                e_acc = float(sub_e['final_acc_mean'].iloc[0])
                axes[0].axhline(e_aulc, linestyle='--', linewidth=1.8, color=col, alpha=0.8,
                                label=f'BADGE Euclidea (nQuery={nq})')
                axes[1].axhline(e_acc, linestyle='--', linewidth=1.8, color=col, alpha=0.8,
                                label=f'BADGE Euclidea (nQuery={nq})')

        axes[0].set_title(f"AULC (Area Sotto la Learning Curve) vs \u03b1 ({data}, {model})")
        axes[0].set_xlabel("Esponente \u03b1 su ||g_x||_2")
        axes[0].set_ylabel("AULC media")
        axes[0].grid(True, linestyle='--', alpha=0.5)
        axes[0].legend(fontsize=8.5)

        axes[1].set_title(f"Test Accuracy Finale vs \u03b1 ({data}, {model})")
        axes[1].set_xlabel("Esponente \u03b1 su ||g_x||_2")
        axes[1].set_ylabel("Test Accuracy finale")
        axes[1].grid(True, linestyle='--', alpha=0.5)
        axes[1].legend(fontsize=8.5)

        fig.tight_layout()
        _save_both(fig, figs_dir, f"4_alpha_ablation_{data}_{model}")


def plot_direct_1vs1_vs_original(df, summary, figs_dir, results_dir, focus_alpha='auto'):
    """
    Grafico 6 + CSV dedicati al confronto diretto 1-vs-1 tra il k-means++ euclideo
    originale del progetto e la variante Cosine-BADGE:
      - Pannello 1: Learning curve 1-vs-1 Test Accuracy (Originale vs Cosine alpha*)
      - Pannello 2: Guadagno/perdita round-per-round Delta Accuracy in punti %
      - Pannello 3: Delta AULC e Delta Final Accuracy (in punti %) di tutti gli alpha rispetto all'Originale
    """
    delta_summary_rows = []

    for (data, model, nq), g_sum in summary.groupby(['data', 'model', 'nQuery']):
        euc_rows = g_sum[g_sum['variant'] == 'euclidean']
        cos_rows = g_sum[g_sum['variant'] == 'cosine'].sort_values('alpha')
        if len(euc_rows) == 0 or len(cos_rows) == 0:
            continue

        euc_base = euc_rows.iloc[0]
        for _, cr in cos_rows.iterrows():
            delta_summary_rows.append({
                'data': data,
                'model': model,
                'nQuery': int(nq),
                'tag': cr['tag'],
                'alpha': float(cr['alpha']),
                'orig_final_acc': float(euc_base['final_acc_mean']),
                'cos_final_acc': float(cr['final_acc_mean']),
                'delta_final_acc_pp': float((cr['final_acc_mean'] - euc_base['final_acc_mean']) * 100.0),
                'delta_final_f1_pp': float((cr['final_f1_mean'] - euc_base['final_f1_mean']) * 100.0),
                'orig_AULC': float(euc_base['AULC_mean']),
                'cos_AULC': float(cr['AULC_mean']),
                'delta_AULC_pp': float((cr['AULC_mean'] - euc_base['AULC_mean']) * 100.0),
                'delta_max_nb_cos_sim': float(cr['max_nb_cos_sim'] - euc_base['max_nb_cos_sim']),
            })

        # Seleziona l'alpha protagonista per il confronto 1-vs-1 round per round
        if focus_alpha != 'auto':
            target_a = float(focus_alpha)
            idx_closest = (cos_rows['alpha'] - target_a).abs().idxmin()
            best_cos = cos_rows.loc[idx_closest]
            sel_note = f"\u03b1={best_cos['alpha']:g}"
        else:
            best_cos = cos_rows.sort_values(['AULC_mean', 'final_acc_mean'], ascending=False).iloc[0]
            sel_note = f"miglior \u03b1={best_cos['alpha']:g}"

        g_df = df[(df['data'] == data) & (df['model'] == model) & (df['nQuery'] == nq)]
        euc_curve = (
            g_df[g_df['variant'] == 'euclidean']
            .groupby('n_labeled')[['test_acc', 'f1_macro']]
            .agg(['mean', 'std', 'count'])
        )
        cos_curve = (
            g_df[g_df['tag'] == best_cos['tag']]
            .groupby('n_labeled')[['test_acc', 'f1_macro']]
            .agg(['mean', 'std', 'count'])
        )

        common_n = sorted(set(euc_curve.index).intersection(set(cos_curve.index)))
        if not common_n:
            continue

        e_mean = euc_curve.loc[common_n, ('test_acc', 'mean')].values
        e_se = (euc_curve.loc[common_n, ('test_acc', 'std')].fillna(0.0) /
                np.sqrt(euc_curve.loc[common_n, ('test_acc', 'count')])).values
        c_mean = cos_curve.loc[common_n, ('test_acc', 'mean')].values
        c_se = (cos_curve.loc[common_n, ('test_acc', 'std')].fillna(0.0) /
                np.sqrt(cos_curve.loc[common_n, ('test_acc', 'count')])).values
        delta_pp = (c_mean - e_mean) * 100.0

        e_f1 = euc_curve.loc[common_n, ('f1_macro', 'mean')].values
        c_f1 = cos_curve.loc[common_n, ('f1_macro', 'mean')].values

        suffix = f"{data}_{model}_q{nq}"
        round_cmp_df = pd.DataFrame({
            'n_labeled': common_n,
            'acc_kmeanspp_original': e_mean,
            'acc_cosine': c_mean,
            'delta_acc_pp': delta_pp,
            'f1_kmeanspp_original': e_f1,
            'f1_cosine': c_f1,
            'delta_f1_pp': (c_f1 - e_f1) * 100.0,
        })
        round_cmp_df.to_csv(os.path.join(results_dir, f"delta_1vs1_{suffix}.csv"), index=False)

        fig, axes = plt.subplots(1, 3, figsize=(18, 5.3))

        # Pannello 1: Curva 1-vs-1 Test Accuracy
        axes[0].plot(common_n, e_mean, 'k--s', linewidth=2.3, markersize=5,
                     label='BADGE k-means++ Originale (Euclidea)')
        axes[0].fill_between(common_n, e_mean - e_se, e_mean + e_se, color='black', alpha=0.12)
        axes[0].plot(common_n, c_mean, 'o-', color='#1f77b4', linewidth=2.4, markersize=5,
                     label=f"Cosine-BADGE ({sel_note})")
        axes[0].fill_between(common_n, c_mean - c_se, c_mean + c_se, color='#1f77b4', alpha=0.18)
        axes[0].set_title(f"Confronto 1-vs-1 Accuracy ({sel_note})")
        axes[0].set_xlabel('# Etichette acquisite')
        axes[0].set_ylabel('Test Accuracy')
        axes[0].grid(True, linestyle='--', alpha=0.5)
        axes[0].legend(fontsize=9)

        # Pannello 2: Delta Accuracy round per round
        x_idx = np.arange(len(common_n))
        bar_cols = ['#2ca02c' if d >= 0 else '#d62728' for d in delta_pp]
        axes[1].bar(x_idx, delta_pp, color=bar_cols, edgecolor='black', alpha=0.86)
        axes[1].axhline(0.0, color='black', linewidth=1.1)
        step_lbl = max(1, len(common_n) // 10)
        axes[1].set_xticks(x_idx[::step_lbl])
        axes[1].set_xticklabels([str(common_n[i]) for i in range(0, len(common_n), step_lbl)], rotation=35, ha='right')
        axes[1].set_title(f"\u0394 Accuracy per Round: Cosine ({sel_note}) \u2212 Originale")
        axes[1].set_xlabel('# Etichette acquisite')
        axes[1].set_ylabel('\u0394 Accuracy (punti percentuali %)')
        axes[1].grid(True, axis='y', linestyle='--', alpha=0.5)

        # Pannello 3: Guadagno/perdita di TUTTI gli alpha rispetto all'Originale
        a_labels = [f"\u03b1={a:g}" for a in cos_rows['alpha']]
        d_aulc = (cos_rows['AULC_mean'].values - float(euc_base['AULC_mean'])) * 100.0
        d_facc = (cos_rows['final_acc_mean'].values - float(euc_base['final_acc_mean'])) * 100.0
        xa = np.arange(len(a_labels))
        w = 0.36
        axes[2].bar(xa - w / 2, d_aulc, width=w, color='#1f77b4', edgecolor='black', label='\u0394 AULC (punti %)')
        axes[2].bar(xa + w / 2, d_facc, width=w, color='#ff7f0e', edgecolor='black', label='\u0394 Final Acc (punti %)')
        axes[2].axhline(0.0, color='black', linestyle='--', linewidth=1.2, label='Baseline k-means++ Originale (0%)')
        axes[2].set_xticks(xa)
        axes[2].set_xticklabels(a_labels)
        axes[2].set_title("Variazione vs k-means++ Originale al variare di \u03b1")
        axes[2].set_xlabel("Valore di \u03b1")
        axes[2].set_ylabel("Differenza rispetto all'Originale (punti %)")
        axes[2].grid(True, axis='y', linestyle='--', alpha=0.5)
        axes[2].legend(fontsize=8.5)

        fig.suptitle(f"Confronto Diretto: BADGE k-means++ Originale vs Modifica Coseno ({data}, {model}, nQuery={nq})",
                     fontsize=13.5)
        fig.tight_layout()
        _save_both(fig, figs_dir, f"6_confronto_1vs1_originale_vs_cosine_{suffix}")

    return pd.DataFrame(delta_summary_rows)


def main():
    p = argparse.ArgumentParser(description='Analisi comparativa BADGE Euclideo vs Weighted Cosine BADGE')
    p.add_argument('--results_dir', type=str, default=_DEFAULT_RESULTS_DIR,
                   help='Cartella contenente le sottocartelle degli esperimenti con metrics.csv')
    p.add_argument('--focus_alpha', type=str, default='auto',
                   help="Valore di alpha per il grafico 1-vs-1 contro l'originale ('auto' sceglie il miglior AULC, oppure es. '2.0')")
    p.add_argument('--make_zip', type=int, default=1 if _ON_KAGGLE else 0,
                   help='Se 1, crea anche un archivio .zip con tutti i CSV e grafici')
    opts = p.parse_args()

    csv_files = sorted(glob.glob(os.path.join(opts.results_dir, '*', 'metrics.csv')))
    if not csv_files:
        raise FileNotFoundError(f"Nessun file metrics.csv trovato in {opts.results_dir}/*/")

    df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
    df.to_csv(os.path.join(opts.results_dir, 'all_metrics.csv'), index=False)

    _, summary = build_summary(df)
    summary_path = os.path.join(opts.results_dir, 'summary_table.csv')
    summary.to_csv(summary_path, index=False)

    print("\n=== TABELLA RIASSUNTIVA: BADGE EUCLIDEO vs WEIGHTED COSINE BADGE ===")
    cols_show = [
        'data', 'model', 'nQuery', 'tag', 'reps',
        'final_acc_mean', 'final_f1_mean', 'AULC_mean',
        'mean_cos_dist', 'max_nb_cos_sim', 'u_gain_ratio', 'class_balance_mean', 'query_time_s',
    ]
    print(summary[cols_show].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    figs_dir = os.path.join(opts.results_dir, 'figures')
    os.makedirs(figs_dir, exist_ok=True)

    plot_per_setting(df, summary, figs_dir)
    plot_alpha_ablation(summary, figs_dir)
    delta_df = plot_direct_1vs1_vs_original(df, summary, figs_dir, opts.results_dir, focus_alpha=opts.focus_alpha)
    if len(delta_df) > 0:
        delta_df.to_csv(os.path.join(opts.results_dir, 'delta_vs_original_summary.csv'), index=False)
        print("\n=== DIFFERENZE (IN PUNTI %) RISPETTO A BADGE k-means++ ORIGINALE ===")
        print(delta_df.to_string(index=False, float_format=lambda v: f"{v:+.3f}" if isinstance(v, float) else str(v)))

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
