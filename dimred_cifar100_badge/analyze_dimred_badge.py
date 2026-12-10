"""
Script di analisi e generazione grafici per lo studio sulla riduzione dimensionale
di BADGE su CIFAR-100 (Exact vs Top-m vs Matrix-Free PCA).

Genera:
  - all_metrics.csv, summary_table.csv, delta_vs_exact_summary.csv
  - Grafico 1: Learning Curves CIFAR-100 (Top-1 Accuracy, Top-5 Accuracy, Macro-F1)
  - Grafico 2: Differenze Delta vs BADGE_Exact (per round + AULC / Final Top-1 / Final Top-5)
  - Grafico 3: Dimensionalita' Intrinseca (Varianza Spiegata PCA) + Fedelta' delle Distanze
  - Grafico 4: Scalabilita' Computazionale (Tempi Query scomposti, Benchmark RAM/Tempi vs Naive 2020, Tempo vs AULC)
  - Grafico 5: Copertura delle 100 Classi, Class Balance e Query Error Rate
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
_DEFAULT_RESULTS_DIR = '/kaggle/working/dimred_results' if _ON_KAGGLE else 'dimred_results'


def _sort_tags(sub_df):
    meta = sub_df[['tag', 'method', 'param_val']].drop_duplicates().copy()
    m_ord = {'exact': 0, 'top_m': 1, 'pca': 2}
    meta['m_rank'] = meta['method'].map(lambda m: m_ord.get(m, 9))
    meta = meta.sort_values(['m_rank', 'param_val', 'tag'])
    return list(meta['tag'])


def _styles_for_tags(ordered_tags, sub_df):
    meta = sub_df[['tag', 'method', 'param_val']].drop_duplicates().set_index('tag')
    top_tags = [t for t in ordered_tags if meta.loc[t, 'method'] == 'top_m']
    pca_tags = [t for t in ordered_tags if meta.loc[t, 'method'] == 'pca']

    top_colors = plt.cm.Oranges(np.linspace(0.45, 0.88, max(len(top_tags), 1)))
    pca_colors = plt.cm.Blues(np.linspace(0.50, 0.90, max(len(pca_tags), 1)))

    styles = {}
    ti, pi = 0, 0
    for t in ordered_tags:
        m = meta.loc[t, 'method']
        pv = int(meta.loc[t, 'param_val'])
        if m == 'exact':
            styles[t] = {
                'color': '#111111', 'linestyle': '--', 'marker': 's', 'linewidth': 2.6, 'zorder': 10,
                'label': 'BADGE Exact (12.800 dim)',
            }
        elif m == 'top_m':
            styles[t] = {
                'color': top_colors[ti], 'linestyle': '-', 'marker': '^', 'linewidth': 2.0, 'zorder': 6,
                'label': f'Top-{pv} classi',
            }
            ti += 1
        elif m == 'pca':
            styles[t] = {
                'color': pca_colors[pi], 'linestyle': '-', 'marker': 'o', 'linewidth': 2.1, 'zorder': 7,
                'label': f'PCA (p={pv})',
            }
            pi += 1
        else:
            styles[t] = {'color': '#7f7f7f', 'linestyle': '-', 'marker': 'o', 'linewidth': 2.0, 'zorder': 5, 'label': t}
    return styles


def _save_both(fig, figs_dir, stem):
    fig.savefig(os.path.join(figs_dir, f"{stem}.pdf"), bbox_inches='tight')
    fig.savefig(os.path.join(figs_dir, f"{stem}.png"), dpi=160, bbox_inches='tight')
    plt.close(fig)


def build_summary(df):
    trapz_fn = getattr(np, 'trapezoid', getattr(np, 'trapz', None))
    rep_rows = []
    grp_cols = ['data', 'nQuery', 'tag', 'method', 'param_val', 'rep']

    for keys, g in df.groupby(grp_cols):
        data, nq, tag, method, pval, rep = keys
        g = g.sort_values('n_labeled')
        x = g['n_labeled'].values
        y1 = g['top1_acc'].values
        y5 = g['top5_acc'].values
        aulc1 = float(trapz_fn(y1, x) / (x[-1] - x[0])) if len(x) > 1 and x[-1] > x[0] else float(y1[-1])
        aulc5 = float(trapz_fn(y5, x) / (x[-1] - x[0])) if len(x) > 1 and x[-1] > x[0] else float(y5[-1])
        gq = g[g['round'] > 0]

        rep_rows.append({
            'data': data,
            'nQuery': int(nq),
            'tag': tag,
            'method': method,
            'param_val': int(pval),
            'rep': int(rep),
            'effective_dim': int(gq['effective_dim'].iloc[0]) if len(gq) else 0,
            'final_top1': float(y1[-1]),
            'final_top5': float(y5[-1]),
            'final_f1': float(g['f1_macro'].iloc[-1]),
            'final_loss': float(g['test_loss'].iloc[-1]),
            'AULC_top1': aulc1,
            'AULC_top5': aulc5,
            'query_time_s': float(gq['query_time_s'].mean()) if len(gq) else 0.0,
            'embed_time_s': float(gq['embed_time_s'].mean()) if len(gq) else 0.0,
            'proj_time_s': float(gq['proj_time_s'].mean()) if len(gq) else 0.0,
            'kmeans_time_s': float(gq['kmeans_time_s'].mean()) if len(gq) else 0.0,
            'dist_spearman': float(gq['dist_corr_spearman'].mean()) if len(gq) else np.nan,
            'dist_rel_err': float(gq['dist_rel_error'].mean()) if len(gq) else np.nan,
            'pca_evr': float(gq['pca_explained_var_ratio'].mean()) if len(gq) else np.nan,
            'unique_classes': float(gq['batch_unique_classes'].mean()) if len(gq) else np.nan,
            'class_balance': float(gq['batch_class_balance'].mean()) if len(gq) else np.nan,
            'query_err': float(gq['query_error_rate'].mean()) if len(gq) else np.nan,
        })

    rep_df = pd.DataFrame(rep_rows)

    def _se(s):
        return float(s.std(ddof=1) / np.sqrt(len(s))) if len(s) > 1 else 0.0

    m_ord = {'exact': 0, 'top_m': 1, 'pca': 2}
    agg_rows = []
    for (data, nq, tag, method, pval), g in rep_df.groupby(['data', 'nQuery', 'tag', 'method', 'param_val']):
        agg_rows.append({
            '_m_rank': m_ord.get(method, 9),
            'data': data,
            'nQuery': int(nq),
            'tag': tag,
            'method': method,
            'param_val': int(pval),
            'effective_dim': int(g['effective_dim'].iloc[0]),
            'reps': int(len(g)),
            'final_top1_mean': float(g['final_top1'].mean()),
            'final_top1_se': _se(g['final_top1']),
            'final_top5_mean': float(g['final_top5'].mean()),
            'final_top5_se': _se(g['final_top5']),
            'final_f1_mean': float(g['final_f1'].mean()),
            'AULC_top1_mean': float(g['AULC_top1'].mean()),
            'AULC_top1_se': _se(g['AULC_top1']),
            'AULC_top5_mean': float(g['AULC_top5'].mean()),
            'query_time_s': float(g['query_time_s'].mean()),
            'query_time_se': _se(g['query_time_s']),
            'proj_time_s': float(g['proj_time_s'].mean()),
            'kmeans_time_s': float(g['kmeans_time_s'].mean()),
            'dist_spearman': float(g['dist_spearman'].mean()),
            'dist_rel_err': float(g['dist_rel_err'].mean()),
            'pca_evr': float(g['pca_evr'].mean()) if g['pca_evr'].notna().any() else np.nan,
            'unique_classes_mean': float(g['unique_classes'].mean()),
            'class_balance_mean': float(g['class_balance'].mean()),
            'query_err_mean': float(g['query_err'].mean()),
        })

    summary = pd.DataFrame(agg_rows).sort_values(['data', 'nQuery', '_m_rank', 'param_val']).drop(columns=['_m_rank'])
    return rep_df, summary


def build_delta_vs_exact(summary):
    rows = []
    for (data, nq), g in summary.groupby(['data', 'nQuery']):
        ex_rows = g[g['method'] == 'exact']
        base = ex_rows.iloc[0] if len(ex_rows) > 0 else g.iloc[0]
        for _, r in g.iterrows():
            rows.append({
                'data': data,
                'nQuery': int(nq),
                'tag': r['tag'],
                'effective_dim': int(r['effective_dim']),
                'final_top1': float(r['final_top1_mean']),
                'delta_top1_pp': float((r['final_top1_mean'] - base['final_top1_mean']) * 100.0),
                'final_top5': float(r['final_top5_mean']),
                'delta_top5_pp': float((r['final_top5_mean'] - base['final_top5_mean']) * 100.0),
                'AULC_top1': float(r['AULC_top1_mean']),
                'delta_AULC_pp': float((r['AULC_top1_mean'] - base['AULC_top1_mean']) * 100.0),
                'dist_spearman': float(r['dist_spearman']),
                'dist_rel_err': float(r['dist_rel_err']),
                'query_time_s': float(r['query_time_s']),
            })
    return pd.DataFrame(rows)


def generate_plots(df, summary, results_dir, figs_dir):
    bm_path = os.path.join(results_dir, 'benchmark_scalability.csv')
    bm_df = pd.read_csv(bm_path) if os.path.exists(bm_path) else None

    for (data, nq), g_sum in summary.groupby(['data', 'nQuery']):
        g_df = df[(df['data'] == data) & (df['nQuery'] == nq)]
        ordered = _sort_tags(g_df)
        styles = _styles_for_tags(ordered, g_df)
        suffix = f"{data}_q{nq}"
        n_cls = int(g_df['n_classes'].iloc[0])

        def _plot_curve(ax, col, ylab, ttl, only_query=False):
            src = g_df[g_df['round'] > 0] if only_query else g_df
            for t in ordered:
                st = styles[t]
                gt = src[src['tag'] == t]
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
                    color=st['color'], alpha=0.14, zorder=st['zorder'] - 1,
                )
            ax.set_title(ttl)
            ax.set_xlabel('# Etichette acquisite')
            ax.set_ylabel(ylab)
            ax.grid(True, linestyle='--', alpha=0.5)

        # --- GRAFICO 1: Learning Curves (Top-1, Top-5, Macro-F1) ---
        fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2))
        _plot_curve(axes[0], 'top1_acc', 'Top-1 Test Accuracy', f'Top-1 Accuracy ({data})')
        _plot_curve(axes[1], 'top5_acc', 'Top-5 Test Accuracy', f'Top-5 Accuracy ({data})')
        _plot_curve(axes[2], 'f1_macro', 'Macro F1-Score', f'Macro F1-Score ({data})')
        axes[0].legend(fontsize=8.5)
        fig.suptitle(f"Riduzione Dimensionale BADGE su {data} (K={n_cls}, nQuery={nq})", fontsize=13.5)
        fig.tight_layout()
        _save_both(fig, figs_dir, f"1_learning_curves_{suffix}")

        # --- GRAFICO 2: Differenze Delta vs BADGE_Exact ---
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
        ex_df = g_df[g_df['method'] == 'exact']
        if len(ex_df) > 0:
            ex_curve = ex_df.groupby('n_labeled')['top1_acc'].mean()
            for t in ordered:
                if t == ex_df['tag'].iloc[0]:
                    continue
                st = styles[t]
                c_curve = g_df[g_df['tag'] == t].groupby('n_labeled')['top1_acc'].mean()
                common = sorted(set(ex_curve.index).intersection(set(c_curve.index)))
                if common:
                    d_pp = (c_curve.loc[common].values - ex_curve.loc[common].values) * 100.0
                    axes[0].plot(common, d_pp, color=st['color'], marker=st['marker'], linewidth=2.0, label=st['label'])
            axes[0].axhline(0.0, color='black', linestyle='--', linewidth=1.2, label='BADGE Exact (0%)')
            axes[0].set_title('\u0394 Top-1 Accuracy per Round rispetto a BADGE Exact')
            axes[0].set_xlabel('# Etichette acquisite')
            axes[0].set_ylabel('\u0394 Top-1 Accuracy (punti %)')
            axes[0].grid(True, linestyle='--', alpha=0.5)
            axes[0].legend(fontsize=8.5)

        ex_sum = g_sum[g_sum['method'] == 'exact']
        other_sum = g_sum[g_sum['method'] != 'exact']
        if len(ex_sum) > 0 and len(other_sum) > 0:
            b = ex_sum.iloc[0]
            x_b = np.arange(len(other_sum))
            w = 0.27
            d_aulc = (other_sum['AULC_top1_mean'].values - float(b['AULC_top1_mean'])) * 100.0
            d_t1 = (other_sum['final_top1_mean'].values - float(b['final_top1_mean'])) * 100.0
            d_t5 = (other_sum['final_top5_mean'].values - float(b['final_top5_mean'])) * 100.0
            axes[1].bar(x_b - w, d_aulc, width=w, color='#1f77b4', edgecolor='black', label='\u0394 AULC Top-1 (pp)')
            axes[1].bar(x_b, d_t1, width=w, color='#ff7f0e', edgecolor='black', label='\u0394 Final Top-1 (pp)')
            axes[1].bar(x_b + w, d_t5, width=w, color='#2ca02c', edgecolor='black', label='\u0394 Final Top-5 (pp)')
            axes[1].axhline(0.0, color='black', linestyle='--', linewidth=1.1)
            axes[1].set_xticks(x_b)
            axes[1].set_xticklabels([styles[t]['label'] for t in other_sum['tag']], rotation=20, ha='right')
            axes[1].set_title('Variazione Globale rispetto a BADGE Exact (12.800 dim)')
            axes[1].set_ylabel('Differenza (punti percentuali %)')
            axes[1].grid(True, axis='y', linestyle='--', alpha=0.5)
            axes[1].legend(fontsize=8.5)

        fig.tight_layout()
        _save_both(fig, figs_dir, f"2_delta_vs_exact_{suffix}")

        # --- GRAFICO 3: Varianza Spiegata PCA + Fedelta' delle Distanze ---
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
        spec_files = sorted(glob.glob(os.path.join(results_dir, f"{data}_*PCA*_rep*", 'variance_spectrum.npy')))
        if spec_files:
            # Prende lo spettro piu' lungo (es. PCA_256) e media sui round/repliche
            loaded = [np.load(f) for f in spec_files]
            max_cols = max(a.shape[1] for a in loaded)
            longest = [a for a in loaded if a.shape[1] == max_cols]
            mean_spec = np.mean(np.concatenate(longest, axis=0), axis=0)
            cum_evr = np.cumsum(mean_spec) * 100.0
            ks = np.arange(1, len(cum_evr) + 1)
            axes[0].plot(ks, cum_evr, color='#1f77b4', linewidth=2.4)
            for p_mark in (64, 128, 256):
                if p_mark <= len(cum_evr):
                    val = cum_evr[p_mark - 1]
                    axes[0].axvline(p_mark, color='#d62728', linestyle='--', alpha=0.65)
                    axes[0].scatter([p_mark], [val], color='#d62728', zorder=6)
                    axes[0].annotate(f"p={p_mark}: {val:.1f}%", (p_mark, val),
                                     textcoords='offset points', xytext=(6, -12), fontsize=9, fontweight='bold')
            axes[0].set_title(f'Varianza Spiegata Cumulativa PCA in R^{{{n_cls*128}}} ({data})')
            axes[0].set_xlabel('Numero componenti principali p')
            axes[0].set_ylabel('Varianza totale spiegata (%)')
            axes[0].set_ylim(0, 105)
            axes[0].grid(True, linestyle='--', alpha=0.5)
        else:
            axes[0].text(0.5, 0.5, 'Nessun variance_spectrum.npy PCA trovato', ha='center', va='center')
            axes[0].axis('off')

        g_sum_ord = g_sum.set_index('tag').loc[ordered].reset_index()
        x_p = np.arange(len(g_sum_ord))
        w = 0.36
        axes[1].bar(x_p - w / 2, g_sum_ord['dist_spearman'], width=w, color='#1f77b4', edgecolor='black',
                    label='Correlazione Spearman (\u2191 meglio)')
        axes[1].bar(x_p + w / 2, g_sum_ord['dist_rel_err'], width=w, color='#d62728', edgecolor='black',
                    label='Errore Relativo Distanze (\u2193 meglio)')
        axes[1].set_xticks(x_p)
        axes[1].set_xticklabels([styles[t]['label'] for t in g_sum_ord['tag']], rotation=22, ha='right', fontsize=8.5)
        axes[1].set_title('Fedelt\u00e0 Geometrica delle Distanze rispetto allo Spazio Esatto')
        axes[1].set_ylabel('Valore [0, 1]')
        axes[1].set_ylim(0, 1.08)
        axes[1].grid(True, axis='y', linestyle='--', alpha=0.5)
        axes[1].legend(fontsize=8.5)

        fig.tight_layout()
        _save_both(fig, figs_dir, f"3_intrinsic_dim_and_fidelity_{suffix}")

        # --- GRAFICO 4: Scalabilita' Computazionale (Tempi Query & Benchmark RAM) ---
        ncols_4 = 3 if bm_df is not None else 2
        fig, axes = plt.subplots(1, ncols_4, figsize=(6 * ncols_4, 5.2))

        # Pannello 1: Scomposizione tempi reali di query (Proiezione + k-means++)
        axes[0].bar(x_p, g_sum_ord['proj_time_s'], color='#ff7f0e', edgecolor='black', label='Proiezione / Sparsificazione')
        axes[0].bar(x_p, g_sum_ord['kmeans_time_s'], bottom=g_sum_ord['proj_time_s'],
                    color='#1f77b4', edgecolor='black', label='k-means++')
        axes[0].set_xticks(x_p)
        axes[0].set_xticklabels([styles[t]['label'] for t in g_sum_ord['tag']], rotation=22, ha='right', fontsize=8.5)
        axes[0].set_ylabel('Secondi medi per round')
        axes[0].set_title('Scomposizione Tempo di Query nei Round Reali')
        axes[0].grid(True, axis='y', linestyle='--', alpha=0.5)
        axes[0].legend(fontsize=8.5)

        # Pannello 2 (se presente): Micro-benchmark vs BADGE Naive Esplicito 2020
        ax_tradeoff = axes[1]
        if bm_df is not None:
            xb = np.arange(len(bm_df))
            bcols = ['#d62728' if 'Naive' in m else ('#111111' if 'Exact' in m else ('#ff7f0e' if 'Top' in m else '#1f77b4'))
                     for m in bm_df['method']]
            bars = axes[1].bar(xb, bm_df['total_query_time_s'], color=bcols, edgecolor='black', alpha=0.88)
            axes[1].set_yscale('log')
            axes[1].set_xticks(xb)
            axes[1].set_xticklabels(bm_df['method'], rotation=25, ha='right', fontsize=8.5)
            axes[1].set_ylabel('Tempo Query (secondi, scala log)')
            axes[1].set_title('Benchmark vs BADGE Naive 2020 (+ RAM allocata)')
            axes[1].grid(True, axis='y', linestyle='--', alpha=0.5)
            for bar_i, (_, br) in zip(bars, bm_df.iterrows()):
                axes[1].text(
                    bar_i.get_x() + bar_i.get_width() / 2.0,
                    bar_i.get_height() * 1.12,
                    f"{br['ram_embedding_mb']:.0f}MB",
                    ha='center', va='bottom', fontsize=8, fontweight='bold',
                )
            ax_tradeoff = axes[2]

        # Ultimo pannello: Trade-off Tempo Query vs AULC Top-1
        for _, r in g_sum_ord.iterrows():
            st = styles[r['tag']]
            ax_tradeoff.errorbar(
                r['query_time_s'], r['AULC_top1_mean'],
                xerr=r['query_time_se'], yerr=r['AULC_top1_se'],
                fmt=st['marker'], markersize=10, color=st['color'], capsize=3, label=st['label'],
            )
            ax_tradeoff.annotate(
                r['tag'].replace('BADGE_', ''),
                (r['query_time_s'], r['AULC_top1_mean']),
                textcoords='offset points', xytext=(5, 4), fontsize=8.5, fontweight='bold',
            )
        ax_tradeoff.set_title('Trade-off Tempo di Query vs AULC (Top-1)')
        ax_tradeoff.set_xlabel('Tempo query medio per round (s)  [\u2190 pi\u00f9 veloce]')
        ax_tradeoff.set_ylabel('AULC Top-1  [\u2191 pi\u00f9 accurato]')
        ax_tradeoff.grid(True, linestyle='--', alpha=0.5)

        fig.suptitle(f"Scalabilit\u00e0 Computazionale e RAM su {data} (K={n_cls})", fontsize=13.5)
        fig.tight_layout()
        _save_both(fig, figs_dir, f"4_scalability_time_ram_{suffix}")

        # --- GRAFICO 5: Copertura delle 100 Classi e Qualita' del Batch ---
        fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2))
        _plot_curve(axes[0], 'batch_unique_classes', f'Classi uniche su {n_cls}', f'Copertura Classi nel Batch (su {n_cls})', only_query=True)
        _plot_curve(axes[1], 'batch_class_balance', 'Entropia classi [0, 1]', 'Bilanciamento Classi nel Batch', only_query=True)
        _plot_curve(axes[2], 'query_error_rate', 'Frazione errata pre-retrain', 'Query Error Rate sul Batch Scelto', only_query=True)
        axes[0].legend(fontsize=8.5)
        fig.suptitle(f"Qualit\u00e0 e Copertura del Batch Selezionato su {data} (K={n_cls})", fontsize=13.5)
        fig.tight_layout()
        _save_both(fig, figs_dir, f"5_class_coverage_and_batch_{suffix}")


def main():
    p = argparse.ArgumentParser(description='Analisi Riduzione Dimensionale BADGE su CIFAR-100')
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

    delta_df = build_delta_vs_exact(summary)
    delta_df.to_csv(os.path.join(opts.results_dir, 'delta_vs_exact_summary.csv'), index=False)

    print("\n=== RIEPILOGO RIDUZIONE DIMENSIONALE BADGE vs EXACT ===")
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
