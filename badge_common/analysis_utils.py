"""
Utility condivise per l'aggregazione dei risultati CSV e il salvataggio dei grafici
negli script analyze_*.py delle tre cartelle sperimentali.
"""

import glob
import os
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ON_KAGGLE = os.path.exists('/kaggle/working')
_TRAPZ_FN = getattr(np, 'trapezoid', getattr(np, 'trapz', None))


def default_results_dir(folder_name):
    return os.path.join('/kaggle/working', folder_name) if ON_KAGGLE else folder_name


def compute_aulc(x, y):
    """Area normalizzata sotto la learning curve (AULC)."""
    if len(x) > 1 and x[-1] > x[0]:
        return float(_TRAPZ_FN(y, x) / (x[-1] - x[0]))
    return float(y[-1])


def standard_error(series):
    """Errore standard della media (SE) sulle repliche."""
    return float(series.std(ddof=1) / np.sqrt(len(series))) if len(series) > 1 else 0.0


def save_figure_both(fig, figs_dir, stem, dpi=160):
    """Salva la figura in formato vettoriale PDF e raster PNG e libera la memoria."""
    fig.savefig(os.path.join(figs_dir, f"{stem}.pdf"), bbox_inches='tight')
    fig.savefig(os.path.join(figs_dir, f"{stem}.png"), dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def load_experiment_metrics(results_dir):
    """Carica tutti i metrics.csv nelle sottocartelle di results_dir e salva all_metrics.csv."""
    csv_files = sorted(glob.glob(os.path.join(results_dir, '*', 'metrics.csv')))
    if not csv_files:
        raise FileNotFoundError(f"Nessun file metrics.csv trovato in {results_dir}/*/")
    df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
    df.to_csv(os.path.join(results_dir, 'all_metrics.csv'), index=False)
    return df


def plot_mean_se_band(
    ax,
    df,
    col,
    ordered_items,
    style_lookup,
    ylabel,
    title,
    x_col='n_labeled',
    xlabel='# Etichette acquisite',
    only_query_rounds=False,
    markersize=4.5,
    fill_alpha=0.15,
):
    """
    Traccia curve media +/- errore standard per ciascun elemento in ordered_items.
    - ordered_items: lista di tag oppure di tuple (key, tag).
    - style_lookup: dict[tag -> style] oppure callable(item) -> style.
    """
    src = df[df['round'] > 0] if only_query_rounds else df
    for item in ordered_items:
        tag = item[1] if isinstance(item, tuple) else item
        st = style_lookup(item) if callable(style_lookup) else style_lookup[tag]
        gt = src[src['tag'] == tag]
        if len(gt) == 0:
            continue
        s = gt.groupby(x_col)[col].agg(['mean', 'std', 'count']).reset_index()
        se = s['std'].fillna(0.0) / np.sqrt(s['count'])
        ax.plot(
            s[x_col], s['mean'],
            color=st['color'], linestyle=st['linestyle'], marker=st['marker'],
            markersize=markersize, linewidth=st['linewidth'], zorder=st['zorder'], label=st['label'],
        )
        ax.fill_between(
            s[x_col], s['mean'] - se, s['mean'] + se,
            color=st['color'], alpha=fill_alpha, zorder=st['zorder'] - 1,
        )
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle='--', alpha=0.5)


def finalize_analysis_output(results_dir, figs_dir, make_zip=0):
    """Stampa l'elenco dei grafici generati e crea opzionalmente l'archivio .zip scaricabile."""
    generated = sorted(glob.glob(os.path.join(figs_dir, '*.pdf')))
    print(f"\nGenerati {len(generated)} grafici (in PDF + PNG) in: {figs_dir}")
    for g in generated:
        print(" -", os.path.basename(g))

    if make_zip:
        abs_dir = os.path.abspath(results_dir)
        zip_base = os.path.join(os.path.dirname(abs_dir), os.path.basename(abs_dir) + '_all')
        zip_path = shutil.make_archive(zip_base, 'zip', results_dir)
        print("Archivio ZIP pronto per il download:", zip_path)
