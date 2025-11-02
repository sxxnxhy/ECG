#!/usr/bin/env python3
"""Plot non-normalized confusion matrices from CSV files.

Scans a directory (default: code/ECG/models/att) for files matching
`*_confusion_*.csv`, loads them with pandas, and writes a PNG heatmap of raw counts
without row/column normalization. New files are saved alongside with suffix `_unnorm.png`.
"""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def plot_confusion(df, outpath, title=None, cmap='Blues'):
    # df: DataFrame (rows true, cols pred or vice versa depending on save)
    mat = df.values.astype(float)
    # match aesthetic of the provided example: larger title, neat ticks, centered annotations
    fig, ax = plt.subplots(figsize=(7,6))
    im = ax.imshow(mat, interpolation='nearest', cmap=cmap)

    # ticks and labels
    ax.set_xticks(np.arange(mat.shape[1]))
    ax.set_yticks(np.arange(mat.shape[0]))
    xlabels = [str(x) for x in df.columns]
    ylabels = [str(y) for y in df.index]
    ax.set_xticklabels(xlabels, fontsize=12)
    ax.set_yticklabels(ylabels, fontsize=12)
    plt.setp(ax.get_xticklabels(), rotation=0, ha='center')

    # annotate counts (integers), style similar to the sample image
    thresh = mat.max() / 2.0 if mat.max() > 0 else 0
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt = f"{int(val)}"
            ax.text(j, i, txt, ha='center', va='center', fontsize=14,
                    color='white' if val > thresh else 'black')

    ax.set_ylabel('True label', fontsize=14)
    ax.set_xlabel('Predicted label', fontsize=14)
    if title:
        ax.set_title(title, fontsize=18)

    # colorbar placed on right, similar sizing to example
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=12)

    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)

BASE_DIR = Path('code/ECG/models/att')
PATTERN = '_confusion_'


def main():
    base = BASE_DIR
    if not base.exists():
        print(f'Directory {base} not found')
        return

    csvs = sorted(p for p in base.iterdir() if p.is_file() and PATTERN in p.name and p.suffix.lower() == '.csv')
    if not csvs:
        print('No confusion CSVs found in', base)
        return

    for csv in csvs:
        try:
            df = pd.read_csv(csv, index_col=0)
        except Exception:
            # try without index col
            df = pd.read_csv(csv)
        out = csv.with_name(csv.stem + '_unnorm.png')
        title = csv.stem
        plot_confusion(df, out, title=title)
        print('Wrote', out)

if __name__ == '__main__':
    main()
