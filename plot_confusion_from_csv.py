"""Plot confusion matrix CSV files as heatmap PNGs.

This script reads one or more CSV files that contain confusion matrices
(expected format is a square table with row/index labels and column headers)
and saves a PNG heatmap next to each CSV (same basename, .png).

Usage examples:
    # plot a single file
    python code/ECG/plot_confusion_from_csv.py /path/to/ResNet1D_confusion_seed42.csv

    # plot all confusion CSVs in models dir
    python code/ECG/plot_confusion_from_csv.py code/ECG/models/*.csv

The script prefers seaborn for nicer heatmaps but falls back to matplotlib.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def infer_model_name_from_path(p: Path) -> str:
    bn = p.stem
    if '_confusion' in bn:
        return bn.split('_confusion')[0]
    if 'confusion' in bn:
        return bn.split('confusion')[0].strip('_- ')
    return bn


def read_cm_csv(path: Path):
    """Read confusion matrix CSV into (cm_array, labels).

    Handles files with index/column labels (pd.read_csv index_col=0) and
    fallback to numpy.loadtxt for raw numeric CSVs.
    """
    try:
        df = pd.read_csv(path, index_col=0)
        # If dataframe is square, assume proper format
        if df.shape[0] == df.shape[1]:
            labels = list(df.columns.astype(str))
            cm = df.values.astype(int)
            return cm, labels
        # else fall back
    except Exception:
        pass
    # fallback: try loading without header
    try:
        arr = np.loadtxt(path, delimiter=',')
        if arr.ndim == 2 and arr.shape[0] == arr.shape[1]:
            labels = [str(i) for i in range(arr.shape[0])]
            return arr.astype(int), labels
    except Exception:
        pass
    raise ValueError(f"Could not parse confusion matrix CSV: {path}")


def plot_and_save(cm, labels, out_png: Path, normalize=True, cmap='Blues'):
    import numpy as _np
    try:
        import seaborn as sns
        use_seaborn = True
    except Exception:
        use_seaborn = False

    cm = _np.asarray(cm)
    if normalize:
        with _np.errstate(all='ignore'):
            cm_plot = cm.astype('float') / (cm.sum(axis=1)[:, None] + 1e-12)
    else:
        cm_plot = cm

    plt.figure(figsize=(6, 5))
    if use_seaborn:
        sns.heatmap(cm_plot, annot=True, fmt='.2f' if normalize else 'd', cmap=cmap,
                    xticklabels=labels, yticklabels=labels)
    else:
        plt.imshow(cm_plot, interpolation='nearest', cmap=cmap)
        plt.colorbar()
        ticks = range(len(labels))
        plt.xticks(ticks, labels, rotation=45)
        plt.yticks(ticks, labels)
        # overlay text
        for i in range(cm_plot.shape[0]):
            for j in range(cm_plot.shape[1]):
                val = cm_plot[i, j]
                if normalize:
                    txt = f"{val:.2f}"
                else:
                    txt = f"{int(cm[i, j])}"
                plt.text(j, i, txt, ha='center', va='center', color='white' if cm_plot.max() > 0.5 else 'black')

    plt.ylabel('True label')
    plt.xlabel('Predicted label')

    # Title based on out_png name (model name)
    try:
        model_name = infer_model_name_from_path(out_png)
        title = f"Confusion Matrix for {model_name}" + (" (normalized)" if normalize else "")
    except Exception:
        title = 'Confusion Matrix' + (" (normalized)" if normalize else "")
    plt.title(title)
    plt.tight_layout()
    try:
        plt.savefig(out_png, dpi=300)
    except Exception as e:
        print(f"Warning: failed to save {out_png}: {e}")
    plt.close()


def main(paths, normalize=True):
    paths = [Path(p) for p in paths]
    for p in paths:
        if not p.exists():
            print(f"Skipping missing path: {p}")
            continue
        try:
            cm, labels = read_cm_csv(p)
        except Exception as e:
            print(f"Failed to read {p}: {e}")
            continue

        out_png = p.with_suffix('.png')
        plot_and_save(cm, labels, out_png, normalize=normalize)
        print(f"Saved heatmap: {out_png}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Plot confusion matrix CSV(s) to PNG heatmaps')
    parser.add_argument('paths', nargs='+', help='One or more CSV file paths (supports globbing in shell)')
    parser.add_argument('--no-normalize', dest='normalize', action='store_false', help='Do not normalize rows; plot raw counts')
    args = parser.parse_args()
    main(args.paths, normalize=args.normalize)
