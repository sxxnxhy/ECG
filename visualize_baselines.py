import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def annotate_bars(ax, bars, fmt="{:.3f}"):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.01, fmt.format(h), ha='center', va='bottom', fontsize=9)


def plot_metrics(df, out_path):
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1', 'AUC']
    models = df['Model'].tolist()
    values = df[metrics].values

    x = np.arange(len(models))
    width = 0.14

    # prefer seaborn-whitegrid if available, otherwise fall back gracefully
    try:
        plt.style.use('seaborn-whitegrid')
    except Exception:
        try:
            plt.style.use('seaborn')
        except Exception:
            # fall back to default style
            pass
    fig, ax = plt.subplots(figsize=(10, 6))

    bars = []
    for i, m in enumerate(metrics):
        b = ax.bar(x + (i - len(metrics)/2) * width + width/2, df[m].values, width, label=m)
        bars.append(b)

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=25, fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('Score')
    ax.set_title('Baseline comparison — classification metrics')
    ax.legend()

    # annotate top bars (Accuracy and F1)
    annotate_bars(ax, bars[0])
    annotate_bars(ax, bars[3])

    plt.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_train_time(df, out_path):
    # Prefer plotting inference latency if available; otherwise plot training time.
    models = df['Model'].tolist()
    if 'Latency_ms' in df.columns:
        vals = df['Latency_ms'].values
        ylabel = 'Latency (ms)'
        title = 'Inference latency per model'
        fmt = "{:.2f}"
    elif 'TrainTime_s' in df.columns:
        vals = df['TrainTime_s'].values
        ylabel = 'Training time (s)'
        title = 'Training time per model'
        fmt = "{:.1f}"
    else:
        print('No TrainTime_s or Latency_ms column found in dataframe; skipping time plot')
        return

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(range(len(models)), vals, color='cornflowerblue', edgecolor='black')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, rotation=25)
    annotate_bars(ax, bars, fmt=fmt)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main():
    base = os.path.dirname(__file__)
    csv_path = os.path.join(base, 'models', 'baseline_results.csv')
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Results CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    out_dir = os.path.join(base, 'models')
    os.makedirs(out_dir, exist_ok=True)

    plot_metrics(df, os.path.join(out_dir, 'baseline_metrics.png'))
    plot_train_time(df, os.path.join(out_dir, 'baseline_train_time.png'))

    print('Saved plots:')
    print(' -', os.path.join(out_dir, 'baseline_metrics.png'))
    print(' -', os.path.join(out_dir, 'baseline_train_time.png'))


if __name__ == '__main__':
    main()
