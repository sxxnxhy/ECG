import argparse
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def visualize_ecg_classes(csv_path='data/mitbih_train.csv', samples_per_class=5, normalize=False, output_prefix='ecg_class_visualization'):
    """Create publication-ready plots of ECG waveforms for each class.

    - Plots up to `samples_per_class` sample waveforms per class (thin lines),
      the mean waveform (thick line) and the mean +/- std shaded region.
    - Saves both PNG and PDF files with `output_prefix`.

    Inputs:
      csv_path: path to the MIT-BIH CSV (default: data/mitbih_train.csv)
      samples_per_class: how many individual traces to overlay per class
      normalize: if True, z-normalize each sample before plotting
      output_prefix: filename prefix for saved figures (PDF and PNG)

    """
    print(f"데이터 로드 중: {csv_path}")

    # helpful fallback: if the given path doesn't exist, try script-relative data/
    if not os.path.exists(csv_path):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        alt = os.path.join(script_dir, 'data', os.path.basename(csv_path))
        if os.path.exists(alt):
            csv_path = alt
            print(f"파일을 찾지 못해 대체 경로로 시도합니다: {csv_path}")
        else:
            print(f"오류: '{csv_path}' 파일을 찾을 수 없습니다.")
            print("다음 중 하나를 시도하세요: (1) CSV를 `data/mitbih_train.csv` 위치로 이동, (2) --csv로 경로 전달")
            return

    try:
        train_df = pd.read_csv(csv_path, header=None)
    except Exception as e:
        print(f"데이터 로드 중 오류 발생: {e}")
        return

    # Split features and labels
    X_train = train_df.iloc[:, :-1]
    y_train = train_df.iloc[:, -1].astype(int)

    class_map = {0: 'N', 1: 'S', 2: 'V', 3: 'F', 4: 'Q'}
    class_colors = {0: '#1f77b4', 1: '#ff7f0e', 2: '#d62728', 3: '#2ca02c', 4: '#9467bd'}

    print("클래스별 샘플 파형 생성 중... (publication-quality)")

    # Matplotlib / seaborn styling for publication
    sns.set(style='whitegrid')
    plt.rcParams.update({
        'font.size': 12,
        'axes.titlesize': 14,
        'axes.labelsize': 12,
        'legend.fontsize': 10,
        'figure.dpi': 200,
        'figure.autolayout': False,
    })

    n_time = X_train.shape[1]
    time_index = np.arange(n_time)

    fig, axes = plt.subplots(5, 1, figsize=(8, 10), sharex=True)

    for class_id, class_name in class_map.items():
        ax = axes[class_id]
        idx = np.where(y_train == class_id)[0]
        if idx.size == 0:
            print(f"경고: Class {class_id}({class_name})에 대한 데이터가 없습니다.")
            ax.set_visible(False)
            continue

        # sample up to requested traces (choose first, or you could random.sample)
        sel = idx[:samples_per_class]
        traces = X_train.iloc[sel].to_numpy(dtype=float)

        if normalize:
            # z-normalize each trace individually
            traces = (traces - traces.mean(axis=1, keepdims=True)) / (traces.std(axis=1, keepdims=True) + 1e-8)

        mean_trace = traces.mean(axis=0)
        std_trace = traces.std(axis=0)

        # plot individual traces
        for t in traces:
            ax.plot(time_index, t, color=class_colors[class_id], linewidth=0.8, alpha=0.25)

        # mean and shaded std
        ax.plot(time_index, mean_trace, color=class_colors[class_id], linewidth=2.2, label=f"Mean ({class_name})")
        ax.fill_between(time_index, mean_trace - std_trace, mean_trace + std_trace, color=class_colors[class_id], alpha=0.15)

        ax.set_ylabel('Amplitude')
        ax.set_title(f"Class {class_id}: {class_name}", loc='left', fontweight='bold')
        ax.grid(axis='x', linestyle='--', alpha=0.5)
        sns.despine(ax=ax, left=True)

    axes[-1].set_xlabel('Time (sample index)')
    fig.suptitle('MIT-BIH Arrhythmia — Sample ECG Waveforms by Class', fontsize=16, y=1.02, fontweight='bold')
    fig.tight_layout()

    out_png = f"{output_prefix}.png"
    out_pdf = f"{output_prefix}.pdf"
    try:
        fig.savefig(out_png, dpi=300, bbox_inches='tight')
        fig.savefig(out_pdf, bbox_inches='tight')
        print(f"시각화가 완료되었습니다. 파일로 저장됨: {out_png}, {out_pdf}")
    except Exception as e:
        print(f"이미지 저장 중 오류: {e}")


def _parse_args():
    p = argparse.ArgumentParser(description='Publication-quality ECG class visualizer')
    p.add_argument('--csv', type=str, default='data/mitbih_train.csv', help='Path to mitbih_train.csv')
    p.add_argument('--samples-per-class', type=int, default=5, help='Number of traces to overlay per class')
    p.add_argument('--normalize', action='store_true', help='Z-normalize each trace before plotting')
    p.add_argument('--output-prefix', type=str, default='ecg_class_visualization', help='Output filename prefix (png/pdf)')
    return p.parse_args()


if __name__ == '__main__':
    args = _parse_args()
    visualize_ecg_classes(csv_path=args.csv, samples_per_class=args.samples_per_class, normalize=args.normalize, output_prefix=args.output_prefix)