import torch
import time
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)

from fvcore.nn import parameter_count

def model_stats(model, input_size=(1, 1, 500), device='cuda'):
    """Return number of parameters (in millions). Safe for CPU-only environments."""
    # Resolve device safely
    try:
        if isinstance(device, str):
            if device.startswith('cuda') and not torch.cuda.is_available():
                device = torch.device('cpu')
            else:
                device = torch.device(device)
        elif not isinstance(device, torch.device):
            device = torch.device('cpu')
    except Exception:
        device = torch.device('cpu')

    try:
        model = model.to(device)
    except Exception:
        pass
    params = parameter_count(model)['']
    return params / 1e6

def measure_latency(model, input_size=(1, 1, 500), device='cuda', runs=50, warmup=10):
    """Measure per-inference latency (ms) for a model.

    Robust to CPU-only systems. Returns ms per inference as float, or np.nan
    if measurement could not be completed.
    """
    try:
        # Resolve device
        if isinstance(device, str):
            if device.startswith('cuda') and not torch.cuda.is_available():
                device = torch.device('cpu')
            else:
                device = torch.device(device)
        elif not isinstance(device, torch.device):
            device = torch.device('cpu')

        # Move model to device if possible
        try:
            model = model.to(device)
        except Exception:
            pass

        x = torch.randn(input_size).to(device)
        model.eval()

        def _sync():
            if device.type == 'cuda' and torch.cuda.is_available():
                torch.cuda.synchronize()

        # Warmup
        with torch.no_grad():
            for _ in range(max(1, warmup)):
                _ = model(x)
        _sync()

        start = time.perf_counter()
        with torch.no_grad():
            for _ in range(max(1, runs)):
                _ = model(x)
        _sync()
        elapsed = time.perf_counter() - start
        latency = (elapsed / max(1, runs)) * 1000.0
        return float(latency)
    except Exception as e:
        try:
            import warnings
            warnings.warn(f"measure_latency: failed to measure latency: {e}")
        except Exception:
            pass
        return float(np.nan)

def classification_metrics(y_true, y_pred, y_prob=None):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='macro')
    rec = recall_score(y_true, y_pred, average='macro')
    f1 = f1_score(y_true, y_pred, average='macro')
    cm = confusion_matrix(y_true, y_pred)
    # Specificity per class = TN / (TN + FP) approximated here via columns
    spec = np.diag(cm) / (np.sum(cm, axis=0) + 1e-6)
    spec = np.mean(spec)
    auc = roc_auc_score(y_true, y_prob, multi_class='ovr') if y_prob is not None else np.nan
    metrics = {'Accuracy': acc, 'Precision': prec, 'Recall': rec,
               'Specificity': spec, 'F1': f1, 'AUC': auc}
    # Return metrics dict and the raw confusion matrix (as numpy array)
    return metrics, cm


def save_confusion_matrix(cm, labels=None, save_path_png=None, save_csv=None, normalize=True, cmap='Blues'):
    """Save a confusion matrix as a PNG (heatmap) and optionally as a CSV of raw counts.

    Args:
        cm: 2D array-like confusion matrix (shape [num_classes, num_classes]).
        labels: list of label names (strings). If None, indices are used.
        save_path_png: path to save PNG heatmap. If None, PNG won't be saved.
        save_csv: path to save raw counts as CSV. If None, CSV won't be saved.
        normalize: whether to normalize rows (true positive rates) for plotting.
        cmap: matplotlib colormap name.
    """
    import pandas as pd
    import numpy as _np

    cm = _np.asarray(cm)
    num_classes = cm.shape[0]
    if labels is None:
        labels = [str(i) for i in range(num_classes)]

    # Save raw counts CSV if requested
    if save_csv is not None:
        try:
            pd.DataFrame(cm, index=labels, columns=labels).to_csv(save_csv)
        except Exception:
            # best-effort: ignore CSV save errors
            pass

    if save_path_png is None:
        return

    if normalize:
        with _np.errstate(all='ignore'):
            cm_plot = cm.astype('float') / (cm.sum(axis=1)[:, None] + 1e-12)
    else:
        cm_plot = cm

    try:
        import seaborn as sns
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm_plot, annot=True, fmt='.2f' if normalize else 'd', cmap=cmap,
                    xticklabels=labels, yticklabels=labels)
    except Exception:
        # Fallback if seaborn is not available
        plt.figure(figsize=(6, 5))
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
    plt.title('Confusion Matrix for' + (' (normalized)' if normalize else '') )
    plt.tight_layout()
    try:
        plt.savefig(save_path_png, dpi=300)
    except Exception:
        pass
    plt.close()

def plot_metrics(metrics, save_path="metrics_plot.png", font_name="Arial", font_size=14):
    import matplotlib.pyplot as plt

    plt.rcParams['font.family'] = font_name
    plt.rcParams['font.size'] = font_size

    names = list(metrics.keys())
    values = list(metrics.values())
    plt.figure(figsize=(8,5))
    plt.barh(names, values, color='skyblue', edgecolor='black')
    plt.title("Classification Metrics", fontsize=font_size + 2, fontweight='bold')
    plt.xlabel("Score", fontsize=font_size)
    for i, v in enumerate(values):
        plt.text(v + 0.01, i, f"{v:.3f}", va='center', fontsize=font_size - 1)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()