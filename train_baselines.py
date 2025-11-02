import os
import config as cfg
import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import random

from dataset import get_supervised_loaders, preprocess_data
import metrics as metrics_lib
from baseline_models import ResNet1D, EfficientNet1D, LSTMClassifier, CNNLSTM, TransformerEncoder1D


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    total = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * x.size(0)
        total += x.size(0)
    return running_loss / (total + 1e-12)


def evaluate(model, loader, device):
    model.eval()
    ys = []
    yps = []
    yprobs = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = np.argmax(probs, axis=1)
            ys.append(y.numpy())
            yps.append(preds)
            yprobs.append(probs)
    y_true = np.concatenate(ys, axis=0)
    y_pred = np.concatenate(yps, axis=0)
    y_prob = np.concatenate(yprobs, axis=0)
    # classification_metrics now returns (metrics_dict, confusion_matrix)
    metrics, cm = metrics_lib.classification_metrics(y_true, y_pred, y_prob)
    return metrics, cm, y_true, y_pred, y_prob


def get_models(num_classes):
    # Return the requested baseline set in a fixed order (no TCNAttention)
    return {
        'ResNet1D': ResNet1D(in_channels=1, num_classes=num_classes),
        'EfficientNet1D': EfficientNet1D(in_channels=1, num_classes=num_classes),
        'LSTM': LSTMClassifier(in_channels=1, num_classes=num_classes),
        'CNN-LSTM': CNNLSTM(in_channels=1, num_classes=num_classes),
        'Transformer1D': TransformerEncoder1D(in_channels=1, num_classes=num_classes)
    }


def main():
    # Load runtime settings from config module (no CLI args)
    use_cpu = getattr(cfg, 'USE_CPU', False)
    train_csv = getattr(cfg, 'TRAIN_CSV', 'data/mitbih_train.csv')
    test_csv = getattr(cfg, 'TEST_CSV', 'data/mitbih_test.csv')
    batch_size = getattr(cfg, 'BATCH_SIZE', 128)
    epochs = getattr(cfg, 'EPOCHS', 5)
    lr = getattr(cfg, 'LR', 1e-3)
    save_dir = getattr(cfg, 'SAVE_DIR', 'code/ECG/models/att')
    use_class_weight = getattr(cfg, 'USE_CLASS_WEIGHT', False)
    use_sampler = getattr(cfg, 'USE_SAMPLER', False)
    seed = getattr(cfg, 'SEED', None)

    device = torch.device('cuda' if torch.cuda.is_available() and not use_cpu else 'cpu')
    print(f"Using device: {device}")

    # Make relative paths relative to this script
    root = os.path.dirname(__file__)
    if not os.path.isabs(train_csv):
        train_csv = os.path.normpath(os.path.join(root, train_csv))
    if not os.path.isabs(test_csv):
        test_csv = os.path.normpath(os.path.join(root, test_csv))
    if not os.path.isabs(save_dir):
        save_dir = os.path.normpath(os.path.join(root, save_dir))

    # Seed RNGs if provided
    if seed is not None:
        try:
            SEED = int(seed)
        except Exception:
            SEED = None
    else:
        SEED = None
    if SEED is not None:
        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)
        np.random.seed(SEED)
        random.seed(SEED)

    # Always run preprocessing/balancing to ensure balanced splits are used
    try:
        print("Running preprocess_data() to create balanced splits...")
        preprocess_data(train_csv, test_csv, cfg)
        # override CSV paths to use the generated balanced splits
        splits_dir = os.path.normpath(os.path.join(os.path.dirname(__file__), 'data'))
        train_csv = os.path.join(splits_dir, 'train_split.csv')
        test_csv = os.path.join(splits_dir, 'test_split.csv')
        print(f"Using balanced splits: {train_csv}, {test_csv}")
    except Exception as e:
        print(f"Warning: preprocess_data failed, falling back to provided CSVs. Error: {e}")

    # Optionally build loaders with a WeightedRandomSampler to balance mini-batches
    if use_sampler:
        from dataset import ECGSupervisedDataset
        from torch.utils.data import DataLoader, WeightedRandomSampler

        train_dataset = ECGSupervisedDataset(train_csv)
        test_dataset = ECGSupervisedDataset(test_csv)

        df_counts = pd.read_csv(train_csv)['class'].value_counts().to_dict()
        total = sum(df_counts.values())
        num_cls = max(df_counts.keys()) + 1
        class_weights = {c: total / (num_cls * df_counts.get(c, 1)) for c in range(num_cls)}

        sample_weights = [class_weights[int(int(lbl))] for lbl in train_dataset.labels.numpy()]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    else:
        train_loader, test_loader = get_supervised_loaders(train_csv, test_csv, batch_size=batch_size)

    # infer number of classes from a batch
    for _, labels in train_loader:
        num_classes = int(labels.max().item() + 1)
        break

    models = get_models(num_classes)

    os.makedirs(save_dir, exist_ok=True)

    results = []

    for name, model in models.items():
        print(f"\n=== Training {name} ===")
        model = model.to(device)

        # optionally compute and apply class weights for CrossEntropyLoss
        if use_class_weight:
            try:
                df_train_counts = pd.read_csv(train_csv)['class'].value_counts().to_dict()
                total = sum(df_train_counts.values())
                num_cls = max(df_train_counts.keys()) + 1
                weights = [total / (num_cls * df_train_counts.get(c, 1)) for c in range(num_cls)]
                weight_t = torch.tensor(weights, dtype=torch.float32).to(device)
                criterion = nn.CrossEntropyLoss(weight=weight_t)
                print(f"Using class-weighted CrossEntropyLoss with weights: {weights}")
            except Exception as e:
                print(f"Could not compute class weights, falling back to unweighted loss: {e}")
                criterion = nn.CrossEntropyLoss()
        else:
            criterion = nn.CrossEntropyLoss()

        optimizer = optim.Adam(model.parameters(), lr=lr)

        start_time = time.time()
        for epoch in range(1, epochs + 1):
            loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
            if epoch % max(1, epochs // 5) == 0 or epoch == epochs:
                print(f"{name} Epoch {epoch}/{epochs} - loss: {loss:.4f}")

        elapsed = time.time() - start_time
        print(f"Training finished ({elapsed:.1f}s). Evaluating...")

        metrics, cm, y_true, y_pred, y_prob = evaluate(model, test_loader, device)

        # Save confusion matrix PNG and CSV for this model+seed
        try:
            seed_suffix = f"_seed{SEED}" if SEED is not None else ""
            cm_png = os.path.join(save_dir, f"{name}_confusion{seed_suffix}.png")
            cm_csv = os.path.join(save_dir, f"{name}_confusion{seed_suffix}.csv")
            labels = [str(i) for i in range(num_classes)]
            metrics_lib.save_confusion_matrix(cm, labels=labels, save_path_png=cm_png, save_csv=cm_csv, normalize=True)
        except Exception:
            pass

        # classification report (best-effort)
        try:
            from sklearn.metrics import classification_report
            report = classification_report(y_true, y_pred, digits=4)
            report_path = os.path.join(save_dir, f"{name}_report{seed_suffix}.txt")
            with open(report_path, 'w') as fh:
                fh.write(f"Test Accuracy: {metrics.get('Accuracy', 0):.4f}\n\n")
                fh.write(report)
                fh.write('\n\nConfusion Matrix:\n')
                fh.write(str(cm))
            print(f"Metrics saved in {save_dir}")
        except Exception:
            pass

        # add per-class metrics (precision/recall/f1/support) to the metrics dict
        try:
            from sklearn.metrics import precision_recall_fscore_support
            prfs = precision_recall_fscore_support(y_true, y_pred, labels=list(range(num_classes)), zero_division=0)
            precisions, recalls, f1s, supports = prfs
            for i in range(num_classes):
                metrics[f'precision_{i}'] = float(precisions[i])
                metrics[f'recall_{i}'] = float(recalls[i])
                metrics[f'f1_{i}'] = float(f1s[i])
                metrics[f'support_{i}'] = int(supports[i])
            cm_tot = cm.sum()
            for i in range(num_classes):
                tp = int(cm[i, i])
                fp = int(cm[:, i].sum() - tp)
                fn = int(cm[i, :].sum() - tp)
                tn = int(cm_tot - tp - fp - fn)
                denom = (tn + fp)
                spec_i = float(tn / denom) if denom > 0 else 0.0
                metrics[f'specificity_{i}'] = spec_i
        except Exception:
            pass

        metrics['Model'] = name
        metrics['TrainTime_s'] = elapsed
        # Measure inference latency (ms) using metrics default runs
        try:
            latency_ms = metrics_lib.measure_latency(model, input_size=(1,1,500), device=str(device))
            metrics['Latency_ms'] = float(latency_ms)
            print(f"Measured latency: {latency_ms:.3f} ms")
        except Exception:
            metrics['Latency_ms'] = float('nan')

        results.append(metrics)

        # save model state_dict
        try:
            model_path = os.path.join(save_dir, f"{name}.pth")
            torch.save(model.state_dict(), model_path)
            print(f"Saved checkpoint: {model_path}")
        except Exception:
            pass

    df = pd.DataFrame(results)
    out_csv = os.path.join(save_dir, 'baseline_results.csv')
    df.to_csv(out_csv, index=False)
    print(f"Saved results to {out_csv}")


if __name__ == '__main__':
    main()
