#!/usr/bin/env python3
"""
Compute inference latency (ms) for saved baseline models and add results to CSV.

This script looks for checkpoints in `code/ECG/models/att` named `<Model>.pth` where
`Model` matches the `Model` column in `code/ECG/models/att/baseline_results.csv`.
For each model it can load, it measures latency using `metrics.measure_latency` and
writes a new CSV `baseline_results_with_latency.csv` next to the original file.

Notes:
- Requires PyTorch and CUDA for GPU timing; will fall back to CPU if CUDA unavailable.
- Default runs=50 for speed; increase for more stable estimates.
"""
from pathlib import Path
import importlib.util
import sys
import pandas as pd
import numpy as np


def load_module_from_path(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DEFAULT_MODELS_DIR = Path('code/ECG/models/att')


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--models_dir', default=str(DEFAULT_MODELS_DIR))
    p.add_argument('--runs', type=int, default=50, help='Number of measured iterations per model (default: 50)')
    p.add_argument('--device', default=None, help='Device to use (auto-detect if not set)')
    args = p.parse_args()

    base = Path(args.models_dir)
    csv_path = base / 'baseline_results.csv'
    if not csv_path.exists():
        print('baseline_results.csv not found in', base)
        return

    df = pd.read_csv(csv_path)

    # import baseline_models and metrics
    bm_path = Path('code/ECG/baseline_models.py')
    metrics_path = Path('code/ECG/metrics.py')
    if not bm_path.exists() or not metrics_path.exists():
        print('Required project modules not found (baseline_models.py or metrics.py)')
        return

    bm = load_module_from_path(bm_path, 'baseline_models')
    metrics = load_module_from_path(metrics_path, 'metrics')

    try:
        import torch
    except Exception as e:
        print('PyTorch is required to measure latency:', e)
        return

    # choose device: explicit override -> auto-detect
    if args.device:
        device = args.device
    else:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('Using device for latency:', device)

    latencies = []
    for idx, row in df.iterrows():
        model_name = row.get('Model')
        if not model_name:
            latencies.append(None)
            continue

        ckpt = base / f"{model_name}.pth"
        cls = getattr(bm, model_name, None)
        if cls is None:
            print('Model class not found for', model_name)
            latencies.append(None)
            continue

        # try instantiate with common args
        kwargs = {'in_channels': 1, 'num_classes': int(row.get('support_0', 5)) if 'support_0' in row else 5}
        try:
            model = cls(**kwargs)
        except Exception:
            try:
                model = cls()
            except Exception as e:
                print('Could not instantiate', model_name, e)
                latencies.append(None)
                continue

        # load checkpoint if exists
        if ckpt.exists():
            try:
                state = torch.load(str(ckpt), map_location='cpu')
                # try common keys
                if isinstance(state, dict) and 'state_dict' in state:
                    sd = state['state_dict']
                else:
                    sd = state
                # some checkpoints use module prefixes
                try:
                    model.load_state_dict(sd)
                except Exception:
                    # try removing 'module.' prefixes
                    new_sd = {k.replace('module.', ''): v for k, v in sd.items()}
                    model.load_state_dict(new_sd)
            except Exception as e:
                print('Warning: could not load checkpoint for', model_name, e)

        model.to(device)

        # measure
        try:
            latency = metrics.measure_latency(model, input_size=(1,1,500), device=device, runs=args.runs)
            if np.isnan(latency):
                print(f'{model_name}: could not measure latency (returned NaN)')
                latencies.append(None)
            else:
                print(f'{model_name}: {latency:.3f} ms')
                latencies.append(latency)
        except Exception as e:
            print('Latency measurement failed for', model_name, e)
            latencies.append(None)

    df['Latency_ms'] = latencies
    out_csv = base / 'baseline_results_with_latency.csv'
    df.to_csv(out_csv, index=False)
    print('Wrote', out_csv)


if __name__ == '__main__':
    main()
