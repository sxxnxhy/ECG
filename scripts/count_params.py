#!/usr/bin/env python3
"""Count parameters for baseline ECG models (clean, resource-friendly).

This single-file script inspects `code/ECG/baseline_models.py`, instantiates
requested model classes with sensible defaults, and prints/saves total and
trainable parameter counts.

It avoids heavy imports until needed and defaults to CPU so it can run on
low-resource machines.
"""
from pathlib import Path
import argparse
import importlib.util
import csv


def load_baseline_models_module():
    script_path = Path(__file__).resolve()
    bm_file = script_path.parent.parent / 'baseline_models.py'
    if not bm_file.exists():
        raise FileNotFoundError(f'baseline_models.py not found at {bm_file}')
    spec = importlib.util.spec_from_file_location('baseline_models', str(bm_file))
    bm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bm)
    return bm


def count_params(model):
    try:
        import torch
    except Exception:
        raise RuntimeError('PyTorch is required to count parameters. Please install torch.')
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(total), int(trainable)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--models', nargs='+', required=True, help='Model class names from baseline_models.py')
    p.add_argument('--device', default='cpu', help='Device to move models to (default: cpu)')
    p.add_argument('--in_channels', type=int, default=1)
    p.add_argument('--num_classes', type=int, default=5)
    p.add_argument('--save_csv', default=None, help='Optional path to save CSV of parameter counts')
    args = p.parse_args()

    bm = load_baseline_models_module()

    rows = []
    for name in args.models:
        print(f'--- {name} ---')
        cls = getattr(bm, name, None)
        if cls is None:
            print(f'Class {name} not found; skipping')
            continue

        # try to instantiate with sensible defaults; fall back to no-arg
        kwargs = {'in_channels': args.in_channels, 'num_classes': args.num_classes}
        try:
            inst = cls(**kwargs)
        except Exception:
            try:
                inst = cls()
            except Exception as e:
                print('  - could not instantiate:', e)
                continue

        try:
            import torch
            inst.to(torch.device(args.device))
        except Exception:
            pass

        total, trainable = count_params(inst)
        print(f'  total={total:,}, trainable={trainable:,}')
        rows.append({'model': name, 'total_params': total, 'trainable_params': trainable})

    if args.save_csv and rows:
        outp = Path(args.save_csv)
        outp.parent.mkdir(parents=True, exist_ok=True)
        with outp.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['model','total_params','trainable_params'])
            writer.writeheader()
            for r in rows:
                writer.writerow(r)
        print(f'Wrote CSV to {outp}')

    if rows:
        print('\nSummary:')
        for r in rows:
            print(f"{r['model']}: total={r['total_params']:,}, trainable={r['trainable_params']:,}")


if __name__ == '__main__':
    main()
#!/usr/bin/env python3
"""Simple parameter counting script (no CLI args).

Defaults are embedded as top-level constants. The script imports
`code/ECG/baseline_models.py`, instantiates a small set of baseline classes
with sane defaults, and writes `code/ECG/models/att/param_counts.csv`.
"""
from pathlib import Path
import importlib.util
import csv

# --- Configurable defaults (edit here if you want different models/kwargs) ---
MODELS = [
    'ResNet1D',
    'EfficientNet1D',
    'LSTMClassifier',
    'CNNLSTM',
    'TransformerEncoder1D',
]
OUT_CSV = Path('code/ECG/models/att/param_counts.csv')
DEVICE = 'cpu'
COMMON_KWARGS = {
    'in_channels': 1,
    'num_classes': 5,
    'use_tcn_attn': False,
    'attn_pos': 'front',
}


def load_baseline_models_module():
    script_path = Path(__file__).resolve()
    bm_file = script_path.parent.parent / 'baseline_models.py'
    if not bm_file.exists():
        raise FileNotFoundError(f'baseline_models.py not found at {bm_file}')
    spec = importlib.util.spec_from_file_location('baseline_models', str(bm_file))
    bm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bm)
    return bm


def count_params(model):
    try:
        import torch
    except Exception:
        raise RuntimeError('PyTorch required to count parameters')
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(total), int(trainable)


def main():
    bm = load_baseline_models_module()
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in MODELS:
        print('Processing', name)
        cls = getattr(bm, name, None)
        if cls is None:
            print('  - class not found; skipping')
            continue
        kwargs = COMMON_KWARGS.copy()
        # try instantiate
        try:
            inst = cls(**kwargs)
        except Exception:
            try:
                inst = cls()
            except Exception as e:
                print('  - could not instantiate:', e)
                continue

        try:
            import torch
            inst.to(torch.device(DEVICE))
        except Exception:
            pass

        total, trainable = count_params(inst)
        print(f"  total={total:,}, trainable={trainable:,}")
        rows.append({'model': name, 'total_params': total, 'trainable_params': trainable})

    if rows:
        with OUT_CSV.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['model','total_params','trainable_params'])
            writer.writeheader()
            for r in rows:
                writer.writerow(r)
        print('Wrote', OUT_CSV)


if __name__ == '__main__':
    main()
#!/usr/bin/env python3
"""
Count parameters for baseline ECG models with safer instantiation.

This script will:
 - load `code/ECG/baseline_models.py` dynamically
 - inspect each requested class' __init__ signature
 - build a sensible kwargs dict from known defaults and provided CLI overrides
 - instantiate the model, move to device, and report total/trainable params
 - optionally save CSV

Examples:
  python3 code/ECG/scripts/count_params.py --models ResNet1D EfficientNet1D LSTMClassifier
  python3 code/ECG/scripts/count_params.py --models ResNet1D --overrides ResNet1D:base_channels=64,num_blocks=4 --save_csv out.csv
"""
import argparse
from pathlib import Path
import importlib.util
import inspect
import csv
import sys


def load_baseline_models_module():
    script_path = Path(__file__).resolve()
    ecg_dir = script_path.parent.parent
    bm_file = ecg_dir / 'baseline_models.py'
    if not bm_file.exists():
        raise FileNotFoundError(f"baseline_models.py not found at {bm_file}")
    spec = importlib.util.spec_from_file_location('baseline_models', str(bm_file))
    bm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bm)
    return bm


SANE_DEFAULTS = {
    'in_channels': 1,
    'num_classes': 5,
    'use_tcn_attn': False,
    'attn_pos': 'front',
    'base_channels': 32,
    'num_blocks': 3,
    'hidden_size': 128,
    'num_layers': 2,
    'bidirectional': False,
    'conv_channels': 64,
    'lstm_hidden': 128,
    'd_model': 64,
    'n_heads': 4,
}


def parse_overrides(overrides_list):
    # format: ClassName:k=v,k2=v2
    overrides = {}
    if not overrides_list:
        return overrides
    for item in overrides_list:
        if ':' not in item:
            continue
        cls, rest = item.split(':', 1)
        kvs = {}
        for kv in rest.split(','):
            if '=' not in kv:
                continue
            k, v = kv.split('=', 1)
            # try to cast to int/float/bool
            if v.lower() in ('true','false'):
                val = v.lower() == 'true'
            else:
                try:
                    val = int(v)
                except Exception:
                    try:
                        val = float(v)
                    except Exception:
                        val = v
            kvs[k] = val
        overrides[cls] = kvs
    return overrides


def build_kwargs_for_class(cls_name, sig, overrides):
    kwargs = {}
    for name, param in sig.parameters.items():
        if name == 'self':
            continue
        if cls_name in overrides and name in overrides[cls_name]:
            kwargs[name] = overrides[cls_name][name]
            continue
        if name in SANE_DEFAULTS:
            kwargs[name] = SANE_DEFAULTS[name]
            continue
        # if param has default, use it
        if param.default is not inspect._empty:
            kwargs[name] = param.default
    return kwargs


def count_params(model):
    try:
        import torch
    except Exception:
        raise RuntimeError('PyTorch is required to count parameters. Please install torch.')
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(total), int(trainable)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--models', nargs='+', required=True, help='Model class names from baseline_models.py')
    p.add_argument('--device', default='cpu')
    p.add_argument('--overrides', nargs='*', help='Per-class overrides: ClassName:k=v,k2=v2')
    p.add_argument('--save_csv', default=None)
    args = p.parse_args()

    overrides = parse_overrides(args.overrides)
    bm = load_baseline_models_module()

    rows = []
    for name in args.models:
        print(f'--- {name} ---')
        cls = getattr(bm, name, None)
        if cls is None:
            print(f'Class {name} not found; skipping')
            continue

        sig = inspect.signature(cls)
        kwargs = build_kwargs_for_class(name, sig, overrides)
        print('Instantiating with kwargs:', kwargs)
        try:
            instance = cls(**kwargs)
        except Exception as e:
            print(f'Failed to instantiate {name} with kwargs: {e}\nTrying no-arg instantiation...')
            try:
                instance = cls()
            except Exception as e2:
                print(f'Failed no-arg instantiation: {e2}\nSkipping {name}.')
                continue

        try:
            import torch
            instance.to(torch.device(args.device))
        except Exception:
            pass

        try:
            total, trainable = count_params(instance)
        except RuntimeError as re:
            print(str(re))
            sys.exit(1)

        print(f'Total params: {total:,}')
        print(f'Trainable params: {trainable:,}\n')
        rows.append({'model': name, 'total_params': total, 'trainable_params': trainable})

    if args.save_csv and rows:
        outp = Path(args.save_csv)
        outp.parent.mkdir(parents=True, exist_ok=True)
        with outp.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['model','total_params','trainable_params'])
            writer.writeheader()
            for r in rows:
                writer.writerow(r)
        print(f'Wrote CSV to {outp}')

    if rows:
        print('\nSummary:')
        for r in rows:
            print(f"{r['model']}: total={r['total_params']:,}, trainable={r['trainable_params']:,}")


if __name__ == '__main__':
    main()
#!/usr/bin/env python3
"""
Count parameters for baseline ECG models.

Usage examples:
  python3 code/ECG/scripts/count_params.py --models ResNet1D EfficientNet1D LSTMClassifier CNNLSTM TransformerEncoder1D --use_attention --attn_pos front

This script loads `baseline_models.py` from the same project and instantiates the requested classes.
It prints total and trainable parameter counts and can save results to CSV with --save_csv.
"""
import argparse
from pathlib import Path
import sys
import csv

def load_baseline_models_module():
    # baseline_models.py is located one directory up from this script's parent (code/ECG)
    script_path = Path(__file__).resolve()
    ecg_dir = script_path.parent.parent
    bm_file = ecg_dir / 'baseline_models.py'
    if not bm_file.exists():
        raise FileNotFoundError(f"baseline_models.py not found at {bm_file}")
    import importlib.util
    spec = importlib.util.spec_from_file_location('baseline_models', str(bm_file))
    bm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bm)
    return bm

def count_params(model):
    try:
        import torch
    except Exception:
        raise RuntimeError('PyTorch is required to count parameters. Please install torch.')
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(total), int(trainable)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--models', nargs='+', required=True, help='List of model class names from baseline_models.py')
    p.add_argument('--use_attention', action='store_true', help='Instantiate models with use_tcn_attn=True when supported')
    p.add_argument('--attn_pos', choices=['front','postconv','mid','default'], default='default')
    p.add_argument('--in_channels', type=int, default=1)
    p.add_argument('--num_classes', type=int, default=5)
    p.add_argument('--device', default='cpu')
    p.add_argument('--save_csv', default=None, help='Optional path to save CSV of parameter counts')
    args = p.parse_args()

    bm = load_baseline_models_module()

    rows = []
    for name in args.models:
        print(f'--- {name} ---')
        cls = getattr(bm, name, None)
        if cls is None:
            print(f'Class {name} not found in baseline_models.py; skipping')
            continue

        # Try to instantiate with common kwargs; fall back silently to no-arg instantiation
        kwargs = {}
        # common optional args many models accept
        kwargs.update({'in_channels': args.in_channels, 'num_classes': args.num_classes, 'use_tcn_attn': args.use_attention, 'attn_pos': args.attn_pos})

        instance = None
        try:
            instance = cls(**kwargs)
        except Exception as e:
            try:
                instance = cls()
            except Exception as e2:
                print(f'Could not instantiate {name} with kwargs or no-args. Errors:\n - with kwargs: {e}\n - no-args: {e2}\nSkipping.')
                continue

        try:
            import torch
            instance.to(torch.device(args.device))
        except Exception:
            # If moving to device fails, continue on CPU
            pass

        try:
            total, trainable = count_params(instance)
        except RuntimeError as re:
            print(str(re))
            return

        print(f'Total params: {total:,}')
        print(f'Trainable params: {trainable:,}')
        rows.append({'model': name, 'total_params': total, 'trainable_params': trainable})

    if args.save_csv and rows:
        outp = Path(args.save_csv)
        outp.parent.mkdir(parents=True, exist_ok=True)
        with outp.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['model','total_params','trainable_params'])
            writer.writeheader()
            for r in rows:
                writer.writerow(r)
        print(f'Wrote CSV to {outp}')

    # Print a concise table
    if rows:
        widths = [max(len(str(r[k])) for r in rows + [dict(model='Model', total_params='Total', trainable_params='Trainable')]) for k in ['model','total_params','trainable_params']]
        hdr = f"{ 'Model'.ljust(widths[0]) }  { 'Total'.rjust(widths[1]) }  { 'Trainable'.rjust(widths[2]) }"
        print('\n' + hdr)
        print('-' * len(hdr))
        for r in rows:
            print(f"{r['model'].ljust(widths[0])}  {str(r['total_params']).rjust(widths[1])}  {str(r['trainable_params']).rjust(widths[2])}")

if __name__ == '__main__':
    main()
