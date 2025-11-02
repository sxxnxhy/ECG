
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import os
from typing import Any, Tuple

class ECGSupervisedDataset(Dataset):
    """Supervised SOTA 모델 학습용 Dataset (모든 클래스 로드)"""
    def __init__(self, csv_path):
        # Robust CSV loading: accept files with or without a header row, coerce
        # feature columns to numeric and drop rows with invalid labels.
        # This avoids `object`-dtype numpy arrays when CSVs were written with headers.
        # print(f"Supervised Dataset 로드 중: {csv_path}")
        # try reading with header (handles CSVs created by DataFrame.to_csv)
        try:
            df = pd.read_csv(csv_path, low_memory=False)
        except Exception:
            # fallback to no-header read
            df = pd.read_csv(csv_path, header=None, low_memory=False)

        # Identify label/class column
        if 'class' in df.columns:
            label_col = 'class'
        elif 'label' in df.columns:
            # some saved splits include a 'label' column; prefer numeric 'class' if present
            label_col = 'label'
        else:
            # assume last column is the label
            label_col = df.columns[-1]

        # Features are all columns except label_col (and 'label' named column if present)
        feature_cols = [c for c in df.columns if c not in (label_col, 'label')]

        # Coerce features to numeric (non-numeric -> NaN) and fill or drop as appropriate
        X_df = df[feature_cols].apply(pd.to_numeric, errors='coerce')
        # Coerce labels to numeric as well; drop rows where label is NaN
        y_ser = pd.to_numeric(df[label_col], errors='coerce')

        # drop rows with invalid labels or all-NaN feature rows
        valid_mask = ~y_ser.isna()
        # also drop rows where all features are NaN
        valid_mask &= ~(X_df.isna().all(axis=1))
        if valid_mask.sum() != len(df):
            # align and report number of dropped rows
            dropped = len(df) - int(valid_mask.sum())
            print(f"[WARNING] Dropping {dropped} rows from {csv_path} due to invalid label/features")

        X_df = X_df[valid_mask].fillna(0.0)
        y_ser = y_ser[valid_mask]

        X = X_df.values.astype('float32')
        y = y_ser.values.astype('int64')

        # (Batch, Length) -> (Batch, Channels=1, Length)
        self.data = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
        self.labels = torch.tensor(y, dtype=torch.long)
        # print(f"  > 데이터 로드 완료: {self.data.shape}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

def get_supervised_loaders(train_path, test_path, batch_size=128):
    """Supervised 학습/테스트용 DataLoader 생성"""
    print("Supervised DataLoader 생성 중...")
    train_dataset = ECGSupervisedDataset(train_path)
    test_dataset = ECGSupervisedDataset(test_path)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader


def preprocess_data(train_input: str, test_input: str, config: Any, is_quantized: bool = True, num_levels: int = 4) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Preprocess and balance train/test CSV files.

    This implements the user's balancing routine: map numeric classes to labels,
    downsample the 'Normal' class (class==0) to match the largest abnormal
    class count, and produce a stratified train/val split. The quantization
    branch is intentionally omitted.

    Returns (df_train, df_val, df_test) where df_train/df_val are the split
    results after balancing.
    """
    df_train = pd.read_csv(train_input, header=None)
    df_test = pd.read_csv(test_input, header=None)

    # try to use column 187 if present (legacy datasets); otherwise use last column
    class_col = 187 if df_train.shape[1] > 187 else (df_train.shape[1] - 1)
    df_train.rename(columns={class_col: 'class'}, inplace=True)
    df_test.rename(columns={class_col: 'class'}, inplace=True)

    id_to_label = {0: "Normal", 1: "AFib", 2: "PVC", 3: "RBBB", 4: "LBBB"}
    df_train['label'] = df_train['class'].map(id_to_label)
    df_test['label'] = df_test['class'].map(id_to_label)

    def balance_dataset(df: pd.DataFrame, seed: int):
        normal_df = df[df['class'] == 0]
        others_df = df[df['class'] != 0]
        if others_df.empty:
            return df.sample(frac=1, random_state=seed).reset_index(drop=True)
        target_per_class = int(others_df['class'].value_counts().max())

        # downsample normal class to target_per_class
        normal_df = normal_df.sample(n=target_per_class, random_state=seed)

        df_balanced = pd.concat([normal_df, others_df]).sample(frac=1, random_state=seed).reset_index(drop=True)

        print(f"[INFO] Balanced class distribution:\n{df_balanced['class'].value_counts()}")
        return df_balanced

    print("\n[INFO] Balancing training dataset...")
    # accept either config.seed (lowercase) or config.SEED (uppercase) or None
    if config is None:
        seed = None
    else:
        seed = getattr(config, 'seed', None)
        if seed is None:
            seed = getattr(config, 'SEED', None)
    df_train = balance_dataset(df_train, seed)

    print("\n[INFO] Balancing test dataset...")
    df_test = balance_dataset(df_test, seed)

    val_ratio = 0.24

    # perform stratified train/val split without sklearn
    def stratified_split(df: pd.DataFrame, test_size: float = 0.24, seed: int = None):
        parts_train = []
        parts_val = []
        for label, group in df.groupby('label'):
            n = len(group)
            n_val = int(np.round(n * test_size))
            grp_shuf = group.sample(frac=1, random_state=seed)
            val_grp = grp_shuf.iloc[:n_val]
            train_grp = grp_shuf.iloc[n_val:]
            parts_train.append(train_grp)
            parts_val.append(val_grp)
        train_df = pd.concat(parts_train).sample(frac=1, random_state=seed).reset_index(drop=True)
        val_df = pd.concat(parts_val).sample(frac=1, random_state=seed).reset_index(drop=True)
        return train_df, val_df

    df_train, df_val = stratified_split(df_train, test_size=val_ratio, seed=seed)

    # ensure output directory exists and save splits for downstream use
    out_dir = os.path.join(os.path.dirname(__file__), 'data')
    os.makedirs(out_dir, exist_ok=True)
    train_path = os.path.join(out_dir, 'train_split.csv')
    val_path = os.path.join(out_dir, 'val_split.csv')
    test_path = os.path.join(out_dir, 'test_split.csv')
    df_train.to_csv(train_path, index=False)
    df_val.to_csv(val_path, index=False)
    df_test.to_csv(test_path, index=False)
    print(f"Saved splits:\n - {train_path} ({len(df_train)})\n - {val_path} ({len(df_val)})\n - {test_path} ({len(df_test)})")

    return df_train, df_val, df_test