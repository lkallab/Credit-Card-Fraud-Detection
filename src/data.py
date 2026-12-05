import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from .config import DATASET, SHA256, FEATURES, SEED, TEST_SIZE, CV_FOLDS


def load_data(path=DATASET, expected_hash=SHA256):
    path = Path(path)
    with path.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if digest != expected_hash.lower():
        raise ValueError('Dataset checksum mismatch')
    df = pd.read_csv(path)
    if list(df.columns) != FEATURES + ['Class']:
        raise ValueError('Unexpected schema')
    if not all(pd.api.types.is_numeric_dtype(t) for t in df.dtypes):
        raise ValueError('Non-numeric data')
    if not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError('Non-finite data')
    if set(df.Class.unique()) != {0, 1}:
        raise ValueError('Expected binary labels')
    if (df[['Time', 'Amount']] < 0).any().any():
        raise ValueError('Negative Time or Amount')
    return df.drop_duplicates().copy()


def split_data(df):
    X, y = df[FEATURES], df.Class.astype(int)
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y)


def development_cv():
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
