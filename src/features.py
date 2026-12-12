"""Feature loading & preprocessing for Aegis.

Turns a flow CSV (UNSW-NB15, CIC-IDS2017, or your own Zeek/Suricata export) into
scaled numeric arrays ready for a model. Dataset-agnostic: it finds the label
column, drops id-like columns, one-hot encodes small categoricals, cleans
inf/NaN, scales, and splits train/test.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# columns that identify a flow but must NOT be learned from (they'd leak / overfit)
_DROP_HINTS = {
    "id", "flow_id", "flow id", "src_ip", "dst_ip", "source ip", "destination ip",
    "src ip", "dst ip", "source", "destination", "timestamp", "ts", "stime", "ltime",
    "srcip", "dstip", "src_port", "dst_port", "sport", "dsport",
}
_LABEL_CANDIDATES = ["label", "class", "attack", "attack_cat", "category", " label"]
_NORMAL_WORDS = {"0", "0.0", "normal", "benign", "background", "none", ""}


def _to_binary(y: pd.Series) -> np.ndarray:
    """0 = normal, 1 = attack. Handles numeric (0/1) or string labels."""
    if y.dtype.kind in "if":
        return (y.fillna(0) != 0).astype(int).to_numpy()
    s = y.astype(str).str.strip().str.lower()
    return (~s.isin(_NORMAL_WORDS)).astype(int).to_numpy()


def _find_label(df: pd.DataFrame, label_col: str | None) -> str:
    if label_col and label_col in df.columns:
        return label_col
    low = {c.lower(): c for c in df.columns}
    for cand in _LABEL_CANDIDATES:
        if cand.strip() in low:
            return low[cand.strip()]
    raise ValueError(
        f"Could not find a label column. Columns: {list(df.columns)}. "
        "Pass --label-col <name>."
    )


def load_dataset(path: str, label_col: str | None = None, test_size: float = 0.3,
                 max_ohe_card: int = 20, seed: int = 42):
    """Return X_train, X_test, y_train, y_test, feature_names, scaler (all arrays scaled)."""
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]

    label_col = _find_label(df, label_col)
    y = _to_binary(df[label_col])

    # drop the label(s) and any secondary attack-category column from features
    drop = {label_col}
    drop |= {c for c in df.columns if "attack_cat" in c.lower() or c.lower() == "attack"}
    drop |= {c for c in df.columns if c.lower() in _DROP_HINTS}
    X = df.drop(columns=[c for c in drop if c in df.columns], errors="ignore")

    X = X.replace([np.inf, -np.inf], np.nan)

    cat = [c for c in X.columns if X[c].dtype == object]
    num = [c for c in X.columns if c not in cat]
    if num:
        X[num] = X[num].apply(pd.to_numeric, errors="coerce").fillna(0)

    # one-hot low-cardinality categoricals; drop the high-cardinality ones
    keep_cat = [c for c in cat if X[c].nunique(dropna=True) <= max_ohe_card]
    X = X.drop(columns=[c for c in cat if c not in keep_cat], errors="ignore")
    if keep_cat:
        X = pd.get_dummies(X, columns=keep_cat, dummy_na=False)
    X = X.fillna(0)

    feature_names = list(X.columns)
    Xtr, Xte, ytr, yte = train_test_split(
        X.to_numpy(dtype=float), y, test_size=test_size, random_state=seed, stratify=y)

    scaler = StandardScaler().fit(Xtr)
    return scaler.transform(Xtr), scaler.transform(Xte), ytr, yte, feature_names, scaler
