from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split

URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
CACHE = Path(__file__).parent / "data" / "telco.csv"
SEED = 42
HORIZON = 12
MARGIN = 0.5
RETENTION = 0.3
COST = 20.0


def load():
    if not CACHE.exists():
        CACHE.parent.mkdir(exist_ok=True)
        pd.read_csv(URL).to_csv(CACHE, index=False)
    df = pd.read_csv(CACHE)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["churn"] = (df["Churn"] == "Yes").astype(int)
    return df.drop(columns=["Churn"])


def split(df):
    return train_test_split(df, test_size=0.3, random_state=SEED, stratify=df["churn"])


def features(df):
    return df.drop(columns=["customerID", "churn"])


def booster():
    return CatBoostClassifier(
        iterations=300,
        learning_rate=0.03,
        depth=4,
        auto_class_weights="Balanced",
        random_seed=SEED,
        verbose=False,
        allow_writing_files=False,
    )


def fit(train):
    x, y = features(train), train["churn"]
    cats = x.select_dtypes(exclude="number").columns.tolist()
    raw = booster().fit(x, y, cat_features=cats)
    calibrated = CalibratedClassifierCV(booster(), method="isotonic", cv=5).fit(x, y, cat_features=cats)
    return raw, calibrated


def ece(y, p, bins=10):
    y, p = np.asarray(y), np.asarray(p)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in np.unique(idx))


def customer_value(monthly, horizon=HORIZON, margin=MARGIN):
    return np.asarray(monthly) * horizon * margin


def expected_profit(p, value, retention=RETENTION, cost=COST):
    return np.asarray(p) * retention * value - cost


def realized_profit(contact, churn, value, retention=RETENTION, cost=COST):
    return np.asarray(contact) * (np.asarray(churn) * retention * value - cost)


def policies(p, churn, value, retention=RETENTION, cost=COST):
    masks = {
        "никому": np.zeros(len(p), bool),
        "всем": np.ones(len(p), bool),
        "p >= 0.5": np.asarray(p) >= 0.5,
        "по ожидаемой прибыли": expected_profit(p, value, retention, cost) > 0,
    }
    return {k: (m, realized_profit(m, churn, value, retention, cost)) for k, m in masks.items()}


def bootstrap_ci(x, n=5000, seed=SEED):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    means = x[rng.integers(0, len(x), (n, len(x)))].mean(axis=1)
    return np.quantile(means, [0.025, 0.975])
