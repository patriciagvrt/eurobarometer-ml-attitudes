"""
Classical ML on Special Eurobarometer 554 (AI and the Future of Work).

Question: how well can socio-demographic variables predict a binary attitude
towards AI, and which variables matter most?

Models compared: a dummy baseline, logistic regression, random forest and
gradient boosting. Everything uses the survey design weight, stratified
cross-validation and a held-out test set.

Usage:
    python ml_pipeline.py data/ZA8844.sav
    python ml_pipeline.py data/some_file.csv      # CSV also works

Edit the CONFIG block below after checking variable names with inspect_data.py.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# CONFIG: change these after inspecting your file
# ---------------------------------------------------------------------------
CONFIG = {
    # Outcome variable and how to turn its answers into 1 / 0.
    # Values must match the labels exactly as inspect_data.py prints them.
    "target": "qb1_1",
    "positive_values": ["Totally agree", "Tend to agree"],
    "negative_values": ["Tend to disagree", "Totally disagree"],
    # Everything else (for example "Don't know") is dropped from the sample.

    # Predictors
    "numeric_features": ["d11"],  # age
    "categorical_features": ["d10", "d8", "d15a", "d25", "d60", "d63", "isocntry"],

    # Survey weight
    "weight": "w1",

    "test_size": 0.2,
    "cv_folds": 5,
    "random_state": 42,
    "output_dir": "results",
}
# ---------------------------------------------------------------------------


def load_data(path: str) -> pd.DataFrame:
    """Read a .sav (with value labels as text) or a .csv file."""
    if path.lower().endswith(".sav"):
        import pyreadstat
        df, _ = pyreadstat.read_sav(path, apply_value_formats=True)
        return df
    return pd.read_csv(path)


def prepare(df: pd.DataFrame, cfg: dict):
    """Build X, y and weights; drop rows outside the positive/negative answers."""
    needed = [cfg["target"], cfg["weight"]] + cfg["numeric_features"] + cfg["categorical_features"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise SystemExit(f"Columns not found in the file: {missing}. Check them with inspect_data.py.")

    keep = df[cfg["target"]].isin(cfg["positive_values"] + cfg["negative_values"])
    data = df.loc[keep].copy()
    print(f"Rows in file: {len(df)}  Rows with a usable answer: {len(data)}")

    y = data[cfg["target"]].isin(cfg["positive_values"]).astype(int)
    w = data[cfg["weight"]].astype(float)
    X = data[cfg["numeric_features"] + cfg["categorical_features"]].copy()
    for col in cfg["categorical_features"]:
        X[col] = X[col].astype("object")
    for col in cfg["numeric_features"]:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    print(f"Share positive (unweighted): {y.mean():.1%}  (weighted): {np.average(y, weights=w):.1%}")
    return X, y, w


def build_models(cfg: dict) -> dict:
    """Four models sharing the same preprocessing."""
    def preprocessor(scale: bool):
        numeric_steps = [("impute", SimpleImputer(strategy="median"))]
        if scale:
            numeric_steps.append(("scale", StandardScaler()))
        return ColumnTransformer([
            ("num", Pipeline(numeric_steps), cfg["numeric_features"]),
            ("cat", Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), cfg["categorical_features"]),
        ])

    rs = cfg["random_state"]
    return {
        "Baseline (majority class)": Pipeline([
            ("prep", preprocessor(False)),
            ("model", DummyClassifier(strategy="prior")),
        ]),
        "Logistic regression": Pipeline([
            ("prep", preprocessor(True)),
            ("model", LogisticRegression(max_iter=1000)),
        ]),
        "Random forest": Pipeline([
            ("prep", preprocessor(False)),
            ("model", RandomForestClassifier(
                n_estimators=300, min_samples_leaf=10, n_jobs=-1, random_state=rs)),
        ]),
        "Gradient boosting": Pipeline([
            ("prep", preprocessor(False)),
            ("model", HistGradientBoostingClassifier(
                learning_rate=0.05, max_iter=200, random_state=rs)),
        ]),
    }


def score(y_true, proba, weights):
    """Weighted accuracy, F1 and ROC AUC."""
    pred = (proba >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score(y_true, pred, sample_weight=weights),
        "f1": f1_score(y_true, pred, sample_weight=weights),
        "roc_auc": roc_auc_score(y_true, proba, sample_weight=weights),
    }


def cross_validate(pipe, X, y, w, cfg):
    """Stratified k-fold on the training set, passing survey weights to fit and score."""
    skf = StratifiedKFold(n_splits=cfg["cv_folds"], shuffle=True, random_state=cfg["random_state"])
    rows = []
    for train_idx, val_idx in skf.split(X, y):
        pipe.fit(X.iloc[train_idx], y.iloc[train_idx], model__sample_weight=w.iloc[train_idx])
        proba = pipe.predict_proba(X.iloc[val_idx])[:, 1]
        rows.append(score(y.iloc[val_idx], proba, w.iloc[val_idx]))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", help="path to the .sav or .csv file")
    args = parser.parse_args()
    cfg = CONFIG
    out = Path(cfg["output_dir"])
    out.mkdir(exist_ok=True)

    df = load_data(args.path)
    X, y, w = prepare(df, cfg)

    X_train, X_test, y_train, y_test, w_train, w_test = train_test_split(
        X, y, w, test_size=cfg["test_size"], stratify=y, random_state=cfg["random_state"])

    models = build_models(cfg)
    summary = []
    for name, pipe in models.items():
        cv = cross_validate(pipe, X_train, y_train, w_train, cfg)
        pipe.fit(X_train, y_train, model__sample_weight=w_train)
        test = score(y_test, pipe.predict_proba(X_test)[:, 1], w_test)
        summary.append({
            "model": name,
            "cv_auc_mean": cv["roc_auc"].mean(),
            "cv_auc_sd": cv["roc_auc"].std(),
            "test_accuracy": test["accuracy"],
            "test_f1": test["f1"],
            "test_auc": test["roc_auc"],
        })
        print(f"{name:<28} CV AUC {cv['roc_auc'].mean():.3f} (+/- {cv['roc_auc'].std():.3f})  "
              f"test acc {test['accuracy']:.3f}  F1 {test['f1']:.3f}  AUC {test['roc_auc']:.3f}")

    results = pd.DataFrame(summary).round(4)
    results.to_csv(out / "model_comparison.csv", index=False)

    # Permutation importance for the best model by cross-validated AUC.
    # It shuffles each original variable on the test set and measures the AUC drop,
    # so country counts as one variable instead of 27 dummy columns.
    best_name = results.sort_values("cv_auc_mean", ascending=False).iloc[0]["model"]
    best = models[best_name]
    importance = permutation_importance(
        best, X_test, y_test, scoring="roc_auc", n_repeats=20,
        random_state=cfg["random_state"], sample_weight=w_test)
    imp = pd.DataFrame({
        "variable": X_test.columns,
        "auc_drop": importance.importances_mean,
        "sd": importance.importances_std,
    }).sort_values("auc_drop", ascending=True)
    imp.sort_values("auc_drop", ascending=False).round(4).to_csv(out / "feature_importance.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(imp["variable"], imp["auc_drop"], xerr=imp["sd"], color="#3b6ea5")
    ax.set_xlabel("Drop in test AUC when the variable is shuffled")
    ax.set_title(f"Permutation importance ({best_name})")
    fig.tight_layout()
    fig.savefig(out / "feature_importance.png", dpi=150)

    (out / "config_used.json").write_text(json.dumps(cfg, indent=2))
    print(f"\nBest model by CV AUC: {best_name}")
    print(f"Results saved in {out}/")


if __name__ == "__main__":
    main()
