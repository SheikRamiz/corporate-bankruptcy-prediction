import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

DATA_PATH = Path("data/data.csv")
ARTIFACTS = Path("artifacts")
PLOTS = Path("static/plots")
ARTIFACTS.mkdir(parents=True, exist_ok=True)
PLOTS.mkdir(parents=True, exist_ok=True)

def main():
    df = pd.read_csv(DATA_PATH)
    df.columns = [c.strip() for c in df.columns]
    drop_cols = [c for c in ["Unnamed: 0", "id", "company_id", "index"] if c in df.columns]
    df = df.drop(columns=drop_cols)

    y = df["Bankrupt?"].astype(int)
    X = df.drop(columns=["Bankrupt?"]).apply(pd.to_numeric, errors="coerce")
    X = X[[c for c in X.columns if not X[c].isna().all()]]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    scale_pos_weight = n_neg / max(n_pos, 1)
    k_neighbors = max(1, min(3, n_pos - 1))
    k_best = min(40, X_train.shape[1])

    models = {
        "LightGBM": LGBMClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05, num_leaves=15,
            subsample=0.8, colsample_bytree=0.8, class_weight="balanced",
            random_state=42, verbose=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
            scale_pos_weight=scale_pos_weight, eval_metric="logloss",
            random_state=42, n_jobs=-1
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    report = {"cv": {}, "test": {}}
    roc_data = {}

    for name, est in models.items():
        pipe = ImbPipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("selector", SelectKBest(score_func=f_regression, k=k_best)),
            ("smote", SMOTE(k_neighbors=k_neighbors, random_state=42)),
            ("clf", est),
        ])
        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        report["cv"][name] = {
            "roc_auc_mean": float(np.mean(cv_res["test_score"])),
            "roc_auc_std": float(np.std(cv_res["test_score"])),
        }

        pipe.fit(X_train, y_train)
        joblib.dump(pipe, ARTIFACTS / f"{name.lower()}_pipeline.joblib")

        probs = pipe.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.3).astype(int)
        cm = confusion_matrix(y_test, preds)

        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.title(f"{name} Confusion Matrix (t=0.3)")
        plt.tight_layout()
        plt.savefig(PLOTS / f"cm_{name.lower()}.png", dpi=200)
        plt.close()

        report["test"][name] = {
            "roc_auc": float(roc_auc_score(y_test, probs)),
            "accuracy_0.3": float(accuracy_score(y_test, preds)),
            "precision_0.3": float(precision_score(y_test, preds, zero_division=0)),
            "recall_0.3": float(recall_score(y_test, preds, zero_division=0)),
            "f1_bankrupt_0.3": float(f1_score(y_test, preds, zero_division=0)),
        }
        roc_data[name] = probs

    plt.figure(figsize=(6, 5))
    for name, probs in roc_data.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        plt.plot(fpr, tpr, label=f"{name} (AUC={report['test'][name]['roc_auc']:.4f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS / "roc_comparison.png", dpi=200)
    plt.close()

    joblib.dump(list(X_train.columns), ARTIFACTS / "feature_columns.joblib")
    (ARTIFACTS / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
