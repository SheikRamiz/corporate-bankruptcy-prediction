from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

PLOTS = Path("static/plots")
ARTIFACTS = Path("artifacts")
PLOTS.mkdir(parents=True, exist_ok=True)

df = pd.read_csv("data/data.csv")
df.columns = [c.strip() for c in df.columns]
drop_cols = [c for c in ["Unnamed: 0", "id", "company_id", "index"] if c in df.columns]
df = df.drop(columns=drop_cols)

y = df["Bankrupt?"].astype(int)
X = df.drop(columns=["Bankrupt?"]).apply(pd.to_numeric, errors="coerce")
X = X[[c for c in X.columns if not X[c].isna().all()]]

X_train, _, y_train, _ = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 1. Target imbalance
plt.figure(figsize=(6, 4))
counts = y_train.value_counts().sort_index()
sns.barplot(x=["Non-Bankrupt (0)", "Bankrupt (1)"], y=counts.values)
plt.title("Training Target Distribution (Class Imbalance)")
plt.ylabel("Companies")
plt.tight_layout()
plt.savefig(PLOTS / "eda_target_dist.png", dpi=200)
plt.close()

# 2. Top-20 feature-vs-target correlation
corrs = X_train.apply(lambda col: col.corr(y_train)).dropna()
top20 = corrs.reindex(corrs.abs().sort_values(ascending=False).head(20).index)
plt.figure(figsize=(8, 6))
sns.barplot(x=top20.values, y=top20.index)
plt.title("Top 20 Features by Correlation with Bankrupt?")
plt.xlabel("Pearson Correlation")
plt.tight_layout()
plt.savefig(PLOTS / "eda_top20_corr.png", dpi=200)
plt.close()

# 3. Top-30 correlation heatmap
top30_cols = corrs.abs().sort_values(ascending=False).head(30).index
plt.figure(figsize=(12, 10))
sns.heatmap(X_train[top30_cols].corr(), cmap="coolwarm", center=0)
plt.title("Top-30 Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(PLOTS / "eda_top30_heatmap.png", dpi=200)
plt.close()

# 4. Key ratios split by bankruptcy status
candidates = [
    "ROA(A) before interest and % after tax",
    "Persistent EPS in the Last Four Seasons",
    "Operating Gross Margin",
]
present = [c for c in candidates if c in X_train.columns][:3]
if present:
    fig, axes = plt.subplots(1, len(present), figsize=(5 * len(present), 4))
    if len(present) == 1:
        axes = [axes]
    for ax, col in zip(axes, present):
        df_plot = pd.DataFrame({"val": X_train[col], "Bankrupt": y_train})
        q_low, q_high = df_plot["val"].quantile([0.05, 0.95])
        df_plot["val"] = df_plot["val"].clip(q_low, q_high)
        sns.boxplot(data=df_plot, x="Bankrupt", y="val", ax=ax)
        ax.set_title(col[:32])
    plt.tight_layout()
    plt.savefig(PLOTS / "eda_key_ratios.png", dpi=200)
    plt.close()

# 5. Top-15 feature importances from saved pipelines
feature_cols = joblib.load(ARTIFACTS / "feature_columns.joblib")
for name, fname in [("LightGBM", "lightgbm_pipeline.joblib"), ("XGBoost", "xgboost_pipeline.joblib")]:
    pipe = joblib.load(ARTIFACTS / fname)
    selector = pipe.named_steps["selector"]
    clf = pipe.named_steps["clf"]
    selected = np.array(feature_cols)[selector.get_support()]
    imp = pd.Series(clf.feature_importances_, index=selected).sort_values(ascending=False).head(15)
    plt.figure(figsize=(8, 5))
    sns.barplot(x=imp.values, y=imp.index)
    plt.title(f"{name} Top-15 Feature Importances")
    plt.tight_layout()
    plt.savefig(PLOTS / f"fi_{name.lower()}.png", dpi=200)
    plt.close()

print("Generated extra plots in static/plots/")
