import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, render_template, Response

app = Flask(__name__)

ARTIFACTS = Path("artifacts")
MODEL_PATHS = {
    "LightGBM": ARTIFACTS / "lightgbm_pipeline.joblib",
    "XGBoost": ARTIFACTS / "xgboost_pipeline.joblib",
}

FEATURE_COLUMNS = joblib.load(ARTIFACTS / "feature_columns.joblib")
METRICS = json.loads((ARTIFACTS / "metrics.json").read_text()) if (ARTIFACTS / "metrics.json").exists() else {}
MODELS = {k: joblib.load(v) for k, v in MODEL_PATHS.items() if v.exists()}


def top_contributing_features(pipe, row_df: pd.DataFrame, top_n: int = 5):
    scaler = pipe.named_steps["scaler"]
    selector = pipe.named_steps["selector"]
    clf = pipe.named_steps["clf"]

    X_imp = pipe.named_steps["imputer"].transform(row_df)
    X_scaled = scaler.transform(X_imp)
    X_sel = selector.transform(X_scaled)[0]

    mask = selector.get_support()
    selected_names = np.array(FEATURE_COLUMNS)[mask]
    weights = getattr(clf, "feature_importances_", np.ones(len(selected_names)))

    scores = np.abs(X_sel) * weights
    idx = np.argsort(scores)[::-1][:top_n]
    return [
        {
            "feature": str(selected_names[i]),
            "scaled_value": float(X_sel[i]),
            "importance_score": float(scores[i]),
        }
        for i in idx
    ]


@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        features=FEATURE_COLUMNS[:15],
        all_features_count=len(FEATURE_COLUMNS),
        models=list(MODELS.keys()),
        metrics=METRICS,
    )


@app.route("/predict-single", methods=["POST"])
def predict_single():
    model_name = request.form.get("model", "LightGBM")
    threshold = float(request.form.get("threshold", 0.3))
    pipe = MODELS[model_name]

    row = {col: np.nan for col in FEATURE_COLUMNS}
    for col in FEATURE_COLUMNS:
        val = request.form.get(col)
        if val is not None and val.strip() != "":
            row[col] = float(val)

    df_row = pd.DataFrame([row], columns=FEATURE_COLUMNS)
    prob = float(pipe.predict_proba(df_row)[:, 1][0])
    label = "Bankrupt (High Risk)" if prob >= threshold else "Non-Bankrupt (Low Risk)"
    top5 = top_contributing_features(pipe, df_row, top_n=5)

    return render_template(
        "report.html",
        mode="Single Company",
        model_name=model_name,
        threshold=threshold,
        probability=round(prob, 4),
        prediction=label,
        top5=top5,
        batch_rows=None,
    )


@app.route("/predict-batch", methods=["POST"])
def predict_batch():
    model_name = request.form.get("model", "LightGBM")
    threshold = float(request.form.get("threshold", 0.3))
    pipe = MODELS[model_name]

    file = request.files.get("csv_file")
    df = pd.read_csv(file)
    df.columns = [c.strip() for c in df.columns]

    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan

    X_batch = df[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    probs = pipe.predict_proba(X_batch)[:, 1]

    results = []
    for i, p in enumerate(probs):
        top5 = top_contributing_features(pipe, X_batch.iloc[[i]], top_n=5)
        results.append({
            "row": i + 1,
            "probability": round(float(p), 4),
            "prediction": "Bankrupt" if p >= threshold else "Non-Bankrupt",
            "top_features": ", ".join(f["feature"] for f in top5[:3]),
        })

    if request.form.get("download") == "txt":
        lines = [
            f"Corporate Bankruptcy Batch Report | Model={model_name} | Threshold={threshold}",
            "-" * 72,
        ] + [
            f"Row {r['row']}: prob={r['probability']} | {r['prediction']} | Top={r['top_features']}"
            for r in results
        ]
        return Response("\n".join(lines), mimetype="text/plain", headers={
            "Content-Disposition": "attachment; filename=bankruptcy_report.txt"
        })

    return render_template(
        "report.html",
        mode="Batch CSV",
        model_name=model_name,
        threshold=threshold,
        probability=None,
        prediction=None,
        top5=None,
        batch_rows=results,
    )


if __name__ == "__main__":
    app.run(debug=True, port=5000)
