"""Train traditional ML baselines and evaluate by length/source.
Run after build_dataset.py. Metrics and artifacts are saved under reports/ and models/.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "mapped_training_data.csv"
MODELS = ROOT / "models"; REPORTS = ROOT / "reports"
MODELS.mkdir(exist_ok=True); REPORTS.mkdir(exist_ok=True)
SEED = 42


def build_pipeline():
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=150000, sublinear_tf=True, min_df=2)),
        ("char", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=100000, sublinear_tf=True, min_df=2)),
    ])
    return Pipeline([("features", features), ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced", C=2.0))])



def length_bucket(text):
    n = len(text)
    if n <= 40: return "Very short (≤40 chars)"
    if n <= 120: return "Short (41–120)"
    if n <= 300: return "Medium (121–300)"
    return "Long (>300)"



def main():
    if not DATA.exists():
        raise SystemExit("Dataset not found. Run: python src/build_dataset.py")
    df = pd.read_csv(DATA).dropna(subset=["text", "label"])
    # Prefer original source splits to reduce train/test leakage. If source split
    # metadata is unavailable, fall back to a stratified random holdout.
    train = df[df.source_split.astype(str).str.lower().eq("train")].copy()
    test = df[df.source_split.astype(str).str.lower().eq("test")].copy()
    if train.empty or test.empty:
        train, test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df.label)
        split_method = "stratified_random_fallback"
    else:
        split_method = "original_source_train_test_splits"
    # Remove labels absent from training before fitting; report all held-out rows
    # for those labels as unsupported instead of silently fabricating predictions.
    supported = set(train.label)
    test = test[test.label.isin(supported)].copy()
    model = build_pipeline()
    model.fit(train.text.astype(str), train.label.astype(str))
    pred = model.predict(test.text.astype(str))
    probs = model.predict_proba(test.text.astype(str))
    classes = model.classes_
    metrics = {
        "dataset_rows": int(len(df)), "train_rows": int(len(train)), "test_rows": int(len(test)), "split_method": split_method,
        "accuracy": float(accuracy_score(test.label, pred)),
        "macro_f1": float(f1_score(test.label, pred, average="macro")),
        "weighted_f1": float(f1_score(test.label, pred, average="weighted")),
        "classification_report": classification_report(test.label, pred, output_dict=True, zero_division=0),
        "class_distribution": df.label.value_counts().to_dict(),
        "source_distribution": df.source.value_counts().to_dict(),
    }
    joblib.dump(model, MODELS / "tfidf_logreg.joblib")
    (REPORTS / "baseline_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    test_out = test.copy()
    test_out["prediction"] = pred
    test_out["confidence"] = probs.max(axis=1)
    test_out["length_bucket"] = test_out.text.map(length_bucket)
    test_out.to_csv(REPORTS / "baseline_predictions.csv", index=False)
    cm = confusion_matrix(test.label, pred, labels=classes)
    disp = ConfusionMatrixDisplay(cm, display_labels=classes)
    fig, ax = plt.subplots(figsize=(9, 8)); disp.plot(ax=ax, xticks_rotation=30, cmap="Blues", colorbar=False)
    fig.tight_layout(); fig.savefig(REPORTS / "confusion_matrix.png", dpi=180); plt.close(fig)
    def metric_rows(group_col):
        rows = []
        for key, group in test_out.groupby(group_col, observed=True):
            rows.append({group_col: key, "n": len(group), "accuracy": accuracy_score(group.label, group.prediction), "macro_f1": f1_score(group.label, group.prediction, average="macro", zero_division=0)})
        return pd.DataFrame(rows)
    metric_rows("length_bucket").to_csv(REPORTS / "length_metrics.csv", index=False)
    metric_rows("source").to_csv(REPORTS / "source_metrics.csv", index=False)
    print(f"Rows: {len(df)} | Train: {len(train)} | Test: {len(test)}")
    print(f"Accuracy: {metrics['accuracy']:.4f} | Macro F1: {metrics['macro_f1']:.4f}")
    print(classification_report(test.label, pred, zero_division=0))
    print("Artifacts saved under models/ and reports/")

if __name__ == "__main__":
    main()
