"""Train the lead-scoring model and write the metrics report.

Steps
1. Load data/enquiries.csv and split 80% train / 20% test (stratified).
2. Compare two models with 5-fold cross-validation on the TRAIN part only:
   - Logistic Regression (simple, every reason is exact and explainable)
   - Histogram Gradient Boosting (more flexible "black box")
3. Pick the decision threshold that maximises F1 on cross-validated
   predictions (so the test set is never used to tune anything).
4. Evaluate once on the untouched TEST set: accuracy, precision, recall,
   F1, ROC-AUC, and "precision in the top 20%" (the metric that matters
   when a counsellor can only call the best fifth of leads today).
5. Save the model bundle to models/lead_scorer.joblib and metrics to
   reports/metrics.json.

Run:  python -m src.train
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline

from src.features import build_features, make_preprocessor, transformed_feature_groups

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
MODEL_VERSION = "1.0.0"


def make_lr() -> Pipeline:
    return Pipeline(
        [("prep", make_preprocessor()), ("clf", LogisticRegression(alpha=1.0, max_iter=2000))]
    )


def make_hgb() -> Pipeline:
    return Pipeline(
        [
            ("prep", make_preprocessor()),
            ("clf", HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=SEED)),
        ]
    )


def best_f1_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-9, None)
    return float(thresholds[int(np.argmax(f1[:-1]))])


def precision_at_top(y_true: np.ndarray, proba: np.ndarray, frac: float) -> float:
    k = max(1, int(round(len(proba) * frac)))
    top = np.argsort(-proba)[:k]
    return float(np.mean(y_true[top]))


def evaluate(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        "threshold_score": round(threshold * 100, 1),
        "accuracy": round(accuracy_score(y_true, pred), 3),
        "precision": round(precision_score(y_true, pred), 3),
        "recall": round(recall_score(y_true, pred), 3),
        "f1": round(f1_score(y_true, pred), 3),
        "roc_auc": round(roc_auc_score(y_true, proba), 3),
        "brier": round(brier_score_loss(y_true, proba), 3),
        "precision_top_10pct": round(precision_at_top(y_true, proba, 0.10), 3),
        "precision_top_20pct": round(precision_at_top(y_true, proba, 0.20), 3),
        "confusion_matrix": {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)},
    }


def band_table(y_true: np.ndarray, proba: np.ndarray) -> list[dict]:
    """Actual join rate for each score band -- checks the score means what it says."""
    from src.scorer import BANDS  # local import to avoid a cycle at import time

    rows = []
    score = proba * 100
    for name, lo, hi in BANDS:
        mask = (score >= lo) & (score < hi)
        rows.append(
            {
                "band": name,
                "score_range": f"{lo}-{min(hi, 100) if hi <= 100 else 100}",
                "n": int(mask.sum()),
                "actual_join_rate": round(float(y_true[mask].mean()), 3) if mask.any() else None,
            }
        )
    return rows


def calibration_deciles(y_true: np.ndarray, proba: np.ndarray) -> list[dict]:
    """Split the test set into 10 equal-size groups by score and compare
    the average predicted score with the share that actually joined."""
    order = np.argsort(proba)
    rows = []
    for idx in np.array_split(order, 10):
        rows.append(
            {
                "score_min": int(round(proba[idx].min() * 100)),
                "score_max": int(round(proba[idx].max() * 100)),
                "n": int(len(idx)),
                "mean_predicted": round(float(proba[idx].mean()), 3),
                "actual_join_rate": round(float(y_true[idx].mean()), 3),
            }
        )
    return rows


FIELD_LABELS = {
    "course": "Course", "source": "Source", "location": "Location",
    "follow_up_bucket": "Follow-ups", "log_response_time": "Response time",
    "attended_demo": "Attended demo", "asked_about_fees": "Asked about fees",
}


def readable_coefficients(prep, clf) -> list[dict]:
    """Every model weight with a human label, for the 'what drives the score' chart."""
    out = []
    groups = transformed_feature_groups(prep)
    cat = prep.named_transformers_["cat"]
    values = [str(v) for cats in cat.categories_ for v in cats]
    values += ["slower reply", "yes", "yes"]
    for g, v, c in zip(groups, values, clf.coef_[0]):
        out.append({"field": FIELD_LABELS[g], "value": v, "weight": round(float(c), 3)})
    return sorted(out, key=lambda r: -r["weight"])


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "enquiries.csv")
    X = build_features(df)
    y = df["joined"].to_numpy()

    X_train, X_test, y_train, y_test, df_train, df_test = train_test_split(
        X, y, df, test_size=0.2, stratify=y, random_state=SEED
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    lr_oof = cross_val_predict(make_lr(), X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    hgb_oof = cross_val_predict(make_hgb(), X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    threshold = best_f1_threshold(y_train, lr_oof)

    lr = make_lr().fit(X_train, y_train)
    hgb = make_hgb().fit(X_train, y_train)
    lr_test = lr.predict_proba(X_test)[:, 1]
    hgb_test = hgb.predict_proba(X_test)[:, 1]
    hgb_threshold = best_f1_threshold(y_train, hgb_oof)

    # Pieces needed to explain a single prediction (see src/scorer.py)
    prep = lr.named_steps["prep"]
    clf = lr.named_steps["clf"]
    train_matrix = prep.transform(X_train)
    train_matrix = train_matrix.toarray() if hasattr(train_matrix, "toarray") else train_matrix

    bundle = {
        "model_version": MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pipeline": lr,
        "threshold": threshold,
        "coef": clf.coef_[0],
        "intercept": float(clf.intercept_[0]),
        "column_means": train_matrix.mean(axis=0),
        "column_groups": transformed_feature_groups(prep),
        "base_rate": float(y_train.mean()),
        # what the model has "seen" -- used to flag out-of-range inputs
        "train_ranges": {
            "response_time_hours": [float(df_train["response_time_hours"].min()), float(df_train["response_time_hours"].max())],
            "num_follow_ups": [int(df_train["num_follow_ups"].min()), int(df_train["num_follow_ups"].max())],
        },
    }
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(bundle, ROOT / "models" / "lead_scorer.joblib")

    # Coefficients grouped by raw field -> "which inputs matter most overall"
    importance: dict[str, float] = {}
    for g, c in zip(bundle["column_groups"], clf.coef_[0]):
        importance[g] = max(importance.get(g, 0.0), abs(float(c)))

    metrics = {
        "model_version": MODEL_VERSION,
        "trained_at": bundle["trained_at"],
        "data": {
            "rows": int(len(df)),
            "train_rows": int(len(y_train)),
            "test_rows": int(len(y_test)),
            "join_rate": round(float(y.mean()), 3),
        },
        "cross_validation_roc_auc": {
            "logistic_regression": round(roc_auc_score(y_train, lr_oof), 3),
            "gradient_boosting": round(roc_auc_score(y_train, hgb_oof), 3),
        },
        "test": {
            "logistic_regression": evaluate(y_test, lr_test, threshold),
            "gradient_boosting": evaluate(y_test, hgb_test, hgb_threshold),
            "baseline_random_order_precision": round(float(y_test.mean()), 3),
        },
        "score_bands_test": band_table(y_test, lr_test),
        "calibration_deciles_test": calibration_deciles(y_test, lr_test),
        "largest_coefficient_by_field": dict(sorted(importance.items(), key=lambda kv: -kv[1])),
        "coefficients": readable_coefficients(prep, clf),
        "chosen_model": "logistic_regression",
    }
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
