"""
risk_model.py – Trains, calibrates, compares, and saves the late-payment risk model.

Temporal split (no label leakage):
  - Features: strictly from invoices with due_date < config.TRAINING_CUTOFF
  - Label:    1 if customer paid any invoice > config.LATE_THRESHOLD_DAYS late
              in [config.TRAINING_CUTOFF, config.LABEL_WINDOW_END), else 0.

Compares LogisticRegression vs XGBoost vs Calibrated XGBoost and reports:
  - ROC-AUC (with 95% bootstrap CI), PR-AUC, Brier Score, Accuracy, Precision, Recall, F1, Confusion Matrix.
"""

import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

import config
import db

FEATURE_COLS = [
    "avg_days_late",
    "std_days_late",
    "pct_on_time",
    "pct_very_late",
    "avg_invoice_amount",
    "outstanding_pct_limit",
    "recent_late_count",
    "order_frequency",
    "business_age",
    "invoice_count",
]


def build_temporal_dataset(customers_df: pd.DataFrame, invoices_df: pd.DataFrame) -> pd.DataFrame:
    inv_by_cust = {cid: grp for cid, grp in invoices_df.groupby("customer_id")}
    rows = []

    for _, cust in customers_df.iterrows():
        cid = cust["customer_id"]
        cust_inv = inv_by_cust.get(cid, pd.DataFrame(columns=invoices_df.columns))
        feats = db.compute_customer_features_from_invoices(
            cust.to_dict(), cust_inv, as_of_date=config.TRAINING_CUTOFF
        )
        future_inv = cust_inv[
            (cust_inv["due_date"] >= config.TRAINING_CUTOFF)
            & (cust_inv["due_date"] < config.LABEL_WINDOW_END)
        ]
        future_paid = future_inv[future_inv["status"] == "paid"]
        if len(future_paid) == 0:
            continue

        future_late = int((future_paid["days_late"].astype(float) > config.LATE_THRESHOLD_DAYS).any())
        feats["label"] = future_late
        feats["owner_gender"] = cust["owner_gender"]
        feats["area"] = cust["area"]
        rows.append(feats)

    return pd.DataFrame(rows)


def bootstrap_auc_ci(y_true: np.ndarray, y_prob: np.ndarray, n_boot: int = 1000, seed: int = 42):
    rng = np.random.default_rng(seed)
    aucs = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[idx], y_prob[idx]))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return float(lo), float(hi)


def _eval_model(name: str, y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred).tolist()
    return {
        "model": name,
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 3),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 3),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 3),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 3),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 3),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 3),
        "confusion_matrix": cm,
    }


def train_and_save():
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    db.init_db()

    customers_df = db.get_customers()
    with db.get_conn() as conn:
        invoices_df = pd.read_sql_query("SELECT * FROM invoices", conn)

    dataset = build_temporal_dataset(customers_df, invoices_df)
    trainable = dataset[dataset["has_enough_data"] == 1].copy()

    y = trainable["label"].values
    train_idx, test_idx = train_test_split(
        trainable.index, test_size=0.25, random_state=42, stratify=y
    )

    X_train, y_train = trainable.loc[train_idx, FEATURE_COLS], trainable.loc[train_idx, "label"].values
    X_test, y_test = trainable.loc[test_idx, FEATURE_COLS], trainable.loc[test_idx, "label"].values

    # 1. Baseline Logistic Regression
    lr_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    lr_pipe.fit(X_train, y_train)
    lr_eval = _eval_model("LogisticRegression", y_test, lr_pipe.predict_proba(X_test)[:, 1], config.RISK_MEDIUM)

    # 2. XGBoost (handles class imbalance via scale_pos_weight)
    pos_ratio = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    xgb_pipe = Pipeline([
        ("scaler", StandardScaler()),
        (
            "clf",
            XGBClassifier(
                n_estimators=100,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=2.0,
                scale_pos_weight=pos_ratio,
                eval_metric="logloss",
                random_state=42,
            ),
        ),
    ])
    xgb_pipe.fit(X_train, y_train)
    xgb_prob = xgb_pipe.predict_proba(X_test)[:, 1]
    xgb_eval = _eval_model("XGBoost", y_test, xgb_prob, config.RISK_MEDIUM)

    # 3. Calibrated XGBoost (isotonic/sigmoid probability calibration)
    cal_pipe = CalibratedClassifierCV(xgb_pipe, method="sigmoid", cv=3)
    cal_pipe.fit(X_train, y_train)
    cal_prob = cal_pipe.predict_proba(X_test)[:, 1]
    cal_eval = _eval_model("CalibratedXGBoost", y_test, cal_prob, config.RISK_MEDIUM)

    # Choose calibrated model if it improves Brier score without hurting ROC-AUC
    use_cal = cal_eval["brier"] <= xgb_eval["brier"] and cal_eval["roc_auc"] >= (xgb_eval["roc_auc"] - 0.01)
    chosen_model = cal_pipe if use_cal else xgb_pipe
    chosen_prob = cal_prob if use_cal else xgb_prob
    chosen_eval = cal_eval if use_cal else xgb_eval

    auc_lo, auc_hi = bootstrap_auc_ci(y_test, chosen_prob)

    # SHAP TreeExplainer on the underlying XGBoost classifier
    explainer = shap.TreeExplainer(xgb_pipe.named_steps["clf"])

    test_out = trainable.loc[test_idx].copy()
    test_out["risk_score"] = chosen_prob
    test_out.to_csv(config.MODELS_DIR / "test_split.csv", index=False)

    metrics = {
        "chosen_model": chosen_eval["model"],
        "auc": chosen_eval["roc_auc"],
        "auc_ci_low": round(auc_lo, 3),
        "auc_ci_high": round(auc_hi, 3),
        "pr_auc": chosen_eval["pr_auc"],
        "brier": chosen_eval["brier"],
        "accuracy": chosen_eval["accuracy"],
        "precision": chosen_eval["precision"],
        "recall": chosen_eval["recall"],
        "f1": chosen_eval["f1"],
        "confusion_matrix": chosen_eval["confusion_matrix"],
        "comparison": [lr_eval, xgb_eval, cal_eval],
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "test_positive_rate": round(float(y_test.mean()), 3),
        "threshold_used": config.RISK_MEDIUM,
    }

    joblib.dump(chosen_model, config.MODELS_DIR / "risk_model.joblib")
    joblib.dump(xgb_pipe.named_steps["scaler"], config.MODELS_DIR / "risk_scaler.joblib")
    joblib.dump(explainer, config.MODELS_DIR / "shap_explainer.joblib")
    joblib.dump(FEATURE_COLS, config.MODELS_DIR / "feature_names.joblib")
    joblib.dump(metrics, config.MODELS_DIR / "metrics.joblib")

    print("\n=== Temporal Risk Model Comparison (Held-out Test Set) ===")
    for row in metrics["comparison"]:
        print(
            f"  {row['model']:18s} | AUC={row['roc_auc']:.3f} | PR-AUC={row['pr_auc']:.3f} "
            f"| Brier={row['brier']:.4f} | Acc={row['accuracy']:.3f} | F1={row['f1']:.3f}"
        )
    print(f"\nSelected: {metrics['chosen_model']} | AUC {metrics['auc']:.3f} [95% CI: {metrics['auc_ci_low']:.3f}-{metrics['auc_ci_high']:.3f}]")
    return metrics


if __name__ == "__main__":
    train_and_save()
