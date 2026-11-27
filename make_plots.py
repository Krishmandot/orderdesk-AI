"""
make_plots.py - Presentation-ready evaluation plots for the OrderDesk risk model.

Run from the project folder:   python make_plots.py
Output: PNG files (300 dpi) in the plots/ folder, ready to insert into PowerPoint.

Uses the held-out test set that risk_model.py already saved (models/test_split.csv),
so every number comes from data the model did not train on.
"""

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
OUT = ROOT / "plots"
OUT.mkdir(exist_ok=True)

FEATURES = joblib.load(MODELS / "feature_names.joblib")
metrics = joblib.load(MODELS / "metrics.joblib")
model = joblib.load(MODELS / "risk_model.joblib")
test = pd.read_csv(MODELS / "test_split.csv")
X, y = test[FEATURES].copy(), test["label"].values
prob = model.predict_proba(X)[:, 1]
THRESH = float(metrics.get("threshold_used", 0.5))
MODEL_NAME = metrics.get("chosen_model", "Risk model")
CLEAN_AUC = roc_auc_score(y, prob)
rng = np.random.default_rng(42)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=300)
    plt.close(fig)
    print("saved", OUT / name)


# 1. Calibration + ROC (stacked, like your patient-level figure) ------------------
def calibration_and_roc():
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5, 8))

    frac_pos, mean_pred = calibration_curve(y, prob, n_bins=6, strategy="quantile")
    counts = np.histogram(prob, bins=np.quantile(prob, np.linspace(0, 1, 7)))[0]
    ax1.plot([0, 1], [0, 1], "--", color="tab:blue", label="Perfect calibration")
    ax1.plot(mean_pred, frac_pos, "-", color="tab:orange")
    ax1.scatter(mean_pred, frac_pos, s=30 + 400 * counts / counts.max(),
                color="tab:blue", label="Observed bins", zorder=3)
    brier = brier_score_loss(y, prob)
    ax1.set_title(f"Calibration (Brier = {brier:.3f})")
    ax1.set_xlabel("Mean predicted late-payment probability")
    ax1.set_ylabel("Observed late-payment frequency")
    ax1.set_xlim(-0.02, 1.02); ax1.set_ylim(-0.02, 1.02)
    ax1.legend(loc="upper left"); ax1.grid(alpha=0.3)

    fpr, tpr, _ = roc_curve(y, prob)
    lo, hi = metrics.get("auc_ci_low"), metrics.get("auc_ci_high")
    ci = f", 95% CI {lo:.2f}-{hi:.2f}" if lo is not None else ""
    ax2.plot(fpr, tpr, color="tab:blue", lw=2, label=f"{MODEL_NAME} (AUROC = {CLEAN_AUC:.3f}{ci})")
    ax2.plot([0, 1], [0, 1], "--", color="tab:orange", label="Chance")
    ax2.set_title(f"ROC Curve (n = {len(y)} test customers)")
    ax2.set_xlabel("False positive rate"); ax2.set_ylabel("True positive rate")
    ax2.legend(loc="lower right", fontsize=8); ax2.grid(alpha=0.3)
    save(fig, "1_calibration_roc.png")


# 2. Selective prediction: risk-coverage ----------------------------------------
def risk_coverage():
    # Confidence = distance from 0.5. Keep the most confident predictions first;
    # "risk" is the error rate among the predictions we keep.
    conf = np.abs(prob - 0.5)
    order = np.argsort(-conf)
    wrong = ((prob >= THRESH).astype(int) != y)[order]
    n = len(y)
    coverage = np.arange(1, n + 1) / n
    risk = np.cumsum(wrong) / np.arange(1, n + 1)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(coverage, risk, color="tab:blue", lw=2)
    ax.set_title("Selective Prediction Risk-Coverage Curve")
    ax.set_xlabel("Coverage (share of orders decided automatically)")
    ax.set_ylabel("Risk (error rate)")
    ax.set_xlim(0, 1); ax.set_ylim(0, max(0.2, risk.max() * 1.2)); ax.grid(alpha=0.3)
    save(fig, "2_risk_coverage.png")


# 3. Robustness: AUROC under input corruptions (severity 1-5) ------------------
def corrupt(df, kind, sev):
    d = df.copy()
    sd = df.std().replace(0, 1)
    f = sev / 5.0  # 0.2 ... 1.0
    if kind == "gaussian_noise":      # measurement noise on every feature
        d = d + rng.normal(0, 0.15 * sev, d.shape) * sd.values
    elif kind == "missing_values":    # random cells replaced by the median
        mask = rng.random(d.shape) < 0.10 * sev
        d = d.mask(mask, df.median(), axis=1)
    elif kind == "amount_shift":      # invoice amounts mis-recorded (x0.5 to x2)
        d["avg_invoice_amount"] *= np.exp(rng.normal(0, 0.15 * sev, len(d)))
    elif kind == "swap_history":      # payment history mixed up between customers
        cols = ["avg_days_late", "pct_on_time", "pct_very_late", "recent_late_count"]
        idx = rng.random(len(d)) < 0.15 * sev
        d.loc[idx, cols] = d.loc[idx, cols].sample(frac=1, random_state=sev).values
    return d


def robustness():
    kinds = ["gaussian_noise", "missing_values", "amount_shift", "swap_history"]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for k in kinds:
        aucs = []
        for sev in range(1, 6):
            runs = [roc_auc_score(y, model.predict_proba(corrupt(X, k, sev))[:, 1]) for _ in range(10)]
            aucs.append(np.mean(runs))
        ax.plot(range(1, 6), aucs, marker="o", label=k)
    ax.axhline(CLEAN_AUC, ls="--", color="tab:blue", label=f"Clean AUROC = {CLEAN_AUC:.3f}")
    ax.set_title("Robustness Under Input Corruptions")
    ax.set_xlabel("Corruption severity"); ax.set_ylabel("AUROC")
    ax.set_xticks(range(1, 6)); ax.set_ylim(0, 1.0)
    ax.legend(fontsize=8, loc="lower left"); ax.grid(alpha=0.3)
    save(fig, "3_robustness.png")


# 4. Feature contribution by class (the tabular equivalent of Grad-CAM) --------
def feature_contributions():
    import shap  # only needed for this chart
    scaler = joblib.load(MODELS / "risk_scaler.joblib")
    explainer = joblib.load(MODELS / "shap_explainer.joblib")
    sv = np.abs(explainer.shap_values(scaler.transform(X)))
    sv = sv[0] if isinstance(sv, list) else sv
    late, ontime = sv[y == 1].mean(0), sv[y == 0].mean(0)
    late, ontime = 100 * late / late.sum(), 100 * ontime / ontime.sum()
    order = np.argsort(-(late + ontime))[:7]
    pretty = [FEATURES[i].replace("_", " ") for i in order]
    pos = np.arange(len(order)); w = 0.38
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(pos - w / 2, ontime[order], w, color="tab:blue", label="Paid on time")
    ax.bar(pos + w / 2, late[order], w, color="tab:orange", label="Paid late")
    ax.set_xticks(pos); ax.set_xticklabels(pretty, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Normalized SHAP contribution (%)")
    ax.set_title("What the Model Relies On, by Customer Class")
    ax.legend(); fig.tight_layout()
    save(fig, "4_feature_contributions.png")


if __name__ == "__main__":
    print(f"Model: {MODEL_NAME} | test n = {len(y)} | late rate = {y.mean():.3f} | AUROC = {CLEAN_AUC:.3f}")
    calibration_and_roc()
    risk_coverage()
    robustness()
    try:
        feature_contributions()
    except Exception as e:  # keep the other plots even if SHAP is unavailable
        print("Skipped feature-contribution chart:", e)
