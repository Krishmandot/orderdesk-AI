"""
fairness.py – Held-out demographic fairness audit for OrderDesk AI.

Fixes over v1:
  - Runs strictly on held-out test customers (models/test_split.csv), never training data
  - Uses config.RISK_MEDIUM as the approval threshold (single source of truth)
  - Reports group error rates (FPR, FNR) alongside approval rates & 95% CIs
  - Reports Demographic Parity Difference (DPD), Disparate Impact Ratio (DIR),
    FPR gap, and FNR gap with sample-size caveats
"""

import numpy as np
import pandas as pd

import config


def _group_metrics(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    rows = []
    for grp_val, g in df.groupby(group_col):
        n = len(g)
        approved = g["approved"].values
        y_true = g["label"].values  # 1 = actually paid late, 0 = on-time
        y_pred_late = 1 - approved

        app_rate = float(approved.mean())
        # Normal approx 95% CI half-width for approval rate
        se = np.sqrt(app_rate * (1.0 - app_rate) / max(n, 1))
        ci_half = 1.96 * se

        on_time_mask = y_true == 0
        late_mask = y_true == 1

        # FPR: predicted late (not approved) among actual on-time customers
        fpr = float(y_pred_late[on_time_mask].mean()) if on_time_mask.any() else float("nan")
        # FNR: predicted approved among actual late customers
        fnr = float(approved[late_mask].mean()) if late_mask.any() else float("nan")

        rows.append({
            group_col: grp_val,
            "n": n,
            "approval_rate": round(app_rate * 100, 1),
            "ci_95_margin": round(ci_half * 100, 1),
            "fpr_pct": round(fpr * 100, 1) if not np.isnan(fpr) else None,
            "fnr_pct": round(fnr * 100, 1) if not np.isnan(fnr) else None,
            "avg_risk_score": round(float(g["risk_score"].mean()) * 100, 1),
            "true_late_rate": round(float(y_true.mean()) * 100, 1),
        })
    return pd.DataFrame(rows)


def run_fairness_audit() -> dict:
    test_path = config.MODELS_DIR / "test_split.csv"
    if not test_path.exists():
        raise FileNotFoundError("models/test_split.csv not found. Run risk_model.py first.")

    df = pd.read_csv(test_path)
    # Use the exact threshold from config.py (risk < RISK_MEDIUM -> approved/reduced credit)
    df["approved"] = (df["risk_score"] < config.RISK_MEDIUM).astype(int)

    gender_table = _group_metrics(df, "owner_gender")
    area_table = _group_metrics(df, "area")

    def _dpd(tbl: pd.DataFrame) -> float:
        r = tbl["approval_rate"] / 100.0
        return round(float(r.max() - r.min()), 4)

    def _dir(tbl: pd.DataFrame) -> float:
        r = tbl["approval_rate"] / 100.0
        return round(float(r.min() / r.max()), 4) if r.max() > 0 else float("nan")

    def _gap(tbl: pd.DataFrame, col: str) -> float:
        vals = tbl[col].dropna() / 100.0
        return round(float(vals.max() - vals.min()), 4) if len(vals) >= 2 else float("nan")

    metrics = {
        "threshold_used": config.RISK_MEDIUM,
        "n_test_total": int(len(df)),
        "gender_dpd": _dpd(gender_table),
        "gender_dir": _dir(gender_table),
        "gender_fpr_gap": _gap(gender_table, "fpr_pct"),
        "gender_fnr_gap": _gap(gender_table, "fnr_pct"),
        "area_dpd": _dpd(area_table),
        "area_dir": _dir(area_table),
        "area_fpr_gap": _gap(area_table, "fpr_pct"),
        "area_fnr_gap": _gap(area_table, "fnr_pct"),
    }

    min_area_n = int(area_table["n"].min())
    interpretations = [
        f"Gender DIR = {metrics['gender_dir']:.2f}, DPD = {metrics['gender_dpd']:.3f}, "
        f"FPR gap = {metrics['gender_fpr_gap']:.3f}, FNR gap = {metrics['gender_fnr_gap']:.3f}.",
        f"Area DIR = {metrics['area_dir']:.2f}, DPD = {metrics['area_dpd']:.3f}, "
        f"FPR gap = {metrics['area_fpr_gap']:.3f}, FNR gap = {metrics['area_fnr_gap']:.3f} "
        f"(smallest area subgroup n={min_area_n}; small-sample noise applies).",
    ]

    note = (
        "Audit runs strictly on the held-out test set using config.RISK_MEDIUM. "
        "Because synthetic data has no real demographic correlation, passing this check "
        "does NOT guarantee fairness on real-world distributor data."
    )

    return {
        "gender_table": gender_table,
        "area_table": area_table,
        "metrics": metrics,
        "interpretations": interpretations,
        "note": note,
    }


if __name__ == "__main__":
    res = run_fairness_audit()
    print("\n=== HELD-OUT GENDER FAIRNESS AUDIT ===")
    print(res["gender_table"].to_string(index=False))
    print("\n=== HELD-OUT AREA FAIRNESS AUDIT ===")
    print(res["area_table"].to_string(index=False))
    print("\n=== SUMMARY METRICS ===")
    for k, v in res["metrics"].items():
        print(f"  {k}: {v}")
    for line in res["interpretations"]:
        print(" ", line)
    print(f"\nNote: {res['note']}")
