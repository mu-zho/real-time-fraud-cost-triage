"""Evidently temporal drift audit and payment-rail false-decline parity governance."""

from __future__ import annotations

import gc
from typing import Any

import numpy as np
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from src.models.cost_triage import (
    TriageEconomics,
    assign_triage_decisions,
    evaluate_triage_decisions,
)
from src.utils.config import load_config, load_metrics_summary, resolve_path, update_metrics_summary


def _extract_evidently_drift(ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> dict[str, Any]:
    """Run Evidently DataDriftPreset and extract structured column drift statistics."""
    report = Report(metrics=[DataDriftPreset()])
    snapshot = report.run(reference_data=ref_df, current_data=cur_df)
    snap_dict = snapshot.dict()

    drifted_count = 0
    drift_share = 0.0
    columns: list[dict[str, Any]] = []

    for m in snap_dict.get("metrics", []):
        m_cfg = m.get("config", {})
        m_type = str(m_cfg.get("type", ""))
        if "DriftedColumnsCount" in m_type:
            val = m.get("value", {})
            drifted_count = int(round(float(val.get("count", 0))))
            drift_share = round(float(val.get("share", 0.0)), 4)
        elif "ValueDrift" in m_type:
            col = str(m_cfg.get("column", ""))
            method = str(m_cfg.get("method", ""))
            thresh = float(m_cfg.get("threshold", 0.1))
            stat_val = float(m.get("value", 0.0))
            is_p_val = "p_value" in method.lower()
            is_drifted = (stat_val < thresh) if is_p_val else (stat_val >= thresh)
            columns.append(
                {
                    "column": col,
                    "method": method,
                    "threshold": thresh,
                    "stat_value": round(stat_val, 5),
                    "drifted": bool(is_drifted),
                    "ref_mean": round(float(ref_df[col].mean()), 4),
                    "cur_mean": round(float(cur_df[col].mean()), 4),
                }
            )

    columns.sort(
        key=lambda r: (
            not r["drifted"],
            -r["stat_value"] if "p_value" not in r["method"].lower() else r["stat_value"],
        )
    )
    return {
        "reference_rows": int(len(ref_df)),
        "current_rows": int(len(cur_df)),
        "monitored_columns": len(ref_df.columns),
        "drifted_columns_count": drifted_count,
        "drift_share_pct": round(drift_share * 100.0, 2),
        "columns": columns,
    }


def _compute_segment_parity(
    compact_hold: pd.DataFrame,
    econ: TriageEconomics,
    shadow_price: float,
) -> list[dict[str, Any]]:
    """Audit false-decline rate, approval rate, and fraud dollar capture across ProductCD and card4."""
    probs = compact_hold["prob_calibrated"].to_numpy(dtype=np.float64)
    amts = compact_hold["TransactionAmt"].to_numpy(dtype=np.float64)
    y_true = compact_hold["isFraud"].to_numpy(dtype=np.float64)
    decs = assign_triage_decisions(probs, amts, econ, shadow_price=shadow_price)

    rows: list[dict[str, Any]] = []
    for dim_col in ("ProductCD", "card4"):
        vals = compact_hold[dim_col].astype(str)
        top_cats = vals.value_counts().head(6).index.tolist()
        for cat in top_cats:
            mask = (vals == cat).to_numpy()
            if int(np.sum(mask)) < 100:
                continue
            pnl = evaluate_triage_decisions(
                decs[mask], y_true[mask], amts[mask], econ, policy_name=f"{dim_col}:{cat}"
            )
            rows.append(
                {
                    "dimension": dim_col,
                    "segment": cat,
                    "n_txns": pnl["n_txns"],
                    "fraud_rate_pct": round(100.0 * float(np.mean(y_true[mask])), 3),
                    "fraud_capture_pct": pnl["fraud_dollar_capture_pct"],
                    "false_decline_rate_pct": pnl["false_decline_rate_pct"],
                    "legit_approval_rate_pct": pnl["legit_approval_rate_pct"],
                    "review_rate_pct": pnl["review_rate_pct"],
                    "decline_rate_pct": pnl["decline_rate_pct"],
                    "net_savings_usd": pnl["net_savings_usd"],
                }
            )
    return rows


def run_drift_and_governance_audit(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run Evidently temporal feature drift + operational segment parity audit."""
    cfg = cfg or load_config()
    metrics = load_metrics_summary(cfg["paths"]["metrics_summary_path"])
    top_shap = [r["feature"] for r in metrics["modeling"]["top_shap_features"][:14]]
    monitored_cols = list(dict.fromkeys(["TransactionAmt", *top_shap]))[:15]

    feat_path = resolve_path(cfg["data"]["features_parquet_path"])
    read_cols = ["split_id", *monitored_cols]
    df = pd.read_parquet(feat_path, columns=read_cols)

    # Fill missing values with Train medians so Evidently Wasserstein/PSI runs cleanly
    train_df = df.loc[df["split_id"] == 0, monitored_cols].copy()
    early_df = df.loc[df["split_id"] == 2, monitored_cols].copy()
    late_df = df.loc[df["split_id"] == 3, monitored_cols].copy()
    del df
    gc.collect()

    medians = train_df.median().fillna(0.0)
    train_df = train_df.fillna(medians)
    early_df = early_df.fillna(medians)
    late_df = late_df.fillna(medians)

    sample_n = min(40000, len(train_df), len(early_df), len(late_df))
    ref_sample = train_df.sample(n=sample_n, random_state=42).reset_index(drop=True)
    early_sample = early_df.sample(n=sample_n, random_state=42).reset_index(drop=True)
    late_sample = late_df.sample(n=sample_n, random_state=42).reset_index(drop=True)

    print(f"[drift] Running Evidently DataDriftPreset on {sample_n:,} rows x {len(monitored_cols)} features ...")
    drift_early = _extract_evidently_drift(ref_sample, early_sample)
    drift_late = _extract_evidently_drift(ref_sample, late_sample)

    # Build compact comparison dataframe for dashboard & PDF
    early_map = {r["column"]: r for r in drift_early["columns"]}
    late_map = {r["column"]: r for r in drift_late["columns"]}
    drift_table_rows: list[dict[str, Any]] = []
    for col in monitored_cols:
        e_row = early_map.get(col, {})
        l_row = late_map.get(col, {})
        drift_table_rows.append(
            {
                "feature": col,
                "method": l_row.get("method", e_row.get("method", "wasserstein")),
                "train_mean": round(float(ref_sample[col].mean()), 4),
                "early_m5_mean": round(float(early_sample[col].mean()), 4),
                "late_m6_mean": round(float(late_sample[col].mean()), 4),
                "early_m5_stat": e_row.get("stat_value", 0.0),
                "late_m6_stat": l_row.get("stat_value", 0.0),
                "early_drifted": bool(e_row.get("drifted", False)),
                "late_drifted": bool(l_row.get("drifted", False)),
            }
        )

    app_data_dir = resolve_path(cfg["paths"]["app_data_dir"])
    compact_hold = pd.read_parquet(app_data_dir / "holdout_eval_compact.parquet")
    econ = TriageEconomics(**cfg["triage"])
    val_shadow = float(metrics["optimization"]["val_shadow_price_usd"])
    parity_rows = _compute_segment_parity(compact_hold, econ, val_shadow)

    pd.DataFrame(drift_table_rows).to_parquet(app_data_dir / "drift_summary.parquet", index=False)
    pd.DataFrame(parity_rows).to_parquet(app_data_dir / "segment_parity.parquet", index=False)

    prod_fd_rates = [r["false_decline_rate_pct"] for r in parity_rows if r["dimension"] == "ProductCD"]
    max_fd_gap = round(max(prod_fd_rates) - min(prod_fd_rates), 3) if prod_fd_rates else 0.0

    governance = {
        "monitored_features": monitored_cols,
        "sample_rows_per_period": sample_n,
        "evidently_train_vs_early_m5": {
            "drifted_columns_count": drift_early["drifted_columns_count"],
            "monitored_columns": drift_early["monitored_columns"],
            "drift_share_pct": drift_early["drift_share_pct"],
        },
        "evidently_train_vs_late_m6": {
            "drifted_columns_count": drift_late["drifted_columns_count"],
            "monitored_columns": drift_late["monitored_columns"],
            "drift_share_pct": drift_late["drift_share_pct"],
        },
        "drift_comparison_table": drift_table_rows,
        "segment_parity": parity_rows,
        "max_product_cd_false_decline_gap_pp": max_fd_gap,
    }
    update_metrics_summary("governance", governance, cfg["paths"]["metrics_summary_path"])
    print(
        f"[drift] Early M5 drifted={drift_early['drifted_columns_count']}/{len(monitored_cols)} | "
        f"Late M6 drifted={drift_late['drifted_columns_count']}/{len(monitored_cols)} | "
        f"ProductCD max FD gap={max_fd_gap:.3f} pp"
    )
    return governance


def main() -> None:
    """CLI entrypoint for drift and segment parity governance audit."""
    run_drift_and_governance_audit()


if __name__ == "__main__":
    main()
