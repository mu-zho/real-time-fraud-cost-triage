"""Model bundle size, calibration validity, Month-6 recalibration, and stress test assertions."""

from __future__ import annotations

import pandas as pd

from src.utils.config import load_metrics_summary, resolve_path


def test_cloud_bundle_and_app_data_respect_size_limits() -> None:
    """Serialized model <= 5 MB and total app/data/ <= 10 MB for Streamlit Cloud."""
    app_dir = resolve_path("app/data")
    bundle_mb = (app_dir / "fraud_bundle.joblib").stat().st_size / (1024 * 1024)
    total_mb = sum(p.stat().st_size for p in app_dir.rglob("*") if p.is_file()) / (1024 * 1024)
    assert bundle_mb <= 5.0
    assert total_mb <= 10.0


def test_compact_holdout_probabilities_are_bounded() -> None:
    """Both frozen and rolling recalibrated Holdout probabilities must lie in [0, 1]."""
    hold_df = pd.read_parquet(resolve_path("app/data/holdout_eval_compact.parquet"))
    assert hold_df["prob_calibrated"].between(0.0, 1.0).all()
    assert hold_df["prob_recalibrated"].between(0.0, 1.0).all()
    assert not hold_df.isna().any().any()


def test_calibration_and_month6_delayed_label_recalibration_metrics() -> None:
    """Verify calibration improves ECE/DWCE on Holdout and delayed rolling cuts Month-6 ECE."""
    metrics = load_metrics_summary()
    mod = metrics["modeling"]
    rec = metrics["recalibration"]

    assert mod["holdout_calibrated_ece"] < mod["holdout_raw_ece"]
    assert mod["holdout_calibrated_dwce"] < mod["holdout_raw_dwce"]
    assert rec["rolling_recalibrated"]["ece"] < rec["frozen"]["ece"]
    assert rec["rolling_recalibrated"]["dwce"] < rec["frozen"]["dwce"]
    assert rec["lag_days"] == 14


def test_monte_carlo_noise_stress_retains_majority_of_savings() -> None:
    """Score-noise perturbation must retain > 90% of Base Case net savings."""
    stress = load_metrics_summary()["optimization"]["stress_test_mc"]
    assert stress["n_draws"] == 5
    assert stress["retention_pct"] > 90.0
    assert stress["min_noisy_savings_usd"] > 300000.0


def test_verified_single_request_latency_meets_50ms_sla() -> None:
    """Recorded p95 single-transaction scoring + TreeSHAP + triage latency must be under 50 ms."""
    lat = load_metrics_summary()["modeling"]["latency"]
    assert lat["sla_passed"] is True
    assert lat["p95_ms"] < 50.0
    assert lat["shap_parity_max_diff"] < 1e-4
