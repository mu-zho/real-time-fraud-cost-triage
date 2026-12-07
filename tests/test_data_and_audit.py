"""Data quality audit and chronological split boundary verification."""

from __future__ import annotations

from src.utils.config import load_json_file, load_metrics_summary, resolve_path


def test_data_quality_audit_matches_full_ieee_cis_population() -> None:
    """Verify full 590,540-row reconciliation and zero join fan-out."""
    audit = load_json_file(resolve_path("reports/data_quality_audit.json"))
    assert audit["total_rows"] == 590540
    assert audit["distinct_transaction_ids"] == 590540
    assert audit["duplicate_transaction_ids"] == 0
    assert audit["join_fanout_violations"] == 0
    assert audit["non_positive_amounts"] == 0
    assert audit["identity_matched_rows"] == 144233
    assert audit["pandera_passed"] is True


def test_chronological_splits_are_strictly_non_overlapping() -> None:
    """Month 1-3 Train, Month 4 Val, Month 5 Early Holdout, and Month 6 Late Holdout must be ordered."""
    audit = load_json_file(resolve_path("reports/data_quality_audit.json"))
    splits = audit["splits"]
    tr = splits["train_m1_m3"]
    va = splits["val_m4"]
    eh = splits["early_holdout_m5"]
    lh = splits["late_holdout_m6"]

    assert tr["max_dt"] < va["min_dt"]
    assert va["max_dt"] < eh["min_dt"]
    assert eh["max_dt"] < lh["min_dt"]
    assert tr["rows"] + va["rows"] + eh["rows"] + lh["rows"] == audit["total_rows"]


def test_monthly_trend_and_product_breakdown_reconcile() -> None:
    """Monthly row counts and ProductCD counts must sum to total population."""
    audit = load_json_file(resolve_path("reports/data_quality_audit.json"))
    assert sum(m["rows"] for m in audit["monthly_trend"]) == audit["total_rows"]
    assert sum(p["rows"] for p in audit["product_cd_breakdown"]) == audit["total_rows"]
    assert audit["total_frauds"] == sum(p["frauds"] for p in audit["product_cd_breakdown"])


def test_metrics_summary_contains_required_top_level_sections() -> None:
    """Single source of truth metrics_summary.json must expose all pipeline sections."""
    metrics = load_metrics_summary()
    for key in ("data_quality", "modeling", "optimization", "recalibration", "governance"):
        assert key in metrics and isinstance(metrics[key], dict)


def test_data_quality_parity_between_audit_and_metrics_summary() -> None:
    """Audit JSON and metrics_summary.json data_quality section must match identically."""
    audit = load_json_file(resolve_path("reports/data_quality_audit.json"))
    metrics = load_metrics_summary()
    assert metrics["data_quality"]["total_rows"] == audit["total_rows"]
    assert metrics["data_quality"]["total_fraud_usd"] == audit["total_fraud_usd"]
