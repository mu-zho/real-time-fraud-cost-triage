"""Exact mathematical checks for asymmetric 3-zone cost triage and Lagrangian solver."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.cost_triage import (
    DECISION_APPROVE,
    DECISION_DECLINE,
    DECISION_REVIEW,
    TriageEconomics,
    assign_triage_decisions,
    compute_dynamic_thresholds,
    evaluate_triage_decisions,
    fit_review_shadow_price,
    simulate_holdout_from_compact,
)
from src.utils.config import load_metrics_summary, resolve_path


def test_dynamic_thresholds_adapt_monotonically_to_transaction_amount() -> None:
    """Higher ticket exposure lowers t_review(A) and widens the step-up review band."""
    econ = TriageEconomics()
    amts = np.array([150.0, 300.0, 800.0, 2000.0])
    t_rev, t_blk, _ = compute_dynamic_thresholds(amts, econ, shadow_price=10.0)
    assert np.all(np.diff(t_rev) < 0)
    assert np.all(np.diff(t_blk) > 0)


def test_tiny_tickets_bypass_costly_manual_review_band() -> None:
    """When review ops cost outweighs margin exposure on tiny tickets, review band collapses cleanly."""
    econ = TriageEconomics(review_ops_cost_usd=5.0)
    probs = np.linspace(0.0, 1.0, 21)
    amts = np.full(21, 12.0)
    decs = assign_triage_decisions(probs, amts, econ, shadow_price=10.0)
    assert DECISION_REVIEW not in decs
    assert DECISION_APPROVE in decs and DECISION_DECLINE in decs


def test_lagrangian_dual_respects_review_capacity_cap() -> None:
    """Shadow price solver must keep review allocation at or below ops_review_cap_pct."""
    rng = np.random.default_rng(7)
    probs = rng.uniform(0.01, 0.70, size=5000)
    amts = rng.lognormal(mean=5.2, sigma=0.8, size=5000)
    econ = TriageEconomics(ops_review_cap_pct=0.02)

    lam = fit_review_shadow_price(probs, amts, econ)
    decs = assign_triage_decisions(probs, amts, econ, shadow_price=lam)
    review_share = float(np.mean(decs == DECISION_REVIEW))
    assert lam >= 0.0
    assert review_share <= econ.ops_review_cap_pct + 1e-4


def test_evaluate_triage_decisions_exact_arithmetic() -> None:
    """Verify realized cost math across Approve, Review, and Decline rows."""
    econ = TriageEconomics(
        chargeback_principal_mult=1.0,
        chargeback_fee_usd=20.0,
        false_decline_margin_rate=0.20,
        false_decline_insult_usd=5.0,
        review_ops_cost_usd=3.50,
        review_dropoff_rate=0.15,
        review_fraud_catch_rate=0.85,
    )
    decs = np.array([DECISION_APPROVE, DECISION_REVIEW, DECISION_DECLINE], dtype=np.int8)
    y = np.array([1.0, 1.0, 0.0])
    amts = np.array([100.0, 200.0, 100.0])

    res = evaluate_triage_decisions(decs, y, amts, econ, "ExactCheck")
    # Row 0 (Approve fraud $100): 120.0
    # Row 1 (Review fraud $200): 3.5 + 0.15 * 220.0 = 36.5
    # Row 2 (Decline legit $100): 0.20 * 100 + 5 = 25.0
    expected_total = 120.0 + 36.5 + 25.0
    expected_approve_all = 120.0 + 220.0
    assert np.isclose(res["total_cost_usd"], expected_total)
    assert np.isclose(res["approve_all_cost_usd"], expected_approve_all)
    assert np.isclose(res["net_savings_usd"], expected_approve_all - expected_total)


def test_3zone_triage_beats_baselines_on_holdout() -> None:
    """3-Zone Triage must outperform Approve-All and Fixed p>=0.50 in both Early and Late Holdout."""
    metrics = load_metrics_summary()
    for key in ("holdout_combined_policies", "early_holdout_policies", "late_holdout_policies"):
        by_name = {r["policy"]: r for r in metrics["optimization"][key]}
        assert by_name["Amount-Aware 3-Zone Triage"]["net_savings_usd"] > by_name["Fixed Cutoff (p >= 0.50)"]["net_savings_usd"]
        assert by_name["Amount-Aware 3-Zone Triage"]["net_savings_usd"] > 0.0


def test_compact_simulator_matches_metrics_summary_base_case_exactly() -> None:
    """Streamlit/API compact simulator must reproduce Base Case Holdout savings with 0.00% error."""
    metrics = load_metrics_summary()
    base_econ = TriageEconomics(**metrics["optimization"]["base_economics"])
    hold_df = pd.read_parquet(resolve_path("app/data/holdout_eval_compact.parquet"))
    val_df = pd.read_parquet(resolve_path("app/data/val_eval_compact.parquet"))

    sim = simulate_holdout_from_compact(
        compact_df=hold_df,
        econ=base_econ,
        prob_col="prob_calibrated",
        period_filter="all_holdout",
        val_probs=val_df["prob_calibrated"].to_numpy(dtype=np.float64),
        val_amts=val_df["TransactionAmt"].to_numpy(dtype=np.float64),
    )
    reported = [
        r for r in metrics["optimization"]["holdout_combined_policies"] if r["policy"] == "Amount-Aware 3-Zone Triage"
    ][0]
    assert np.isclose(sim["triage_3zone"]["net_savings_usd"], reported["net_savings_usd"], atol=1.0)
