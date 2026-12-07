"""Amount-aware 3-zone expected-cost triage and Lagrangian review queue optimizer.

Kept intentionally decoupled from heavy training/ETL libraries so Streamlit Cloud
can import and execute exact cost simulations in milliseconds.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

DECISION_APPROVE = 0
DECISION_REVIEW = 1
DECISION_DECLINE = 2

DECISION_LABELS: dict[int, str] = {
    DECISION_APPROVE: "APPROVE",
    DECISION_REVIEW: "STEP_UP_REVIEW",
    DECISION_DECLINE: "DECLINE",
}


@dataclass(frozen=True)
class TriageEconomics:
    """Unit economics and operational capacity constraints for 3-zone fraud triage."""

    chargeback_principal_mult: float = 1.0
    chargeback_fee_usd: float = 20.0
    false_decline_margin_rate: float = 0.20
    false_decline_insult_usd: float = 5.0
    review_ops_cost_usd: float = 3.50
    review_dropoff_rate: float = 0.15
    review_fraud_catch_rate: float = 0.85
    ops_review_cap_pct: float = 0.02

    def to_dict(self) -> dict[str, float]:
        """Serialize economics parameters to plain float dict."""
        return {k: float(v) for k, v in asdict(self).items()}


def compute_loss_vectors(
    amts: np.ndarray | float,
    econ: TriageEconomics,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute vector chargeback loss L_cb(A) and false-decline loss L_fd(A)."""
    a = np.asarray(amts, dtype=np.float64)
    l_cb = econ.chargeback_principal_mult * a + econ.chargeback_fee_usd
    l_fd = econ.false_decline_margin_rate * a + econ.false_decline_insult_usd
    return l_cb, l_fd


def compute_expected_action_costs(
    probs: np.ndarray | float,
    amts: np.ndarray | float,
    econ: TriageEconomics,
    shadow_price: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute expected cost of APPROVE, STEP_UP_REVIEW (with shadow price), and DECLINE."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    l_cb, l_fd = compute_loss_vectors(amts, econ)

    e_approve = p * l_cb
    e_decline = (1.0 - p) * l_fd
    e_review = (
        econ.review_ops_cost_usd
        + float(shadow_price)
        + p * (1.0 - econ.review_fraud_catch_rate) * l_cb
        + (1.0 - p) * econ.review_dropoff_rate * l_fd
    )
    return e_approve, e_review, e_decline


def compute_dynamic_thresholds(
    amts: np.ndarray | float,
    econ: TriageEconomics,
    shadow_price: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return closed-form amount-aware thresholds (t_review, t_block, t_direct)."""
    l_cb, l_fd = compute_loss_vectors(amts, econ)
    c_eff = econ.review_ops_cost_usd + float(shadow_price)
    r_catch = econ.review_fraud_catch_rate
    alpha_drop = econ.review_dropoff_rate

    # E_approve == E_review => p*(r_catch*L_cb + alpha_drop*L_fd) = c_eff + alpha_drop*L_fd
    denom_rev = np.maximum(r_catch * l_cb + alpha_drop * l_fd, 1e-9)
    t_review = np.clip((c_eff + alpha_drop * l_fd) / denom_rev, 0.0, 1.0)

    # E_review == E_decline => p*((1 - r_catch)*L_cb + (1 - alpha_drop)*L_fd) = (1 - alpha_drop)*L_fd - c_eff
    denom_blk = np.maximum((1.0 - r_catch) * l_cb + (1.0 - alpha_drop) * l_fd, 1e-9)
    t_block = np.clip(((1.0 - alpha_drop) * l_fd - c_eff) / denom_blk, 0.0, 1.0)

    # Direct Approve vs Decline boundary: p*L_cb == (1-p)*L_fd
    t_direct = np.clip(l_fd / np.maximum(l_cb + l_fd, 1e-9), 0.0, 1.0)
    return t_review, t_block, t_direct


def assign_triage_decisions(
    probs: np.ndarray,
    amts: np.ndarray,
    econ: TriageEconomics,
    shadow_price: float = 0.0,
) -> np.ndarray:
    """Assign each transaction to APPROVE (0), STEP_UP_REVIEW (1), or DECLINE (2)."""
    e_app, e_rev, e_dec = compute_expected_action_costs(probs, amts, econ, shadow_price=shadow_price)
    costs = np.vstack([e_app, e_rev, e_dec])
    return np.argmin(costs, axis=0).astype(np.int8)


def fit_review_shadow_price(
    probs: np.ndarray,
    amts: np.ndarray,
    econ: TriageEconomics,
    n_iter: int = 55,
) -> float:
    """Solve 1D Lagrangian dual shadow price >= 0 enforcing review rate <= ops_review_cap_pct."""
    cap = float(np.clip(econ.ops_review_cap_pct, 0.0, 1.0))
    if cap <= 0.0:
        return 1e6

    base_dec = assign_triage_decisions(probs, amts, econ, shadow_price=0.0)
    if float(np.mean(base_dec == DECISION_REVIEW)) <= cap:
        return 0.0

    lo = 0.0
    hi = max(50.0, float(np.percentile(amts, 99)) * econ.chargeback_principal_mult + econ.chargeback_fee_usd)
    while float(np.mean(assign_triage_decisions(probs, amts, econ, shadow_price=hi) == DECISION_REVIEW)) > cap:
        hi *= 2.0
        if hi > 1e7:
            break

    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        rev_rate = float(np.mean(assign_triage_decisions(probs, amts, econ, shadow_price=mid) == DECISION_REVIEW))
        if rev_rate > cap:
            lo = mid
        else:
            hi = mid
    return float(hi)


def evaluate_triage_decisions(
    decisions: np.ndarray,
    y_true: np.ndarray,
    amts: np.ndarray,
    econ: TriageEconomics,
    policy_name: str = "Policy",
) -> dict[str, Any]:
    """Compute exact realized P&L, fraud capture, false-decline, and queue metrics."""
    dec = np.asarray(decisions, dtype=np.int8)
    y = np.asarray(y_true, dtype=np.float64)
    a = np.asarray(amts, dtype=np.float64)
    l_cb, l_fd = compute_loss_vectors(a, econ)

    is_app = dec == DECISION_APPROVE
    is_rev = dec == DECISION_REVIEW
    is_dec = dec == DECISION_DECLINE

    cb_loss = np.where(is_app, y * l_cb, np.where(is_rev, y * (1.0 - econ.review_fraud_catch_rate) * l_cb, 0.0))
    fd_loss = np.where(is_dec, (1.0 - y) * l_fd, np.where(is_rev, (1.0 - y) * econ.review_dropoff_rate * l_fd, 0.0))
    ops_cost = np.where(is_rev, econ.review_ops_cost_usd, 0.0)

    total_cost = float(np.sum(cb_loss + fd_loss + ops_cost))
    approve_all_cost = float(np.sum(y * l_cb))
    net_savings = approve_all_cost - total_cost
    cost_red_pct = (100.0 * net_savings / approve_all_cost) if approve_all_cost > 0 else 0.0

    total_fraud_amt = float(np.sum(y * a))
    prevented_fraud_amt = float(
        np.sum(np.where(is_dec, y * a, np.where(is_rev, y * econ.review_fraud_catch_rate * a, 0.0)))
    )
    fraud_dollar_capture_pct = (100.0 * prevented_fraud_amt / total_fraud_amt) if total_fraud_amt > 0 else 0.0

    n_legit = float(np.sum(1.0 - y))
    legit_lost_cnt = float(
        np.sum(np.where(is_dec, 1.0 - y, np.where(is_rev, (1.0 - y) * econ.review_dropoff_rate, 0.0)))
    )
    false_decline_rate_pct = (100.0 * legit_lost_cnt / n_legit) if n_legit > 0 else 0.0

    n_total = max(len(y), 1)
    return {
        "policy": policy_name,
        "n_txns": int(len(y)),
        "total_cost_usd": round(total_cost, 2),
        "approve_all_cost_usd": round(approve_all_cost, 2),
        "net_savings_usd": round(net_savings, 2),
        "cost_reduction_pct": round(cost_red_pct, 2),
        "chargeback_loss_usd": round(float(np.sum(cb_loss)), 2),
        "false_decline_loss_usd": round(float(np.sum(fd_loss)), 2),
        "review_ops_cost_usd": round(float(np.sum(ops_cost)), 2),
        "fraud_dollar_capture_pct": round(fraud_dollar_capture_pct, 2),
        "false_decline_rate_pct": round(false_decline_rate_pct, 3),
        "legit_approval_rate_pct": round(100.0 - false_decline_rate_pct, 3),
        "approve_rate_pct": round(100.0 * float(np.sum(is_app)) / n_total, 2),
        "review_rate_pct": round(100.0 * float(np.sum(is_rev)) / n_total, 2),
        "decline_rate_pct": round(100.0 * float(np.sum(is_dec)) / n_total, 2),
    }


def evaluate_all_policies_on_arrays(
    probs: np.ndarray,
    y_true: np.ndarray,
    amts: np.ndarray,
    econ: TriageEconomics,
    shadow_price: float,
    heuristic_flags: np.ndarray | None = None,
    f1_cutoff: float = 0.35,
    topk_cutoff: float = 0.45,
) -> list[dict[str, Any]]:
    """Benchmark 6 triage policies identically on any evaluation slice."""
    n = len(y_true)
    rows: list[dict[str, Any]] = []

    dec_approve_all = np.full(n, DECISION_APPROVE, dtype=np.int8)
    rows.append(evaluate_triage_decisions(dec_approve_all, y_true, amts, econ, "Approve All (No Defense)"))

    if heuristic_flags is not None:
        dec_heur = np.where(heuristic_flags >= 1, DECISION_DECLINE, DECISION_APPROVE).astype(np.int8)
        rows.append(evaluate_triage_decisions(dec_heur, y_true, amts, econ, "Heuristic Velocity Rules"))

    dec_fixed_50 = np.where(probs >= 0.50, DECISION_DECLINE, DECISION_APPROVE).astype(np.int8)
    rows.append(evaluate_triage_decisions(dec_fixed_50, y_true, amts, econ, "Fixed Cutoff (p >= 0.50)"))

    dec_f1 = np.where(probs >= f1_cutoff, DECISION_DECLINE, DECISION_APPROVE).astype(np.int8)
    rows.append(evaluate_triage_decisions(dec_f1, y_true, amts, econ, "Fixed F1-Optimal Cutoff"))

    dec_topk = np.where(probs >= topk_cutoff, DECISION_DECLINE, DECISION_APPROVE).astype(np.int8)
    rows.append(evaluate_triage_decisions(dec_topk, y_true, amts, econ, "Fixed Top-K Block"))

    dec_3zone = assign_triage_decisions(probs, amts, econ, shadow_price=shadow_price)
    rows.append(evaluate_triage_decisions(dec_3zone, y_true, amts, econ, "Amount-Aware 3-Zone Triage"))
    return rows


def simulate_holdout_from_compact(
    compact_df: pd.DataFrame,
    econ: TriageEconomics,
    prob_col: str = "prob_calibrated",
    period_filter: str = "all_holdout",
    val_probs: np.ndarray | None = None,
    val_amts: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run exact vectorized 3-zone optimization and policy comparison on compact Holdout bundle."""
    if period_filter == "early_holdout":
        sub = compact_df.loc[compact_df["split_id"] == 2]
    elif period_filter == "late_holdout":
        sub = compact_df.loc[compact_df["split_id"] == 3]
    else:
        sub = compact_df.loc[compact_df["split_id"].isin([2, 3])]

    probs = sub[prob_col].to_numpy(dtype=np.float64)
    amts = sub["TransactionAmt"].to_numpy(dtype=np.float64)
    y_true = sub["isFraud"].to_numpy(dtype=np.float64)

    fit_p = val_probs if val_probs is not None else probs
    fit_a = val_amts if val_amts is not None else amts
    shadow_price = fit_review_shadow_price(fit_p, fit_a, econ)

    dec_3zone = assign_triage_decisions(probs, amts, econ, shadow_price=shadow_price)
    res_3zone = evaluate_triage_decisions(dec_3zone, y_true, amts, econ, "Amount-Aware 3-Zone Triage")

    dec_fixed_50 = np.where(probs >= 0.50, DECISION_DECLINE, DECISION_APPROVE).astype(np.int8)
    res_fixed_50 = evaluate_triage_decisions(dec_fixed_50, y_true, amts, econ, "Fixed Cutoff (p >= 0.50)")

    dec_approve_all = np.full(len(y_true), DECISION_APPROVE, dtype=np.int8)
    res_approve_all = evaluate_triage_decisions(dec_approve_all, y_true, amts, econ, "Approve All (No Defense)")

    res_3zone["shadow_price_usd"] = round(shadow_price, 4)
    res_3zone["lift_vs_fixed50_usd"] = round(res_3zone["net_savings_usd"] - res_fixed_50["net_savings_usd"], 2)
    return {
        "economics": econ.to_dict(),
        "period": period_filter,
        "shadow_price_usd": round(shadow_price, 4),
        "triage_3zone": res_3zone,
        "fixed_cutoff_50": res_fixed_50,
        "approve_all": res_approve_all,
    }
