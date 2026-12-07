"""FastAPI real-time fraud scoring, local TreeSHAP explanation, and cost-triage service."""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from scipy.special import expit

from src.models.cost_triage import (
    DECISION_LABELS,
    TriageEconomics,
    assign_triage_decisions,
    compute_dynamic_thresholds,
    compute_expected_action_costs,
    simulate_holdout_from_compact,
)
from src.utils.config import load_config, load_metrics_summary, resolve_path

FREE_EMAIL_DOMAINS = frozenset(
    {"gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "aol.com", "icloud.com", "live.com", "msn.com"}
)

_STATE: dict[str, Any] = {}


def _ensure_loaded() -> dict[str, Any]:
    """Load serialized model bundle and compact holdout table once."""
    if "bundle" not in _STATE:
        cfg = load_config()
        app_data_dir = resolve_path(cfg["paths"]["app_data_dir"])
        _STATE["bundle"] = joblib.load(resolve_path(cfg["paths"]["bundle_path"]))
        _STATE["compact_holdout"] = pd.read_parquet(app_data_dir / "holdout_eval_compact.parquet")
        _STATE["compact_val"] = pd.read_parquet(app_data_dir / "val_eval_compact.parquet")
        _STATE["metrics"] = load_metrics_summary(cfg["paths"]["metrics_summary_path"])
    return _STATE


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Preload bundle and compact evaluation data on startup."""
    _ensure_loaded()
    yield
    _STATE.clear()


app = FastAPI(
    title="Real-Time Fraud Cost Triage API",
    version="0.1.0",
    description="Sub-50ms IEEE-CIS fraud scoring, TreeSHAP attribution, and amount-aware 3-zone cost triage.",
    lifespan=lifespan,
)


class TransactionScoreRequest(BaseModel):
    """Real-time payment authorization payload with optional precomputed velocity signals."""

    TransactionAmt: float = Field(default=145.0, gt=0.0, le=1_000_000.0)
    ProductCD: Literal["W", "H", "C", "S", "R"] = "W"
    card1: float = 9500.0
    card2: float = 360.0
    card4: str = "visa"
    card6: str = "debit"
    addr1: float = 299.0
    P_emaildomain: str = "gmail.com"
    R_emaildomain: str = "MISSING"
    DeviceType: str = "MISSING"
    has_identity: int = Field(default=0, ge=0, le=1)
    hour_of_day: float = Field(default=14.0, ge=0.0, lt=24.0)
    card_txn_cnt_1h: float = Field(default=0.0, ge=0.0)
    card_txn_cnt_24h: float = Field(default=1.0, ge=0.0)
    card_amt_ratio: float = Field(default=1.0, ge=0.0)
    device_distinct_cards_7d: float = Field(default=1.0, ge=0.0)
    card_distinct_emails_7d: float = Field(default=1.0, ge=0.0)
    use_rolling_calibrator: bool = False
    feature_overrides: dict[str, float] = Field(default_factory=dict)


class TriagePolicyRequest(BaseModel):
    """Unit economics and operational constraints for Holdout triage simulation."""

    chargeback_principal_mult: float = Field(default=1.0, ge=0.5, le=2.0)
    chargeback_fee_usd: float = Field(default=20.0, ge=0.0, le=250.0)
    false_decline_margin_rate: float = Field(default=0.20, ge=0.01, le=0.80)
    false_decline_insult_usd: float = Field(default=5.0, ge=0.0, le=100.0)
    review_ops_cost_usd: float = Field(default=3.50, ge=0.0, le=50.0)
    review_dropoff_rate: float = Field(default=0.15, ge=0.0, le=0.60)
    review_fraud_catch_rate: float = Field(default=0.85, ge=0.10, le=1.0)
    ops_review_cap_pct: float = Field(default=0.02, ge=0.0, le=0.20)
    period: Literal["all_holdout", "early_holdout", "late_holdout"] = "all_holdout"
    use_recalibrated: bool = False


def _assemble_feature_vector(req: TransactionScoreRequest, bundle: dict[str, Any]) -> np.ndarray:
    """Assemble 1xF float32 feature array aligned with Train medians and encoders."""
    feature_cols: list[str] = bundle["feature_cols"]
    medians: dict[str, float] = bundle["train_medians"]
    cat_maps: dict[str, dict[str, int]] = bundle["categorical_mappings"]
    freq_maps: dict[str, dict[str, float]] = bundle["categorical_freq_maps"]

    row_vals: dict[str, float] = dict(medians)
    amt = float(req.TransactionAmt)
    row_vals["TransactionAmt"] = amt
    row_vals["log1p_amt"] = float(np.log1p(amt))
    row_vals["amt_cents"] = float(amt - np.floor(amt))
    row_vals["is_round_dollar"] = float(abs(amt - round(amt)) < 1e-4)

    hr = float(req.hour_of_day)
    row_vals["hour_of_day"] = hr
    row_vals["hour_sin"] = float(np.sin(2.0 * np.pi * hr / 24.0))
    row_vals["hour_cos"] = float(np.cos(2.0 * np.pi * hr / 24.0))
    row_vals["is_night_hour"] = float(hr < 6.0 or hr >= 23.0)

    row_vals["card1"] = float(req.card1)
    row_vals["card2"] = float(req.card2)
    row_vals["addr1"] = float(req.addr1)
    row_vals["has_identity"] = float(req.has_identity)

    p_em = str(req.P_emaildomain or "MISSING")
    r_em = str(req.R_emaildomain or "MISSING")
    row_vals["email_domain_match"] = float(p_em != "MISSING" and p_em == r_em)
    row_vals["p_email_is_free"] = float(p_em in FREE_EMAIL_DOMAINS)
    row_vals["r_email_present"] = float(r_em != "MISSING")

    row_vals["card_txn_cnt_1h"] = float(req.card_txn_cnt_1h)
    row_vals["card_txn_cnt_24h"] = float(req.card_txn_cnt_24h)
    row_vals["card_amt_ratio"] = float(req.card_amt_ratio)
    row_vals["device_distinct_cards_7d"] = float(req.device_distinct_cards_7d)
    row_vals["card_distinct_emails_7d"] = float(req.card_distinct_emails_7d)

    cat_inputs = {
        "ProductCD": req.ProductCD,
        "card4": req.card4,
        "card6": req.card6,
        "P_emaildomain": p_em,
        "R_emaildomain": r_em,
        "DeviceType": req.DeviceType,
    }
    for col, raw_val in cat_inputs.items():
        ord_key = f"{col}_ord"
        if ord_key in row_vals and col in cat_maps:
            row_vals[ord_key] = float(cat_maps[col].get(raw_val, 0))
        freq_key = f"{col}_freq"
        if freq_key in row_vals and col in freq_maps:
            row_vals[freq_key] = float(freq_maps[col].get(raw_val, 0.0))

    for k, v in req.feature_overrides.items():
        if k in row_vals:
            row_vals[k] = float(v)

    vec = np.array([[row_vals[c] for c in feature_cols]], dtype=np.float32)
    return vec


@app.get("/health")
def health() -> dict[str, Any]:
    """Liveness check verifying model bundle and verified p95 latency SLA."""
    state = _ensure_loaded()
    bundle = state["bundle"]
    metrics = state["metrics"]
    return {
        "status": "ok",
        "winner_model": bundle["winner_name"],
        "calibrator": bundle["calibrator_name"],
        "n_features": len(bundle["feature_cols"]),
        "verified_p95_latency_ms": metrics.get("modeling", {}).get("latency", {}).get("p95_ms"),
    }


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    """Return model governance, calibration, Month-6 recalibration, and unit economics."""
    state = _ensure_loaded()
    metrics = state["metrics"]
    return {
        "dataset": metrics.get("data_quality", {}).get("dataset"),
        "total_rows": metrics.get("data_quality", {}).get("total_rows"),
        "modeling": metrics.get("modeling", {}),
        "recalibration": {
            "lag_days": metrics.get("recalibration", {}).get("lag_days"),
            "ece_reduction_pct": metrics.get("recalibration", {}).get("ece_reduction_pct"),
            "incremental_savings_usd": metrics.get("recalibration", {}).get("incremental_savings_usd"),
        },
        "base_economics": state["bundle"]["base_economics"],
        "base_shadow_price_usd": state["bundle"]["base_shadow_price"],
    }


@app.post("/score-transaction")
def score_transaction(req: TransactionScoreRequest) -> dict[str, Any]:
    """Score one transaction in real time with TreeSHAP drivers and 3-zone cost triage."""
    state = _ensure_loaded()
    bundle = state["bundle"]
    feature_cols: list[str] = bundle["feature_cols"]
    model = bundle["model"]

    t0 = time.perf_counter()
    x = _assemble_feature_vector(req, bundle)

    if hasattr(model, "predict") and not hasattr(model, "predict_proba"):
        contrib = model.predict(x, pred_contrib=True)[0]
        raw_p = float(expit(float(np.sum(contrib))))
        shap_row = contrib[:-1]
    elif hasattr(model, "booster_"):
        contrib = model.booster_.predict(x, pred_contrib=True)[0]
        raw_p = float(expit(float(np.sum(contrib))))
        shap_row = contrib[:-1]
    else:
        raw_p = float(model.predict_proba(x)[0, 1])
        shap_row = np.zeros(len(feature_cols), dtype=np.float64)

    cal = bundle["rolling_calibrator"] if req.use_rolling_calibrator else bundle["calibrator"]
    cal_p = float(cal.predict(np.array([raw_p]))[0])

    econ = TriageEconomics(**bundle["base_economics"])
    shadow_price = float(bundle["base_shadow_price"])
    amt = float(req.TransactionAmt)

    dec_id = int(assign_triage_decisions(np.array([cal_p]), np.array([amt]), econ, shadow_price=shadow_price)[0])
    t_rev, t_blk, t_dir = compute_dynamic_thresholds(amt, econ, shadow_price=shadow_price)
    e_app, e_rev, e_dec = compute_expected_action_costs(cal_p, amt, econ, shadow_price=shadow_price)

    top_idx = np.argsort(-np.abs(shap_row))[:5]
    top_drivers = [
        {
            "feature": feature_cols[int(i)],
            "value": round(float(x[0, int(i)]), 4),
            "shap_contribution": round(float(shap_row[int(i)]), 5),
            "direction": "increases_fraud_risk" if shap_row[int(i)] > 0 else "reduces_fraud_risk",
        }
        for i in top_idx
    ]
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return {
        "transaction_amt_usd": amt,
        "raw_probability": round(raw_p, 6),
        "calibrated_probability": round(cal_p, 6),
        "calibrator_mode": "rolling_recalibrated" if req.use_rolling_calibrator else "frozen_month4",
        "triage_decision": DECISION_LABELS[dec_id],
        "dynamic_thresholds": {
            "t_review": round(float(t_rev), 5),
            "t_block": round(float(t_blk), 5),
            "t_direct": round(float(t_dir), 5),
        },
        "expected_costs_usd": {
            "approve": round(float(e_app), 2),
            "step_up_review": round(float(e_rev), 2),
            "decline": round(float(e_dec), 2),
        },
        "top_shap_drivers": top_drivers,
        "inference_latency_ms": latency_ms,
    }


@app.post("/triage-policy")
def triage_policy(req: TriagePolicyRequest) -> dict[str, Any]:
    """Simulate exact 3-zone cost triage P&L across Holdout under custom unit economics."""
    state = _ensure_loaded()
    compact_hold: pd.DataFrame = state["compact_holdout"]
    compact_val: pd.DataFrame = state["compact_val"]
    if compact_hold.empty:
        raise HTTPException(status_code=503, detail="Holdout bundle unavailable.")

    econ = TriageEconomics(
        chargeback_principal_mult=req.chargeback_principal_mult,
        chargeback_fee_usd=req.chargeback_fee_usd,
        false_decline_margin_rate=req.false_decline_margin_rate,
        false_decline_insult_usd=req.false_decline_insult_usd,
        review_ops_cost_usd=req.review_ops_cost_usd,
        review_dropoff_rate=req.review_dropoff_rate,
        review_fraud_catch_rate=req.review_fraud_catch_rate,
        ops_review_cap_pct=req.ops_review_cap_pct,
    )
    prob_col = "prob_recalibrated" if req.use_recalibrated else "prob_calibrated"
    return simulate_holdout_from_compact(
        compact_df=compact_hold,
        econ=econ,
        prob_col=prob_col,
        period_filter=req.period,
        val_probs=compact_val["prob_calibrated"].to_numpy(dtype=np.float64),
        val_amts=compact_val["TransactionAmt"].to_numpy(dtype=np.float64),
    )
