"""5-model fraud benchmark, asymmetric calibration, Month-6 delayed-label recalibration, and SHAP."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import shap
from scipy.special import expit, logit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features.build_dataset import assert_clean_feature_matrix
from src.models.calibrators import IdentityCalibrator, IsotonicCalibrator, PlattLogitCalibrator
from src.models.cost_triage import (
    DECISION_LABELS,
    TriageEconomics,
    assign_triage_decisions,
    compute_dynamic_thresholds,
    compute_loss_vectors,
    evaluate_all_policies_on_arrays,
    evaluate_triage_decisions,
    fit_review_shadow_price,
)
from src.utils.config import load_config, load_json_file, resolve_path, update_metrics_summary


def compute_ece_and_dwce(
    y_true: np.ndarray,
    probs: np.ndarray,
    amts: np.ndarray,
    n_bins: int = 15,
) -> tuple[float, float, list[dict[str, Any]]]:
    """Compute Expected Calibration Error (ECE) and Dollar-Weighted Calibration Error (DWCE)."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    a = np.asarray(amts, dtype=np.float64)
    total_n = max(len(y), 1)
    total_amt = max(float(np.sum(a)), 1.0)

    # Quantile + uniform hybrid bins so sparse high-risk tail stays well-populated
    edges = np.unique(np.concatenate([[0.0], np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1)), [1.0]]))
    ece = 0.0
    dwce = 0.0
    curve_rows: list[dict[str, Any]] = []

    for b_idx in range(len(edges) - 1):
        lo, hi = float(edges[b_idx]), float(edges[b_idx + 1])
        if b_idx == len(edges) - 2:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        mean_p = float(np.mean(p[mask]))
        obs_rate = float(np.mean(y[mask]))
        bin_amt = float(np.sum(a[mask]))
        w_mean_p = float(np.sum(a[mask] * p[mask]) / max(bin_amt, 1.0))
        w_obs_rate = float(np.sum(a[mask] * y[mask]) / max(bin_amt, 1.0))

        ece += (cnt / total_n) * abs(mean_p - obs_rate)
        dwce += (bin_amt / total_amt) * abs(w_mean_p - w_obs_rate)
        curve_rows.append(
            {
                "bin_id": b_idx,
                "count": cnt,
                "bin_amt_usd": round(bin_amt, 2),
                "mean_pred_prob": round(mean_p, 6),
                "observed_fraud_rate": round(obs_rate, 6),
                "dollar_weighted_pred": round(w_mean_p, 6),
                "dollar_weighted_obs": round(w_obs_rate, 6),
            }
        )
    return float(ece), float(dwce), curve_rows


def _compute_heuristic_score(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Compute transparent velocity + high-ticket domain rule score and binary flag."""
    cnt_1h = np.log1p(np.clip(df["card_txn_cnt_1h"].to_numpy(dtype=np.float64), 0.0, 100.0))
    amt_ratio = np.log1p(np.clip(df["card_amt_ratio"].to_numpy(dtype=np.float64), 0.0, 50.0))
    dev_cards = np.clip(df["device_distinct_cards_7d"].to_numpy(dtype=np.float64), 0.0, 20.0)
    card_emails = np.clip(df["card_distinct_emails_7d"].to_numpy(dtype=np.float64), 0.0, 20.0)
    log_amt = df["log1p_amt"].to_numpy(dtype=np.float64)
    c1_val = np.log1p(np.clip(df["C1"].fillna(1.0).to_numpy(dtype=np.float64), 0.0, 200.0))

    raw_score = (
        0.55 * cnt_1h
        + 0.45 * amt_ratio
        + 0.35 * dev_cards
        + 0.30 * card_emails
        + 0.25 * c1_val
        + 0.20 * (log_amt - 4.0)
        - 4.4
    )
    probs = expit(raw_score)
    # Deterministic rules flag: rapid burst + elevated amount OR multi-card device fan-in
    flag = (
        ((df["card_txn_cnt_1h"].to_numpy() >= 3) & (df["TransactionAmt"].to_numpy() >= 150.0))
        | (df["device_distinct_cards_7d"].to_numpy() >= 3)
        | (df["card_amt_ratio"].to_numpy() >= 8.0)
    ).astype(np.int8)
    return probs.astype(np.float64), flag


def _make_focal_objective(gamma: float, alpha: float):
    """Return LightGBM custom binary focal loss objective (gradient, hessian)."""

    def _focal_obj(preds: np.ndarray, train_data: lgb.Dataset) -> tuple[np.ndarray, np.ndarray]:
        y = train_data.get_label()
        p = expit(preds)
        p = np.clip(p, 1e-6, 1.0 - 1e-6)
        alpha_t = np.where(y == 1, alpha, 1.0 - alpha)
        pt = np.where(y == 1, p, 1.0 - p)
        log_pt = np.log(pt)

        # Robust numerical gradient & positive-definite second-order approximation
        mod = (1.0 - pt) ** gamma
        sign = np.where(y == 1, -1.0, 1.0)
        grad = alpha_t * sign * mod * (gamma * pt * (-log_pt) + (1.0 - pt))
        # Positive smooth hessian bound
        hess = alpha_t * p * (1.0 - p) * np.maximum(mod * (1.0 + gamma * (1.0 - pt)), 0.05)
        return grad, hess

    return _focal_obj


def _make_logloss_eval():
    """Return LightGBM custom evaluation metric on raw margin predictions."""

    def _eval(preds: np.ndarray, eval_data: lgb.Dataset) -> tuple[str, float, bool]:
        y = eval_data.get_label()
        p = np.clip(expit(preds), 1e-6, 1.0 - 1e-6)
        loss = -float(np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
        return "custom_logloss", loss, False

    return _eval


def _fit_best_calibrator_on_val(
    raw_val: np.ndarray,
    y_val: np.ndarray,
    amts_val: np.ndarray,
    econ: TriageEconomics,
    seed: int,
) -> tuple[str, Any, np.ndarray, float, dict[str, dict[str, float]]]:
    """Compare Uncalibrated, Platt, and Isotonic via 5-fold OOF on Month 4 Val."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    candidates = {
        "Uncalibrated": IdentityCalibrator,
        "Platt Logit": PlattLogitCalibrator,
        "Isotonic": IsotonicCalibrator,
    }
    audit: dict[str, dict[str, float]] = {}
    best_name = "Platt Logit"
    best_savings = -1e18
    best_oof = raw_val.copy()

    for cname, cls in candidates.items():
        oof_p = np.zeros_like(raw_val, dtype=np.float64)
        for tr_idx, va_idx in skf.split(raw_val.reshape(-1, 1), y_val):
            cal = cls().fit(raw_val[tr_idx], y_val[tr_idx])
            oof_p[va_idx] = cal.predict(raw_val[va_idx])
        ece, dwce, _ = compute_ece_and_dwce(y_val, oof_p, amts_val)
        brier = float(brier_score_loss(y_val, oof_p))
        lam = fit_review_shadow_price(oof_p, amts_val, econ)
        dec = assign_triage_decisions(oof_p, amts_val, econ, shadow_price=lam)
        pnl = evaluate_triage_decisions(dec, y_val, amts_val, econ, cname)
        audit[cname] = {
            "ece": round(ece, 6),
            "dwce": round(dwce, 6),
            "brier": round(brier, 6),
            "val_net_savings_usd": pnl["net_savings_usd"],
            "val_shadow_price": round(lam, 4),
        }
        if pnl["net_savings_usd"] > best_savings:
            best_savings = pnl["net_savings_usd"]
            best_name = cname
            best_oof = oof_p

    final_cal = candidates[best_name]().fit(raw_val, y_val)
    final_lam = fit_review_shadow_price(best_oof, amts_val, econ)
    return best_name, final_cal, best_oof, final_lam, audit


def _run_delayed_label_recalibration(
    df_all: pd.DataFrame,
    raw_probs_all: np.ndarray,
    frozen_cal: Any,
    econ: TriageEconomics,
    val_shadow_price: float,
    lag_days: int = 14,
    rolling_window_days: int = 30,
) -> tuple[np.ndarray, dict[str, Any], list[dict[str, Any]], PlattLogitCalibrator]:
    """Simulate 14-day chargeback lag rolling Platt recalibration across Month 6 Late Holdout."""
    days = df_all["txn_day"].to_numpy(dtype=np.int32)
    y_all = df_all["isFraud"].to_numpy(dtype=np.float64)
    amts_all = df_all["TransactionAmt"].to_numpy(dtype=np.float64)
    late_mask = df_all["split_id"].to_numpy() == 3

    late_min = int(days[late_mask].min())
    late_max = int(days[late_mask].max())
    bins = list(range(late_min, late_max + 1, 7))
    if bins[-1] <= late_max:
        bins.append(late_max + 1)

    recal_probs_late = np.zeros(int(np.sum(late_mask)), dtype=np.float64)
    frozen_probs_late = frozen_cal.predict(raw_probs_all[late_mask])
    late_indices = np.where(late_mask)[0]
    weekly_rows: list[dict[str, Any]] = []
    latest_cal = PlattLogitCalibrator()

    for idx in range(len(bins) - 1):
        w_start, w_end = bins[idx], bins[idx + 1]
        mature_end = w_start - lag_days
        mature_start = mature_end - rolling_window_days
        mature_mask = (days >= mature_start) & (days < mature_end)

        block_global_mask = late_mask & (days >= w_start) & (days < w_end)
        block_local_mask = (days[late_mask] >= w_start) & (days[late_mask] < w_end)

        cal = PlattLogitCalibrator().fit(raw_probs_all[mature_mask], y_all[mature_mask])
        latest_cal = cal
        p_recal_blk = cal.predict(raw_probs_all[block_global_mask])
        p_frozen_blk = frozen_probs_late[block_local_mask]
        recal_probs_late[block_local_mask] = p_recal_blk

        y_blk = y_all[block_global_mask]
        a_blk = amts_all[block_global_mask]
        ece_f, dwce_f, _ = compute_ece_and_dwce(y_blk, p_frozen_blk, a_blk, n_bins=10)
        ece_r, dwce_r, _ = compute_ece_and_dwce(y_blk, p_recal_blk, a_blk, n_bins=10)

        lam_r = fit_review_shadow_price(raw_probs_all[mature_mask], amts_all[mature_mask], econ)
        # Recompute lam_r on calibrated mature scores for exact threshold parity
        lam_r = fit_review_shadow_price(cal.predict(raw_probs_all[mature_mask]), amts_all[mature_mask], econ)

        pnl_f = evaluate_triage_decisions(
            assign_triage_decisions(p_frozen_blk, a_blk, econ, shadow_price=val_shadow_price),
            y_blk,
            a_blk,
            econ,
            "Frozen Month-4",
        )
        pnl_r = evaluate_triage_decisions(
            assign_triage_decisions(p_recal_blk, a_blk, econ, shadow_price=lam_r),
            y_blk,
            a_blk,
            econ,
            "Delayed-Label Rolling",
        )
        weekly_rows.append(
            {
                "week_label": f"Days {w_start}-{w_end - 1}",
                "n_txns": int(len(y_blk)),
                "fraud_rate_pct": round(100.0 * float(np.mean(y_blk)), 3),
                "mature_train_rows": int(np.sum(mature_mask)),
                "frozen_ece": round(ece_f, 6),
                "recal_ece": round(ece_r, 6),
                "frozen_dwce": round(dwce_f, 6),
                "recal_dwce": round(dwce_r, 6),
                "frozen_savings_usd": pnl_f["net_savings_usd"],
                "recal_savings_usd": pnl_r["net_savings_usd"],
                "savings_delta_usd": round(pnl_r["net_savings_usd"] - pnl_f["net_savings_usd"], 2),
            }
        )

    y_late = y_all[late_indices]
    a_late = amts_all[late_indices]
    ece_f_all, dwce_f_all, _ = compute_ece_and_dwce(y_late, frozen_probs_late, a_late)
    ece_r_all, dwce_r_all, _ = compute_ece_and_dwce(y_late, recal_probs_late, a_late)
    brier_f = float(brier_score_loss(y_late, frozen_probs_late))
    brier_r = float(brier_score_loss(y_late, recal_probs_late))

    pnl_f_all = evaluate_triage_decisions(
        assign_triage_decisions(frozen_probs_late, a_late, econ, shadow_price=val_shadow_price),
        y_late,
        a_late,
        econ,
        "Frozen Month-4 Calibrator",
    )
    # Use mature Month 5 + early Month 6 shadow price for rolling evaluation summary
    mature_summary_mask = (days >= late_min - lag_days - rolling_window_days) & (days < late_min - lag_days)
    lam_rolling_summary = fit_review_shadow_price(
        latest_cal.predict(raw_probs_all[mature_summary_mask]), amts_all[mature_summary_mask], econ
    )
    pnl_r_all = evaluate_triage_decisions(
        assign_triage_decisions(recal_probs_late, a_late, econ, shadow_price=lam_rolling_summary),
        y_late,
        a_late,
        econ,
        "Delayed-Label Rolling Recalibrator",
    )

    summary = {
        "lag_days": lag_days,
        "rolling_window_days": rolling_window_days,
        "late_holdout_txns": int(len(y_late)),
        "late_holdout_fraud_rate_pct": round(100.0 * float(np.mean(y_late)), 3),
        "frozen": {
            "ece": round(ece_f_all, 6),
            "dwce": round(dwce_f_all, 6),
            "brier": round(brier_f, 6),
            **pnl_f_all,
        },
        "rolling_recalibrated": {
            "ece": round(ece_r_all, 6),
            "dwce": round(dwce_r_all, 6),
            "brier": round(brier_r, 6),
            **pnl_r_all,
        },
        "ece_reduction_pct": round(100.0 * (ece_f_all - ece_r_all) / max(ece_f_all, 1e-9), 2),
        "dwce_reduction_pct": round(100.0 * (dwce_f_all - dwce_r_all) / max(dwce_f_all, 1e-9), 2),
        "incremental_savings_usd": round(pnl_r_all["net_savings_usd"] - pnl_f_all["net_savings_usd"], 2),
        "weekly_breakdown": weekly_rows,
    }
    return recal_probs_late, summary, weekly_rows, latest_cal


def _compute_shap_and_latency(
    winner_code: str,
    winner_obj: Any,
    calibrator: Any,
    X_holdout: pd.DataFrame,
    y_holdout: np.ndarray,
    amts_holdout: np.ndarray,
    econ: TriageEconomics,
    shadow_price: float,
    feature_cols: list[str],
    asof_cols: set[str],
    sample_size: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute global TreeSHAP drivers and benchmark single-request inference latency."""
    rng = np.random.default_rng(seed)
    n_take = min(sample_size, len(X_holdout))
    fraud_idx = np.where(y_holdout == 1)[0]
    legit_idx = np.where(y_holdout == 0)[0]
    n_f = min(len(fraud_idx), n_take // 3)
    n_l = n_take - n_f
    sel_idx = np.concatenate(
        [rng.choice(fraud_idx, size=n_f, replace=False), rng.choice(legit_idx, size=n_l, replace=False)]
    )
    X_sample = X_holdout.iloc[sel_idx]

    if isinstance(winner_obj, lgb.Booster):
        contribs = winner_obj.predict(X_sample, pred_contrib=True)
        shap_vals = contribs[:, :-1]
        # Cross-check exact parity against shap.TreeExplainer on 100 rows
        expl = shap.TreeExplainer(winner_obj)
        shap_chk = expl.shap_values(X_sample.iloc[:100])
        if isinstance(shap_chk, list):
            shap_chk = shap_chk[1]
        max_diff = float(np.max(np.abs(shap_vals[:100] - shap_chk)))
    elif hasattr(winner_obj, "booster_"):
        booster = winner_obj.booster_
        contribs = booster.predict(X_sample, pred_contrib=True)
        shap_vals = contribs[:, :-1]
        max_diff = 0.0
    else:
        # Linear fallback
        scaler = winner_obj.named_steps["scaler"]
        clf = winner_obj.named_steps["clf"]
        imp = winner_obj.named_steps["imputer"]
        Xs = scaler.transform(imp.transform(X_sample))
        shap_vals = Xs * clf.coef_[0]
        max_diff = 0.0

    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    fraud_sub = shap_vals[:n_f]
    legit_sub = shap_vals[n_f:]
    mean_fraud = np.mean(fraud_sub, axis=0) if n_f > 0 else np.zeros(len(feature_cols))
    mean_legit = np.mean(legit_sub, axis=0) if n_l > 0 else np.zeros(len(feature_cols))

    total_abs = max(float(np.sum(mean_abs)), 1e-9)
    shap_df = (
        pd.DataFrame(
            {
                "feature": feature_cols,
                "mean_abs_shap": mean_abs,
                "share_pct": 100.0 * mean_abs / total_abs,
                "mean_shap_fraud": mean_fraud,
                "mean_shap_legit": mean_legit,
                "feature_group": [
                    "As-Of Velocity & Graph" if f in asof_cols else ("Vesta V-Feature" if f.startswith("V") else "Payment & Identity")
                    for f in feature_cols
                ],
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    # Single-request latency benchmark (200 sequential single-row scoring + SHAP + 3-zone triage)
    latencies_ms: list[float] = []
    bench_rows = X_holdout.iloc[:220].to_numpy(dtype=np.float32)
    bench_amts = amts_holdout[:220]
    booster_for_fast = winner_obj.booster_ if hasattr(winner_obj, "booster_") else winner_obj

    for i in range(220):
        row_arr = bench_rows[i : i + 1]
        amt_i = float(bench_amts[i])
        t0 = time.perf_counter()
        if isinstance(booster_for_fast, lgb.Booster):
            contrib_row = booster_for_fast.predict(row_arr, pred_contrib=True)[0]
            raw_margin = float(np.sum(contrib_row))
            raw_p = float(expit(raw_margin))
            _ = np.argpartition(np.abs(contrib_row[:-1]), -5)[-5:]
        else:
            raw_p = float(winner_obj.predict_proba(row_arr)[0, 1])
        cal_p = float(calibrator.predict(np.array([raw_p]))[0])
        _ = assign_triage_decisions(np.array([cal_p]), np.array([amt_i]), econ, shadow_price=shadow_price)
        _ = compute_dynamic_thresholds(amt_i, econ, shadow_price=shadow_price)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if i >= 20:  # exclude 20 warmup calls
            latencies_ms.append(dt_ms)

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    latency_stats = {
        "n_benchmarked_calls": int(len(lat_arr)),
        "p50_ms": round(float(np.percentile(lat_arr, 50)), 3),
        "p95_ms": round(float(np.percentile(lat_arr, 95)), 3),
        "p99_ms": round(float(np.percentile(lat_arr, 99)), 3),
        "mean_ms": round(float(np.mean(lat_arr)), 3),
        "sla_target_ms": 50.0,
        "sla_passed": bool(np.percentile(lat_arr, 95) < 50.0),
        "shap_parity_max_diff": round(max_diff, 8),
        "winner_code": winner_code,
    }
    return shap_df, latency_stats


def run_training_pipeline(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Train 5 models, run calibration & Month-6 delayed-label recalibration, and save compact bundle."""
    cfg = cfg or load_config()
    seed = int(cfg["project"]["seed"])
    np.random.seed(seed)

    feat_path = resolve_path(cfg["data"]["features_parquet_path"])
    meta = load_json_file(cfg["paths"]["feature_metadata_path"])
    feature_cols: list[str] = meta["feature_cols"]
    assert_clean_feature_matrix(feature_cols)

    df = pd.read_parquet(feat_path)
    split_id = df["split_id"].to_numpy(dtype=np.int8)
    y_all = df["isFraud"].to_numpy(dtype=np.int32)
    amts_all = df["TransactionAmt"].to_numpy(dtype=np.float64)
    days_all = df["txn_day"].to_numpy(dtype=np.int32)

    train_mask = split_id == 0
    val_mask = split_id == 1
    early_mask = split_id == 2
    late_mask = split_id == 3
    holdout_mask = early_mask | late_mask

    # Chronological early-stopping tail inside Month 1-3 Train (keeps Month 4 Val 100% unseen!)
    train_days = days_all[train_mask]
    es_cutoff_day = int(np.quantile(train_days, 0.85))
    tr_fit_mask = train_mask & (days_all < es_cutoff_day)
    tr_es_mask = train_mask & (days_all >= es_cutoff_day)

    X_all = df[feature_cols]
    X_fit, y_fit = X_all.loc[tr_fit_mask], y_all[tr_fit_mask]
    X_es, y_es = X_all.loc[tr_es_mask], y_all[tr_es_mask]
    y_val = y_all[val_mask]
    X_hold, y_hold = X_all.loc[holdout_mask], y_all[holdout_mask]

    econ = TriageEconomics(**cfg["triage"])
    mlflow_uri = cfg["modeling"]["mlflow_tracking_uri"]
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment(cfg["modeling"]["mlflow_experiment"])

    # Compute value-based sample weights strictly on tr_fit
    l_cb_fit, l_fd_fit = compute_loss_vectors(amts_all[tr_fit_mask], econ)
    raw_w = np.where(y_fit == 1, 1.0 + np.log1p(l_cb_fit / 50.0), 1.0 + 0.5 * np.log1p(l_fd_fit / 25.0))
    w_fit = raw_w / np.mean(raw_w)

    lgb_base_params = {
        "n_estimators": 650,
        "learning_rate": 0.045,
        "num_leaves": 48,
        "max_depth": 7,
        "min_child_samples": 90,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.65,
        "reg_alpha": 1.5,
        "reg_lambda": 5.0,
        "random_state": seed,
        "n_jobs": int(cfg["data"]["duckdb_threads"]),
        "verbose": -1,
    }

    models_store: dict[str, dict[str, Any]] = {}

    # 1. Heuristic Velocity Rule Baseline
    heur_probs_all, heur_flags_all = _compute_heuristic_score(df)
    models_store["heuristic_velocity"] = {
        "display_name": "Heuristic Velocity Rules",
        "obj": None,
        "raw_all": heur_probs_all,
    }

    # 2. L2 Logistic Regression
    print("[train] Fitting M2: L2 Logistic Regression ...")
    lr_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.25, max_iter=300, random_state=seed)),
        ]
    )
    lr_pipe.fit(X_fit, y_fit)
    models_store["logistic_l2"] = {
        "display_name": "L2 Logistic Regression",
        "obj": lr_pipe,
        "raw_all": lr_pipe.predict_proba(X_all)[:, 1].astype(np.float64),
    }

    # 3. Unweighted LightGBM
    print("[train] Fitting M3: Unweighted LightGBM ...")
    lgb_unw = lgb.LGBMClassifier(objective="binary", **lgb_base_params)
    lgb_unw.fit(
        X_fit,
        y_fit,
        eval_set=[(X_es, y_es)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    models_store["lgbm_unweighted"] = {
        "display_name": "Unweighted LightGBM",
        "obj": lgb_unw,
        "raw_all": lgb_unw.predict_proba(X_all)[:, 1].astype(np.float64),
    }

    # 4. Value-Weighted Asymmetric LightGBM
    print("[train] Fitting M4: Value-Weighted Asymmetric LightGBM ...")
    lgb_valw = lgb.LGBMClassifier(objective="binary", **lgb_base_params)
    lgb_valw.fit(
        X_fit,
        y_fit,
        sample_weight=w_fit,
        eval_set=[(X_es, y_es)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    models_store["lgbm_value_weighted"] = {
        "display_name": "Value-Weighted LightGBM",
        "obj": lgb_valw,
        "raw_all": lgb_valw.predict_proba(X_all)[:, 1].astype(np.float64),
    }

    # 5. Focal-Loss LightGBM Challenger
    print("[train] Fitting M5: Focal-Loss LightGBM (gamma=2.0) ...")
    dtrain = lgb.Dataset(X_fit, label=y_fit)
    des = lgb.Dataset(X_es, label=y_es, reference=dtrain)
    focal_params = {
        "learning_rate": 0.05,
        "num_leaves": 48,
        "max_depth": 7,
        "min_child_samples": 90,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.65,
        "reg_alpha": 1.5,
        "reg_lambda": 5.0,
        "seed": seed,
        "n_jobs": int(cfg["data"]["duckdb_threads"]),
        "verbose": -1,
        "objective": _make_focal_objective(
            gamma=float(cfg["modeling"]["focal_gamma"]),
            alpha=float(cfg["modeling"]["focal_alpha"]),
        ),
    }
    focal_booster = lgb.train(
        focal_params,
        dtrain,
        num_boost_round=550,
        valid_sets=[des],
        feval=_make_logloss_eval(),
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    focal_raw_margin = focal_booster.predict(X_all, raw_score=True)
    models_store["lgbm_focal_loss"] = {
        "display_name": "Focal-Loss LightGBM",
        "obj": focal_booster,
        "raw_all": expit(focal_raw_margin).astype(np.float64),
    }

    # Benchmark, calibrate on Month 4 Val, and log to MLflow
    benchmark_rows: list[dict[str, Any]] = []
    best_code = ""
    best_val_savings = -1e18
    best_cal_name = ""
    best_cal_obj: Any = None
    best_shadow_price = 0.0
    best_cal_audit: dict[str, dict[str, float]] = {}

    for code, entry in models_store.items():
        raw_all = entry["raw_all"]
        raw_val = raw_all[val_mask]
        cal_name, cal_obj, oof_val, val_lam, cal_audit = _fit_best_calibrator_on_val(
            raw_val, y_val, amts_all[val_mask], econ, seed
        )
        cal_all = cal_obj.predict(raw_all)
        entry["cal_all"] = cal_all
        entry["val_oof_cal"] = oof_val
        entry["cal_name"] = cal_name
        entry["cal_obj"] = cal_obj
        entry["val_shadow_price"] = val_lam

        val_pnl = evaluate_triage_decisions(
            assign_triage_decisions(cal_all[val_mask], amts_all[val_mask], econ, shadow_price=val_lam),
            y_val,
            amts_all[val_mask],
            econ,
            entry["display_name"],
        )
        hold_p = cal_all[holdout_mask]
        hold_a = amts_all[holdout_mask]
        hold_ece, hold_dwce, _ = compute_ece_and_dwce(y_hold, hold_p, hold_a)
        hold_pnl = evaluate_triage_decisions(
            assign_triage_decisions(hold_p, hold_a, econ, shadow_price=val_lam),
            y_hold,
            hold_a,
            econ,
            entry["display_name"],
        )
        roc_h = float(roc_auc_score(y_hold, hold_p))
        pr_h = float(average_precision_score(y_hold, hold_p))
        brier_h = float(brier_score_loss(y_hold, hold_p))

        row = {
            "model_code": code,
            "model_name": entry["display_name"],
            "calibrator": cal_name,
            "val_pr_auc": round(float(average_precision_score(y_val, cal_all[val_mask])), 4),
            "val_net_savings_usd": val_pnl["net_savings_usd"],
            "holdout_roc_auc": round(roc_h, 4),
            "holdout_pr_auc": round(pr_h, 4),
            "holdout_brier": round(brier_h, 5),
            "holdout_ece": round(hold_ece, 5),
            "holdout_dwce": round(hold_dwce, 5),
            "holdout_net_savings_usd": hold_pnl["net_savings_usd"],
            "holdout_fraud_capture_pct": hold_pnl["fraud_dollar_capture_pct"],
            "holdout_false_decline_pct": hold_pnl["false_decline_rate_pct"],
        }
        benchmark_rows.append(row)

        with mlflow.start_run(run_name=code):
            mlflow.log_params({"model_code": code, "calibrator": cal_name, "n_features": len(feature_cols)})
            mlflow.log_metrics(
                {
                    "val_pr_auc": row["val_pr_auc"],
                    "val_net_savings_usd": row["val_net_savings_usd"],
                    "holdout_roc_auc": row["holdout_roc_auc"],
                    "holdout_pr_auc": row["holdout_pr_auc"],
                    "holdout_ece": row["holdout_ece"],
                    "holdout_dwce": row["holdout_dwce"],
                    "holdout_net_savings_usd": row["holdout_net_savings_usd"],
                }
            )

        if val_pnl["net_savings_usd"] > best_val_savings:
            best_val_savings = val_pnl["net_savings_usd"]
            best_code = code
            best_cal_name = cal_name
            best_cal_obj = cal_obj
            best_shadow_price = val_lam
            best_cal_audit = cal_audit

    print(f"[train] Winner selected on Month 4 Val: {best_code} ({best_cal_name}), Val savings=${best_val_savings:,.2f}")
    win_entry = models_store[best_code]
    win_raw_all = win_entry["raw_all"]
    win_cal_all = win_entry["cal_all"]
    win_val_oof = win_entry["val_oof_cal"]

    # Tune F1-optimal and Top-K fixed cutoffs strictly on Month 4 Val
    val_p = win_cal_all[val_mask]
    best_f1_cut, best_f1_val = 0.50, -1.0
    for thr in np.linspace(0.08, 0.70, 63):
        pred = (val_p >= thr).astype(np.int32)
        tp = float(np.sum((pred == 1) & (y_val == 1)))
        fp = float(np.sum((pred == 1) & (y_val == 0)))
        fn = float(np.sum((pred == 0) & (y_val == 1)))
        f1 = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
        if f1 > best_f1_val:
            best_f1_val = f1
            best_f1_cut = float(thr)

    val_dec_3z = assign_triage_decisions(val_p, amts_all[val_mask], econ, shadow_price=best_shadow_price)
    target_intervene_rate = float(np.mean(val_dec_3z > 0))
    topk_cutoff = float(np.quantile(val_p, 1.0 - target_intervene_rate))

    # Full 6-policy Holdout benchmark (Early + Late + Combined)
    hold_policies = evaluate_all_policies_on_arrays(
        win_cal_all[holdout_mask],
        y_hold,
        amts_all[holdout_mask],
        econ,
        shadow_price=best_shadow_price,
        heuristic_flags=heur_flags_all[holdout_mask],
        f1_cutoff=best_f1_cut,
        topk_cutoff=topk_cutoff,
    )
    early_policies = evaluate_all_policies_on_arrays(
        win_cal_all[early_mask],
        y_all[early_mask],
        amts_all[early_mask],
        econ,
        shadow_price=best_shadow_price,
        heuristic_flags=heur_flags_all[early_mask],
        f1_cutoff=best_f1_cut,
        topk_cutoff=topk_cutoff,
    )
    late_policies = evaluate_all_policies_on_arrays(
        win_cal_all[late_mask],
        y_all[late_mask],
        amts_all[late_mask],
        econ,
        shadow_price=best_shadow_price,
        heuristic_flags=heur_flags_all[late_mask],
        f1_cutoff=best_f1_cut,
        topk_cutoff=topk_cutoff,
    )

    # Month-6 Delayed-Label Rolling Recalibration
    recal_late_probs, recal_summary, weekly_recal_rows, latest_rolling_cal = _run_delayed_label_recalibration(
        df_all=df,
        raw_probs_all=win_raw_all,
        frozen_cal=best_cal_obj,
        econ=econ,
        val_shadow_price=best_shadow_price,
        lag_days=int(cfg["modeling"]["chargeback_maturity_lag_days"]),
        rolling_window_days=int(cfg["modeling"]["rolling_window_days"]),
    )

    # Calibration reliability curves (uncalibrated vs calibrated on Holdout)
    _, _, cal_curve_rows = compute_ece_and_dwce(
        y_hold, win_cal_all[holdout_mask], amts_all[holdout_mask], n_bins=int(cfg["modeling"]["calibration_bins"])
    )
    raw_ece_h, raw_dwce_h, _ = compute_ece_and_dwce(
        y_hold, win_raw_all[holdout_mask], amts_all[holdout_mask], n_bins=int(cfg["modeling"]["calibration_bins"])
    )
    cal_ece_h, cal_dwce_h, _ = compute_ece_and_dwce(
        y_hold, win_cal_all[holdout_mask], amts_all[holdout_mask], n_bins=int(cfg["modeling"]["calibration_bins"])
    )

    # Scenario sensitivity table on combined Holdout
    scenario_rows: list[dict[str, Any]] = []
    for sc_name, sc_dict in cfg["scenarios"].items():
        sc_econ = TriageEconomics(**sc_dict)
        sc_lam = fit_review_shadow_price(win_val_oof, amts_all[val_mask], sc_econ)
        sc_3z = evaluate_triage_decisions(
            assign_triage_decisions(win_cal_all[holdout_mask], amts_all[holdout_mask], sc_econ, shadow_price=sc_lam),
            y_hold,
            amts_all[holdout_mask],
            sc_econ,
            sc_name,
        )
        sc_f50 = evaluate_triage_decisions(
            np.where(win_cal_all[holdout_mask] >= 0.50, 2, 0).astype(np.int8),
            y_hold,
            amts_all[holdout_mask],
            sc_econ,
            "Fixed p >= 0.50",
        )
        scenario_rows.append(
            {
                "scenario": sc_name,
                "cb_fee_usd": sc_econ.chargeback_fee_usd,
                "fd_margin_pct": round(100.0 * sc_econ.false_decline_margin_rate, 1),
                "review_ops_usd": sc_econ.review_ops_cost_usd,
                "ops_cap_pct": round(100.0 * sc_econ.ops_review_cap_pct, 1),
                "shadow_price_usd": round(sc_lam, 2),
                "triage_savings_usd": sc_3z["net_savings_usd"],
                "fixed50_savings_usd": sc_f50["net_savings_usd"],
                "lift_vs_fixed50_usd": round(sc_3z["net_savings_usd"] - sc_f50["net_savings_usd"], 2),
                "cost_reduction_pct": sc_3z["cost_reduction_pct"],
                "fraud_capture_pct": sc_3z["fraud_dollar_capture_pct"],
                "false_decline_pct": sc_3z["false_decline_rate_pct"],
            }
        )

    # 5-draw Monte Carlo logit score-noise stress test on intact Holdout ground truth
    rng_mc = np.random.default_rng(seed + 99)
    base_hold_savings = [r for r in hold_policies if r["policy"] == "Amount-Aware 3-Zone Triage"][0]["net_savings_usd"]
    mc_savings: list[float] = []
    base_logits = logit(np.clip(win_cal_all[holdout_mask], 1e-6, 1.0 - 1e-6))
    for _ in range(5):
        noisy_p = expit(base_logits + rng_mc.normal(0.0, 0.25, size=len(base_logits)))
        noisy_dec = assign_triage_decisions(noisy_p, amts_all[holdout_mask], econ, shadow_price=best_shadow_price)
        mc_res = evaluate_triage_decisions(noisy_dec, y_hold, amts_all[holdout_mask], econ, "Noisy")
        mc_savings.append(mc_res["net_savings_usd"])

    # TreeSHAP + Single-request latency benchmark
    shap_df, latency_stats = _compute_shap_and_latency(
        winner_code=best_code,
        winner_obj=win_entry["obj"],
        calibrator=best_cal_obj,
        X_holdout=X_hold,
        y_holdout=y_hold,
        amts_holdout=amts_all[holdout_mask],
        econ=econ,
        shadow_price=best_shadow_price,
        feature_cols=feature_cols,
        asof_cols=set(meta["asof_feature_cols"]),
        sample_size=int(cfg["modeling"]["shap_sample_size"]),
        seed=seed,
    )

    # Save compact app/data artifacts
    app_data_dir = resolve_path(cfg["paths"]["app_data_dir"])
    app_data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Exact compact Holdout table (prob_calibrated, prob_recalibrated, amt, isFraud, split_id, ProductCD, card4)
    hold_recal_col = win_cal_all[holdout_mask].copy()
    late_in_hold = split_id[holdout_mask] == 3
    hold_recal_col[late_in_hold] = recal_late_probs

    compact_hold = pd.DataFrame(
        {
            "TransactionID": df.loc[holdout_mask, "TransactionID"].to_numpy(dtype=np.int64),
            "txn_day": df.loc[holdout_mask, "txn_day"].to_numpy(dtype=np.int16),
            "split_id": df.loc[holdout_mask, "split_id"].to_numpy(dtype=np.int8),
            "isFraud": df.loc[holdout_mask, "isFraud"].to_numpy(dtype=np.int8),
            "TransactionAmt": df.loc[holdout_mask, "TransactionAmt"].to_numpy(dtype=np.float32),
            "prob_calibrated": win_cal_all[holdout_mask].astype(np.float32),
            "prob_recalibrated": hold_recal_col.astype(np.float32),
            "ProductCD": df.loc[holdout_mask, "ProductCD_raw"].astype(str),
            "card4": df.loc[holdout_mask, "card4_raw"].astype(str),
        }
    )
    compact_hold.to_parquet(app_data_dir / "holdout_eval_compact.parquet", index=False, compression="zstd")

    # Save small Val array inside bundle or parquet for exact Val shadow-price simulation
    val_compact = pd.DataFrame(
        {
            "TransactionAmt": df.loc[val_mask, "TransactionAmt"].to_numpy(dtype=np.float32),
            "prob_calibrated": win_val_oof.astype(np.float32),
        }
    )
    val_compact.to_parquet(app_data_dir / "val_eval_compact.parquet", index=False, compression="zstd")

    # 2. 12 realistic anonymized holdout profiles across risk tiers for live scorer
    hold_df_sub = df.loc[holdout_mask].copy()
    hold_df_sub["prob_cal"] = win_cal_all[holdout_mask]
    low_s = hold_df_sub[hold_df_sub["prob_cal"] < 0.03].head(4)
    mid_s = hold_df_sub[(hold_df_sub["prob_cal"] >= 0.08) & (hold_df_sub["prob_cal"] <= 0.35)].head(4)
    high_s = hold_df_sub[hold_df_sub["prob_cal"] >= 0.65].head(4)
    sample_txns = pd.concat([low_s, mid_s, high_s], axis=0).reset_index(drop=True)
    sample_txns.to_parquet(app_data_dir / "sample_transactions.parquet", index=False, compression="zstd")

    # 3. Benchmark, calibration, SHAP, weekly recalibration tables
    pd.DataFrame(benchmark_rows).to_parquet(app_data_dir / "model_benchmark.parquet", index=False)
    pd.DataFrame(cal_curve_rows).to_parquet(app_data_dir / "calibration_curves.parquet", index=False)
    shap_df.to_parquet(app_data_dir / "global_shap.parquet", index=False)
    pd.DataFrame(weekly_recal_rows).to_parquet(app_data_dir / "monthly_recal_perf.parquet", index=False)

    # 4. Lean inference bundle (<= 5 MB)
    winner_raw_model = win_entry["obj"]
    if hasattr(winner_raw_model, "booster_"):
        # Extract native LightGBM booster for minimal size and fast pred_contrib
        deploy_model = winner_raw_model.booster_
    else:
        deploy_model = winner_raw_model

    bundle = {
        "winner_code": best_code,
        "winner_name": win_entry["display_name"],
        "calibrator_name": best_cal_name,
        "model": deploy_model,
        "calibrator": best_cal_obj,
        "rolling_calibrator": latest_rolling_cal,
        "feature_cols": feature_cols,
        "train_medians": meta["train_medians"],
        "categorical_mappings": meta["categorical_mappings"],
        "categorical_freq_maps": meta["categorical_freq_maps"],
        "base_economics": econ.to_dict(),
        "base_shadow_price": round(best_shadow_price, 6),
        "f1_cutoff": round(best_f1_cut, 4),
        "topk_cutoff": round(topk_cutoff, 4),
        "latency_stats": latency_stats,
    }
    bundle_path = resolve_path(cfg["paths"]["bundle_path"])
    joblib.dump(bundle, bundle_path, compress=3)
    bundle_mb = bundle_path.stat().st_size / (1024 * 1024)
    if bundle_mb > 5.0:
        raise RuntimeError(f"Model bundle exceeded 5 MB limit: {bundle_mb:.2f} MB")

    # Save PR curve points (downsampled 100 recall points per model) for crisp plotting
    pr_rows: list[dict[str, Any]] = []
    for code, entry in models_store.items():
        p_h = entry["cal_all"][holdout_mask]
        order = np.argsort(-p_h)
        y_ord = y_hold[order]
        tp_cum = np.cumsum(y_ord)
        total_pos = max(float(np.sum(y_hold)), 1.0)
        rec = tp_cum / total_pos
        prec = tp_cum / (np.arange(len(y_ord)) + 1.0)
        idx_pts = np.unique(np.linspace(0, len(y_ord) - 1, 120, dtype=int))
        for j in idx_pts:
            pr_rows.append(
                {
                    "model_code": code,
                    "model_name": entry["display_name"],
                    "recall": round(float(rec[j]), 5),
                    "precision": round(float(prec[j]), 5),
                }
            )
    pd.DataFrame(pr_rows).to_parquet(app_data_dir / "pr_curves.parquet", index=False)

    shap_group_shares = {
        str(k): round(float(v), 2)
        for k, v in shap_df.groupby("feature_group")["share_pct"].sum().items()
    }

    # Assemble metrics_summary.json sections
    modeling_summary = {
        "winner_code": best_code,
        "winner_name": win_entry["display_name"],
        "calibrator_name": best_cal_name,
        "n_features": len(feature_cols),
        "n_asof_velocity_graph_features": len(meta["asof_feature_cols"]),
        "n_curated_v_features": len(meta["selected_v_features"]),
        "val_calibration_audit": best_cal_audit,
        "holdout_raw_ece": round(raw_ece_h, 5),
        "holdout_calibrated_ece": round(cal_ece_h, 5),
        "holdout_raw_dwce": round(raw_dwce_h, 5),
        "holdout_calibrated_dwce": round(cal_dwce_h, 5),
        "benchmark_models": benchmark_rows,
        "shap_group_shares_pct": shap_group_shares,
        "top_shap_features": shap_df.head(15).to_dict(orient="records"),
        "bundle_size_mb": round(bundle_mb, 3),
        "latency": latency_stats,
    }

    triage_summary = {
        "base_economics": econ.to_dict(),
        "val_shadow_price_usd": round(best_shadow_price, 4),
        "val_f1_cutoff": round(best_f1_cut, 4),
        "val_topk_cutoff": round(topk_cutoff, 4),
        "holdout_combined_policies": hold_policies,
        "early_holdout_policies": early_policies,
        "late_holdout_policies": late_policies,
        "sensitivity_scenarios": scenario_rows,
        "stress_test_mc": {
            "n_draws": 5,
            "logit_noise_std": 0.25,
            "base_savings_usd": base_hold_savings,
            "mean_noisy_savings_usd": round(float(np.mean(mc_savings)), 2),
            "min_noisy_savings_usd": round(float(np.min(mc_savings)), 2),
            "retention_pct": round(100.0 * float(np.mean(mc_savings)) / max(base_hold_savings, 1.0), 2),
        },
        "example_dynamic_thresholds": [
            {
                "amount_usd": amt_ex,
                "t_review": round(float(compute_dynamic_thresholds(amt_ex, econ, best_shadow_price)[0]), 4),
                "t_block": round(float(compute_dynamic_thresholds(amt_ex, econ, best_shadow_price)[1]), 4),
                "t_direct": round(float(compute_dynamic_thresholds(amt_ex, econ, best_shadow_price)[2]), 4),
            }
            for amt_ex in (25.0, 100.0, 250.0, 500.0, 1500.0)
        ],
    }

    update_metrics_summary("modeling", modeling_summary, cfg["paths"]["metrics_summary_path"])
    update_metrics_summary("optimization", triage_summary, cfg["paths"]["metrics_summary_path"])
    update_metrics_summary("recalibration", recal_summary, cfg["paths"]["metrics_summary_path"])

    # Verify total app/data footprint <= 10 MB
    total_app_mb = sum(f.stat().st_size for f in Path(app_data_dir).rglob("*") if f.is_file()) / (1024 * 1024)
    print(
        f"[train] Completed 5-model benchmark | bundle={bundle_mb:.2f} MB | app/data={total_app_mb:.2f} MB | "
        f"p95 latency={latency_stats['p95_ms']:.2f} ms"
    )
    if total_app_mb > 10.0:
        raise RuntimeError(f"app/data/ exceeded 10 MB limit: {total_app_mb:.2f} MB")

    return {
        "modeling": modeling_summary,
        "optimization": triage_summary,
        "recalibration": recal_summary,
        "decision_labels": DECISION_LABELS,
    }


def main() -> None:
    """CLI entrypoint for training, calibration, and optimization."""
    run_training_pipeline()


if __name__ == "__main__":
    main()
