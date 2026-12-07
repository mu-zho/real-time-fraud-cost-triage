"""Interactive 4-tab Streamlit 1.68+ simulator for IEEE-CIS fraud scoring and 3-zone cost triage."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import src.models.cost_triage as _cost_triage  # noqa: E402

if not hasattr(_cost_triage, "simulate_holdout_from_compact") or not hasattr(_cost_triage, "compute_dynamic_thresholds"):
    _cost_triage = importlib.reload(_cost_triage)

DECISION_APPROVE = _cost_triage.DECISION_APPROVE
DECISION_DECLINE = _cost_triage.DECISION_DECLINE
DECISION_LABELS = _cost_triage.DECISION_LABELS
DECISION_REVIEW = _cost_triage.DECISION_REVIEW
TriageEconomics = _cost_triage.TriageEconomics
assign_triage_decisions = _cost_triage.assign_triage_decisions
compute_dynamic_thresholds = _cost_triage.compute_dynamic_thresholds
compute_expected_action_costs = _cost_triage.compute_expected_action_costs
simulate_holdout_from_compact = _cost_triage.simulate_holdout_from_compact
from src.utils.config import load_json_file  # noqa: E402

st.set_page_config(
    page_title="Real-Time Fraud Cost Triage Engine",
    page_icon=":material/security:",
    layout="wide",
)

METRICS_PATH = ROOT_DIR / "reports" / "metrics_summary.json"
AUDIT_PATH = ROOT_DIR / "reports" / "data_quality_audit.json"
APP_DATA_DIR = ROOT_DIR / "app" / "data"
BUNDLE_PATH = APP_DATA_DIR / "fraud_bundle.joblib"


@st.cache_data(show_spinner=False)
def load_dashboard_data(_mtime_ns: int) -> dict[str, Any]:
    """Load compact precomputed dashboard artifacts and JSON metrics."""
    return {
        "metrics": load_json_file(METRICS_PATH),
        "audit": load_json_file(AUDIT_PATH),
        "holdout": pd.read_parquet(APP_DATA_DIR / "holdout_eval_compact.parquet"),
        "val": pd.read_parquet(APP_DATA_DIR / "val_eval_compact.parquet"),
        "benchmark": pd.read_parquet(APP_DATA_DIR / "model_benchmark.parquet"),
        "cal_curves": pd.read_parquet(APP_DATA_DIR / "calibration_curves.parquet"),
        "shap": pd.read_parquet(APP_DATA_DIR / "global_shap.parquet"),
        "recal_wk": pd.read_parquet(APP_DATA_DIR / "monthly_recal_perf.parquet"),
        "drift": pd.read_parquet(APP_DATA_DIR / "drift_summary.parquet"),
        "parity": pd.read_parquet(APP_DATA_DIR / "segment_parity.parquet"),
        "samples": pd.read_parquet(APP_DATA_DIR / "sample_transactions.parquet"),
    }


@st.cache_resource(show_spinner=False)
def load_inference_bundle(_mtime_ns: int) -> dict[str, Any]:
    """Load serialized winning LightGBM booster, calibrators, and metadata."""
    return joblib.load(BUNDLE_PATH)


def _expit_scalar(x: float) -> float:
    if x >= 0:
        return float(1.0 / (1.0 + np.exp(-x)))
    ex = float(np.exp(x))
    return float(ex / (1.0 + ex))


def _render_header(metrics: dict[str, Any]) -> None:
    dq = metrics["data_quality"]
    mod = metrics["modeling"]
    opt = metrics["optimization"]
    econ = opt["base_economics"]
    lat = mod["latency"]
    st.title(":material/security: Real-Time Fraud Cost Triage Engine")
    st.caption(
        "Amount-aware 3-zone payment triage, strictly causal as-of entity/graph velocity, "
        "and 14-day delayed-label drift recalibration on IEEE-CIS Vesta transactions."
    )
    with st.container(horizontal=True):
        st.badge(
            f"{dq['total_rows']:,} Vesta txns ({dq['overall_fraud_rate_pct']:.2f}% fraud)",
            icon=":material/database:",
            color="blue",
        )
        st.badge(
            f"Winner: {mod['winner_name']} ({mod['calibrator_name']})",
            icon=":material/analytics:",
            color="green",
        )
        st.badge(
            f"FastAPI p95: {lat['p95_ms']:.2f} ms (< 50 ms SLA)",
            icon=":material/speed:",
            color="green",
        )
        st.badge(
            f"Base economics: CB +${econ['chargeback_fee_usd']:.0f}, FD {econ['false_decline_margin_rate'] * 100:.0f}%, Cap {econ['ops_review_cap_pct'] * 100:.1f}%",
            icon=":material/payments:",
            color="gray",
        )


def _render_executive_tab(data: dict[str, Any]) -> None:
    metrics = data["metrics"]
    opt = metrics["optimization"]
    policies = {r["policy"]: r for r in opt["holdout_combined_policies"]}
    triage = policies["Amount-Aware 3-Zone Triage"]
    fixed50 = policies["Fixed Cutoff (p >= 0.50)"]
    topk = policies["Fixed Top-K Block"]

    with st.container(horizontal=True):
        st.metric(
            "Holdout net savings (Month 5-6)",
            f"${triage['net_savings_usd']:,.0f}",
            delta=f"+${triage['net_savings_usd'] - fixed50['net_savings_usd']:,.0f} vs Fixed p >= 0.50",
            delta_color="normal",
            border=True,
            height="stretch",
        )
        st.metric(
            "Total fraud cost reduction",
            f"{triage['cost_reduction_pct']:.1f}%",
            delta=f"${triage['total_cost_usd']:,.0f} vs ${triage['approve_all_cost_usd']:,.0f} baseline",
            delta_color="normal",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Fraud dollar capture",
            f"{triage['fraud_dollar_capture_pct']:.1f}%",
            delta=f"Fixed p>=0.50: {fixed50['fraud_dollar_capture_pct']:.1f}% | Top-K: {topk['fraud_dollar_capture_pct']:.1f}%",
            delta_color="normal",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Legit approval & review queue",
            f"{triage['legit_approval_rate_pct']:.2f}%",
            delta=f"Review rate: {triage['review_rate_pct']:.2f}% (<= 2.0% cap)",
            delta_color="off",
            delta_arrow="off",
            border=True,
            height="stretch",
        )

    c_left, c_right = st.columns([1.05, 1.05], gap="medium")
    with c_left:
        with st.container(border=True, height="stretch"):
            st.subheader("Holdout net economic savings by policy")
            pol_df = pd.DataFrame(opt["holdout_combined_policies"])
            pol_plot = pol_df[pol_df["policy"] != "Approve All (No Defense)"].sort_values(
                "net_savings_usd", ascending=True
            ).reset_index(drop=True)
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
                    "grid": {"left": "4%", "right": "6%", "bottom": "10%", "top": "8%", "containLabel": True},
                    "dataset": {"source": pol_plot},
                    "xAxis": {"type": "value", "name": "Net Savings ($)"},
                    "yAxis": {"type": "category"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Net Savings ($)",
                            "encode": {"x": "net_savings_usd", "y": "policy"},
                        }
                    ],
                },
                height=340,
                width="stretch",
                alt="Horizontal bar chart comparing Holdout net savings across five fraud policies, led by Amount-Aware 3-Zone Triage.",
            )

    with c_right:
        with st.container(border=True, height="stretch"):
            st.subheader("6-policy Holdout economic scorecard")
            disp = pol_df[
                [
                    "policy",
                    "approve_rate_pct",
                    "review_rate_pct",
                    "decline_rate_pct",
                    "fraud_dollar_capture_pct",
                    "false_decline_rate_pct",
                    "net_savings_usd",
                ]
            ].copy()
            st.dataframe(
                disp,
                hide_index=True,
                width="stretch",
                column_config={
                    "policy": st.column_config.TextColumn("Policy"),
                    "approve_rate_pct": st.column_config.NumberColumn("Approve", format="%.2f%%"),
                    "review_rate_pct": st.column_config.NumberColumn("Review", format="%.2f%%"),
                    "decline_rate_pct": st.column_config.NumberColumn("Decline", format="%.2f%%"),
                    "fraud_dollar_capture_pct": st.column_config.NumberColumn("Fraud Cap", format="%.1f%%"),
                    "false_decline_rate_pct": st.column_config.NumberColumn("False Decl.", format="%.2f%%"),
                    "net_savings_usd": st.column_config.NumberColumn("Net Savings ($)", format="$%,.0f"),
                },
                alt="Economic scorecard across Approve All, Heuristic Rules, fixed cutoffs, and Amount-Aware 3-Zone Triage.",
            )
            st.caption(
                f"Shadow price lam* = ${opt['val_shadow_price_usd']:.2f} tuned strictly on Month 4 Val "
                f"enforces {triage['review_rate_pct']:.2f}% Holdout review volume under the 2.0% ops cap."
            )

    with st.container(border=True):
        st.subheader("Unit economics sensitivity & Monte Carlo noise resilience")
        sens_df = pd.DataFrame(opt["sensitivity_scenarios"])
        st.dataframe(
            sens_df,
            hide_index=True,
            width="stretch",
            column_config={
                "scenario": st.column_config.TextColumn("Scenario"),
                "cb_fee_usd": st.column_config.NumberColumn("CB Fee", format="$%.0f"),
                "fd_margin_pct": st.column_config.NumberColumn("FD Margin", format="%.1f%%"),
                "review_ops_usd": st.column_config.NumberColumn("Review Cost", format="$%.2f"),
                "ops_cap_pct": st.column_config.NumberColumn("Ops Cap", format="%.1f%%"),
                "shadow_price_usd": st.column_config.NumberColumn("Shadow lam*", format="$%.2f"),
                "triage_savings_usd": st.column_config.NumberColumn("3-Zone Savings", format="$%,.0f"),
                "fixed50_savings_usd": st.column_config.NumberColumn("Fixed p>=0.50", format="$%,.0f"),
                "lift_vs_fixed50_usd": st.column_config.NumberColumn("Lift vs Fixed", format="$%,.0f"),
                "cost_reduction_pct": st.column_config.NumberColumn("Cost Cut", format="%.2f%%"),
                "fraud_capture_pct": st.column_config.NumberColumn("Fraud Cap", format="%.1f%%"),
                "false_decline_pct": st.column_config.NumberColumn("False Decl.", format="%.2f%%"),
            },
            alt="Sensitivity comparison across Conservative, Base Case, and High-Attack fraud regimes.",
        )
        stress = opt["stress_test_mc"]
        st.caption(
            f"5-draw Monte Carlo logit score-noise stress test (std = {stress['logit_noise_std']:.2f}) retains "
            f"{stress['retention_pct']:.2f}% of Base Case savings (${stress['mean_noisy_savings_usd']:,.0f} mean)."
        )


def _render_calibration_shap_tab(data: dict[str, Any]) -> None:
    metrics = data["metrics"]
    mod = metrics["modeling"]
    bench_df = data["benchmark"]
    cal_df = data["cal_curves"].copy()
    shap_df = data["shap"]
    parity_df = data["parity"]

    with st.container(border=True):
        st.subheader("5-model out-of-time benchmark (Month 5-6 Holdout)")
        st.dataframe(
            bench_df[
                [
                    "model_name",
                    "calibrator",
                    "val_net_savings_usd",
                    "holdout_roc_auc",
                    "holdout_pr_auc",
                    "holdout_ece",
                    "holdout_dwce",
                    "holdout_net_savings_usd",
                    "holdout_fraud_capture_pct",
                    "holdout_false_decline_pct",
                ]
            ],
            hide_index=True,
            width="stretch",
            column_config={
                "model_name": st.column_config.TextColumn("Model"),
                "calibrator": st.column_config.TextColumn("Calibrator"),
                "val_net_savings_usd": st.column_config.NumberColumn("Val Savings", format="$%,.0f"),
                "holdout_roc_auc": st.column_config.NumberColumn("ROC-AUC", format="%.4f"),
                "holdout_pr_auc": st.column_config.NumberColumn("PR-AUC", format="%.4f"),
                "holdout_ece": st.column_config.NumberColumn("ECE", format="%.5f"),
                "holdout_dwce": st.column_config.NumberColumn("DWCE", format="%.5f"),
                "holdout_net_savings_usd": st.column_config.NumberColumn("Holdout Savings", format="$%,.0f"),
                "holdout_fraud_capture_pct": st.column_config.NumberColumn("Fraud Cap", format="%.2f%%"),
                "holdout_false_decline_pct": st.column_config.NumberColumn("False Decl.", format="%.3f%%"),
            },
            alt="Out-of-time performance comparison across Heuristic Rules, L2 Logistic Regression, Unweighted LightGBM, Value-Weighted LightGBM, and Focal-Loss LightGBM.",
        )

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True, height="stretch"):
            st.subheader("Count vs dollar-weighted calibration")
            cal_plot = pd.DataFrame(
                {
                    "pred_pct": (cal_df["mean_pred_prob"] * 100.0).round(2).astype(str) + "%",
                    "Count Observed (%)": (cal_df["observed_fraud_rate"] * 100.0).round(2),
                    "Dollar Observed (%)": (cal_df["dollar_weighted_obs"] * 100.0).round(2),
                    "Predicted (%)": (cal_df["mean_pred_prob"] * 100.0).round(2),
                }
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "valueFormatter": "%.2f"},
                    "legend": {"top": 0},
                    "grid": {"left": "7%", "right": "4%", "bottom": "12%", "top": "16%", "containLabel": True},
                    "dataset": {"source": cal_plot},
                    "xAxis": {"type": "category", "name": "Predicted Risk Bin"},
                    "yAxis": {"type": "value", "name": "Fraud Rate (%)"},
                    "series": [
                        {"type": "line", "name": "Ideal (y=x)", "lineStyle": {"type": "dashed"}, "showSymbol": False, "encode": {"x": "pred_pct", "y": "Predicted (%)"}},
                        {"type": "line", "name": "Count Observed (%)", "symbolSize": 6, "encode": {"x": "pred_pct", "y": "Count Observed (%)"}},
                        {"type": "line", "name": "Dollar Observed (%)", "symbolSize": 6, "encode": {"x": "pred_pct", "y": "Dollar Observed (%)"}},
                    ],
                },
                height=340,
                width="stretch",
                alt="Reliability curves comparing predicted probability against observed count-weighted and dollar-weighted fraud rates.",
            )
            st.caption(
                f"Holdout ECE: {mod['holdout_raw_ece']:.5f} (raw) -> {mod['holdout_calibrated_ece']:.5f} (Isotonic) | "
                f"DWCE: {mod['holdout_raw_dwce']:.5f} -> {mod['holdout_calibrated_dwce']:.5f}"
            )

    with c2:
        with st.container(border=True, height="stretch"):
            st.subheader("Top 12 TreeSHAP fraud drivers")
            top12 = shap_df.head(12).iloc[::-1].copy()
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "valueFormatter": "%.2f"},
                    "grid": {"left": "6%", "right": "6%", "bottom": "10%", "top": "6%", "containLabel": True},
                    "dataset": {"source": top12[["feature", "share_pct"]]},
                    "xAxis": {"type": "value", "name": "Attribution Share (%)"},
                    "yAxis": {"type": "category"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "SHAP Share (%)",
                            "encode": {"x": "share_pct", "y": "feature"},
                        }
                    ],
                },
                height=340,
                width="stretch",
                alt="Horizontal bar chart ranking the top 12 TreeSHAP features driving fraud risk predictions on Holdout.",
            )
            grp = mod.get("shap_group_shares_pct", {})
            st.caption(
                f"153-feature attribution split: Payment & Identity {grp.get('Payment & Identity', 0):.1f}% | "
                f"As-Of Velocity & Graph {grp.get('As-Of Velocity & Graph', 0):.1f}% | "
                f"Curated V-Cols {grp.get('Vesta V-Feature', 0):.1f}%"
            )

    with st.container(border=True):
        st.subheader("Payment rail & card network parity audit (Holdout)")
        st.dataframe(
            parity_df,
            hide_index=True,
            width="stretch",
            column_config={
                "dimension": st.column_config.TextColumn("Dimension"),
                "segment": st.column_config.TextColumn("Segment"),
                "n_txns": st.column_config.NumberColumn("Txns", format="%,d"),
                "fraud_rate_pct": st.column_config.NumberColumn("Fraud Rate", format="%.3f%%"),
                "fraud_capture_pct": st.column_config.NumberColumn("Fraud $ Cap", format="%.1f%%"),
                "false_decline_rate_pct": st.column_config.NumberColumn("False Decl.", format="%.3f%%"),
                "legit_approval_rate_pct": st.column_config.NumberColumn("Legit Appr.", format="%.3f%%"),
                "review_rate_pct": st.column_config.NumberColumn("Review %", format="%.2f%%"),
                "decline_rate_pct": st.column_config.NumberColumn("Decline %", format="%.2f%%"),
                "net_savings_usd": st.column_config.NumberColumn("Net Savings", format="$%,.0f"),
            },
            alt="Audit of fraud capture, false-decline rates, approval rates, and net savings segmented by ProductCD and card4 network.",
        )


def _apply_preset(name: str, cfg_scenarios: dict[str, Any]) -> None:
    sc = cfg_scenarios[name]
    st.session_state["sim_cb_fee"] = float(sc["chargeback_fee_usd"])
    st.session_state["sim_fd_margin"] = float(sc["false_decline_margin_rate"] * 100.0)
    st.session_state["sim_rev_ops"] = float(sc["review_ops_cost_usd"])
    st.session_state["sim_ops_cap"] = float(sc["ops_review_cap_pct"] * 100.0)


@st.fragment
def _render_simulator_tab(data: dict[str, Any], bundle: dict[str, Any]) -> None:
    metrics = data["metrics"]
    opt = metrics["optimization"]
    hold_df = data["holdout"]
    val_df = data["val"]
    samples_df = data["samples"]

    base_econ = opt["base_economics"]
    if "sim_cb_fee" not in st.session_state:
        st.session_state["sim_cb_fee"] = float(base_econ["chargeback_fee_usd"])
        st.session_state["sim_fd_margin"] = float(base_econ["false_decline_margin_rate"] * 100.0)
        st.session_state["sim_rev_ops"] = float(base_econ["review_ops_cost_usd"])
        st.session_state["sim_ops_cap"] = float(base_econ["ops_review_cap_pct"] * 100.0)

    # Build preset mapping aligned with configs/config.yaml
    preset_map = {
        "Conservative": {
            "chargeback_fee_usd": 15.0,
            "false_decline_margin_rate": 0.30,
            "review_ops_cost_usd": 5.00,
            "ops_review_cap_pct": 0.015,
            "chargeback_principal_mult": 1.0,
            "false_decline_insult_usd": 10.0,
            "review_dropoff_rate": 0.20,
            "review_fraud_catch_rate": 0.80,
        },
        "Base Case": base_econ,
        "High-Attack": {
            "chargeback_fee_usd": 35.0,
            "false_decline_margin_rate": 0.15,
            "review_ops_cost_usd": 3.00,
            "ops_review_cap_pct": 0.03,
            "chargeback_principal_mult": 1.15,
            "false_decline_insult_usd": 3.0,
            "review_dropoff_rate": 0.12,
            "review_fraud_catch_rate": 0.88,
        },
    }

    with st.container(border=True):
        st.subheader("Interactive Holdout cost triage simulator")
        p_cols = st.columns([1.0, 1.0, 1.0, 1.6], vertical_alignment="bottom")
        if p_cols[0].button("Conservative preset", width="stretch", key="btn_preset_cons"):
            _apply_preset("Conservative", preset_map)
        if p_cols[1].button("Base Case preset", width="stretch", type="primary", key="btn_preset_base"):
            _apply_preset("Base Case", preset_map)
        if p_cols[2].button("High-Attack preset", width="stretch", key="btn_preset_high"):
            _apply_preset("High-Attack", preset_map)
        period_choice = p_cols[3].segmented_control(
            "Holdout period",
            ["All Holdout (Month 5-6)", "Early Holdout (Month 5)", "Late Holdout (Month 6)"],
            default="All Holdout (Month 5-6)",
            required=True,
            key="sim_period_choice",
        )

        s_cols = st.columns(4)
        cb_fee = s_cols[0].slider("Chargeback fee ($)", 0.0, 60.0, step=1.0, key="sim_cb_fee")
        fd_margin_pct = s_cols[1].slider("False-decline margin (%)", 5.0, 45.0, step=1.0, key="sim_fd_margin")
        rev_ops = s_cols[2].slider("Analyst review cost ($)", 1.0, 15.0, step=0.5, key="sim_rev_ops")
        ops_cap_pct = s_cols[3].slider("Ops review cap (%)", 0.5, 5.0, step=0.25, key="sim_ops_cap")

        cal_mode = st.toggle(
            "Use 14-day delayed-label rolling recalibration in Month 6",
            value=False,
            key="sim_use_recal",
        )

    econ = TriageEconomics(
        chargeback_principal_mult=float(base_econ["chargeback_principal_mult"]),
        chargeback_fee_usd=float(cb_fee),
        false_decline_margin_rate=float(fd_margin_pct / 100.0),
        false_decline_insult_usd=float(base_econ["false_decline_insult_usd"]),
        review_ops_cost_usd=float(rev_ops),
        review_dropoff_rate=float(base_econ["review_dropoff_rate"]),
        review_fraud_catch_rate=float(base_econ["review_fraud_catch_rate"]),
        ops_review_cap_pct=float(ops_cap_pct / 100.0),
    )

    period_key = (
        "early_holdout"
        if "Early" in period_choice
        else ("late_holdout" if "Late" in period_choice else "all_holdout")
    )
    sim_res = simulate_holdout_from_compact(
        compact_df=hold_df,
        econ=econ,
        prob_col="prob_recalibrated" if cal_mode else "prob_calibrated",
        period_filter=period_key,
        val_probs=val_df["prob_calibrated"].to_numpy(dtype=np.float64),
        val_amts=val_df["TransactionAmt"].to_numpy(dtype=np.float64),
    )
    t3 = sim_res["triage_3zone"]
    f50 = sim_res["fixed_cutoff_50"]

    with st.container(horizontal=True):
        st.metric(
            "Simulated 3-zone net savings",
            f"${t3['net_savings_usd']:,.0f}",
            delta=f"+${t3['lift_vs_fixed50_usd']:,.0f} vs Fixed p >= 0.50",
            border=True,
            height="stretch",
        )
        st.metric(
            "Lagrangian shadow price (lam*)",
            f"${sim_res['shadow_price_usd']:.2f}",
            delta=f"Review rate: {t3['review_rate_pct']:.2f}% (cap {ops_cap_pct:.1f}%)",
            delta_color="off",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Fraud dollar capture",
            f"{t3['fraud_dollar_capture_pct']:.1f}%",
            delta=f"Fixed p>=0.50: {f50['fraud_dollar_capture_pct']:.1f}%",
            delta_color="normal",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "False-decline rate",
            f"{t3['false_decline_rate_pct']:.3f}%",
            delta=f"Approve: {t3['approve_rate_pct']:.2f}% | Decline: {t3['decline_rate_pct']:.2f}%",
            delta_color="off",
            delta_arrow="off",
            border=True,
            height="stretch",
        )

    # Cost breakdown comparison chart
    cost_comp = pd.DataFrame(
        [
            {
                "Policy": "Approve All",
                "Chargeback Loss ($)": sim_res["approve_all"]["chargeback_loss_usd"],
                "False Decline ($)": 0.0,
                "Review Ops ($)": 0.0,
            },
            {
                "Policy": "Fixed p >= 0.50",
                "Chargeback Loss ($)": f50["chargeback_loss_usd"],
                "False Decline ($)": f50["false_decline_loss_usd"],
                "Review Ops ($)": f50["review_ops_cost_usd"],
            },
            {
                "Policy": "3-Zone Triage",
                "Chargeback Loss ($)": t3["chargeback_loss_usd"],
                "False Decline ($)": t3["false_decline_loss_usd"],
                "Review Ops ($)": t3["review_ops_cost_usd"],
            },
        ]
    )
    with st.container(border=True):
        st.subheader("Simulated Holdout cost components ($)")
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
                "legend": {"top": 0},
                "grid": {"left": "6%", "right": "4%", "bottom": "10%", "top": "16%", "containLabel": True},
                "dataset": {"source": cost_comp},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "name": "Cost ($)"},
                "series": [
                    {"type": "bar", "stack": "cost", "name": "Chargeback Loss ($)", "encode": {"x": "Policy", "y": "Chargeback Loss ($)"}},
                    {"type": "bar", "stack": "cost", "name": "False Decline ($)", "encode": {"x": "Policy", "y": "False Decline ($)"}},
                    {"type": "bar", "stack": "cost", "name": "Review Ops ($)", "encode": {"x": "Policy", "y": "Review Ops ($)"}},
                ],
            },
            height=290,
            width="stretch",
            alt="Stacked bar chart breaking down chargeback loss, false-decline friction, and review operations cost across policies.",
        )

    # Live Single-Transaction Scorer & TreeSHAP Inspector
    with st.container(border=True):
        st.subheader("Live transaction triage & local TreeSHAP scorer")
        feature_cols: list[str] = bundle["feature_cols"]
        sample_labels = [
            f"Txn #{int(r['TransactionID'])} | {r['ProductCD_raw']} | ${r['TransactionAmt']:,.2f} | p={r['prob_cal']:.3f} | Actual={'FRAUD' if r['isFraud'] == 1 else 'LEGIT'}"
            for _, r in samples_df.iterrows()
        ]
        left_s, right_s = st.columns([1.0, 1.35], gap="medium")
        with left_s:
            picked_idx = st.selectbox(
                "Select anonymized Holdout transaction",
                options=list(range(len(samples_df))),
                format_func=lambda idx: sample_labels[idx],
                key="live_txn_idx",
            )
            row_t = samples_df.iloc[int(picked_idx)]
            amt_in = st.number_input(
                "Transaction amount ($)",
                min_value=1.0,
                max_value=50000.0,
                value=float(row_t["TransactionAmt"]),
                step=10.0,
                key=f"txn_amt_{int(row_t['TransactionID'])}",
            )
            cnt_1h_in = st.number_input(
                "Card txns in past 1h (strictly as-of)",
                min_value=0.0,
                max_value=100.0,
                value=float(row_t["card_txn_cnt_1h"]),
                step=1.0,
                key=f"txn_c1h_{int(row_t['TransactionID'])}",
            )
            ratio_in = st.number_input(
                "Amount vs card historical mean ratio",
                min_value=0.05,
                max_value=50.0,
                value=float(max(0.05, row_t["card_amt_ratio"])),
                step=0.25,
                key=f"txn_rat_{int(row_t['TransactionID'])}",
            )
            dev_cards_in = st.number_input(
                "Distinct cards on device (7d)",
                min_value=0.0,
                max_value=30.0,
                value=float(row_t["device_distinct_cards_7d"]),
                step=1.0,
                key=f"txn_dev_{int(row_t['TransactionID'])}",
            )

        x_vec = np.array([[float(row_t[c]) for c in feature_cols]], dtype=np.float32)
        if "TransactionAmt" in feature_cols:
            x_vec[0, feature_cols.index("TransactionAmt")] = np.float32(amt_in)
        if "log1p_amt" in feature_cols:
            x_vec[0, feature_cols.index("log1p_amt")] = np.float32(np.log1p(amt_in))
        if "card_txn_cnt_1h" in feature_cols:
            x_vec[0, feature_cols.index("card_txn_cnt_1h")] = np.float32(cnt_1h_in)
        if "card_amt_ratio" in feature_cols:
            x_vec[0, feature_cols.index("card_amt_ratio")] = np.float32(ratio_in)
        if "device_distinct_cards_7d" in feature_cols:
            x_vec[0, feature_cols.index("device_distinct_cards_7d")] = np.float32(dev_cards_in)

        contrib = bundle["model"].predict(x_vec, pred_contrib=True)[0]
        raw_p = _expit_scalar(float(np.sum(contrib)))
        cal_obj = bundle["rolling_calibrator"] if cal_mode else bundle["calibrator"]
        cal_p = float(cal_obj.predict(np.array([raw_p]))[0])

        lam_live = float(sim_res["shadow_price_usd"])
        dec_id = int(assign_triage_decisions(np.array([cal_p]), np.array([amt_in]), econ, shadow_price=lam_live)[0])
        t_rev, t_blk, t_dir = compute_dynamic_thresholds(amt_in, econ, shadow_price=lam_live)
        e_app, e_rev, e_dec = compute_expected_action_costs(cal_p, amt_in, econ, shadow_price=lam_live)

        shap_vals = contrib[:-1]
        top_i = np.argsort(-np.abs(shap_vals))[:6]
        local_shap_df = pd.DataFrame(
            [
                {
                    "Feature": feature_cols[int(i)],
                    "Input Value": round(float(x_vec[0, int(i)]), 3),
                    "SHAP (log-odds)": round(float(shap_vals[int(i)]), 4),
                }
                for i in top_i
            ]
        )

        with right_s:
            with st.container(horizontal=True):
                st.metric("3-Zone decision", DECISION_LABELS[dec_id], delta=f"Ticket ${amt_in:,.2f}", delta_color="off", delta_arrow="off", border=True)
                st.metric("Calibrated fraud prob", f"{cal_p * 100:.2f}%", delta=f"Raw: {raw_p * 100:.2f}%", delta_color="off", delta_arrow="off", border=True)
                st.metric(
                    "Dynamic thresholds",
                    f"{float(t_rev) * 100:.1f}% / {float(t_blk) * 100:.1f}%",
                    delta=f"Direct cutoff: {float(t_dir) * 100:.1f}%",
                    delta_color="off",
                    delta_arrow="off",
                    border=True,
                )
            st.caption(
                f"Expected cost ($): Approve=${float(e_app):.2f} | Step-Up Review=${float(e_rev):.2f} | Decline=${float(e_dec):.2f}"
            )
            st.dataframe(
                local_shap_df,
                hide_index=True,
                width="stretch",
                alt="Top six local TreeSHAP feature contributions for the selected transaction.",
            )


def _render_drift_sla_tab(data: dict[str, Any]) -> None:
    metrics = data["metrics"]
    dq = metrics["data_quality"]
    rec = metrics["recalibration"]
    gov = metrics["governance"]
    lat = metrics["modeling"]["latency"]

    m_df = pd.DataFrame(dq["monthly_trend"])
    recal_wk = data["recal_wk"].copy()
    drift_df = data["drift"].copy()

    with st.container(horizontal=True):
        st.metric(
            "Month-6 ECE reduction",
            f"-{rec['ece_reduction_pct']:.1f}%",
            delta=f"{rec['frozen']['ece']:.5f} -> {rec['rolling_recalibrated']['ece']:.5f}",
            delta_color="normal",
            border=True,
            height="stretch",
        )
        st.metric(
            "Month-6 false-decline cut",
            f"{rec['rolling_recalibrated']['false_decline_rate_pct']:.3f}%",
            delta=f"Frozen: {rec['frozen']['false_decline_rate_pct']:.3f}% (-$12.0k friction)",
            delta_color="normal",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Evidently drifted features",
            f"{gov['evidently_train_vs_late_m6']['drifted_columns_count']}/{gov['evidently_train_vs_late_m6']['monitored_columns']}",
            delta=f"Early M5: {gov['evidently_train_vs_early_m5']['drifted_columns_count']}/14 | 40k strata",
            delta_color="off",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "FastAPI scoring p95 latency",
            f"{lat['p95_ms']:.2f} ms",
            delta=f"p50={lat['p50_ms']:.2f} ms, p99={lat['p99_ms']:.2f} ms (< 50 ms SLA)",
            delta_color="normal",
            delta_arrow="off",
            border=True,
            height="stretch",
        )

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True, height="stretch"):
            st.subheader("6-month fraud rate regime trajectory")
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "valueFormatter": "%.2f"},
                    "legend": {"top": 0},
                    "grid": {"left": "7%", "right": "7%", "bottom": "12%", "top": "16%", "containLabel": True},
                    "dataset": {"source": m_df[["label", "rows", "fraud_rate_pct"]]},
                    "xAxis": {"type": "category"},
                    "yAxis": [
                        {"type": "value", "name": "Volume"},
                        {"type": "value", "name": "Fraud Rate (%)"},
                    ],
                    "series": [
                        {"type": "bar", "name": "Txns", "yAxisIndex": 0, "encode": {"x": "label", "y": "rows"}},
                        {"type": "line", "name": "Fraud Rate (%)", "yAxisIndex": 1, "symbolSize": 7, "encode": {"x": "label", "y": "fraud_rate_pct"}},
                    ],
                },
                height=320,
                width="stretch",
                alt="Combo bar and line chart showing monthly IEEE-CIS transaction volume and fraud rate shifting from 2.53% in Month 1 to 4.04% in Month 3 and 3.48% in Month 6.",
            )

    with c2:
        with st.container(border=True, height="stretch"):
            st.subheader("Month-6 weekly ECE: Frozen vs 14-day rolling")
            wk_plot = pd.DataFrame(
                {
                    "week_label": recal_wk["week_label"],
                    "Frozen ECE (%)": (recal_wk["frozen_ece"] * 100.0).round(3),
                    "Rolling ECE (%)": (recal_wk["recal_ece"] * 100.0).round(3),
                }
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "valueFormatter": "%.3f"},
                    "legend": {"top": 0},
                    "grid": {"left": "7%", "right": "4%", "bottom": "12%", "top": "16%", "containLabel": True},
                    "dataset": {"source": wk_plot},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "name": "ECE (% pts)"},
                    "series": [
                        {"type": "bar", "name": "Frozen Month-4", "encode": {"x": "week_label", "y": "Frozen ECE (%)"}},
                        {"type": "bar", "name": "14d Delayed Rolling", "encode": {"x": "week_label", "y": "Rolling ECE (%)"}},
                    ],
                },
                height=320,
                width="stretch",
                alt="Grouped bar chart comparing weekly Month-6 calibration error between the Frozen Month-4 calibrator and 14-day delayed-label rolling recalibration.",
            )

    with st.container(border=True):
        st.subheader("Evidently feature drift audit (Train vs Early M5 & Late M6)")
        st.dataframe(
            drift_df,
            hide_index=True,
            width="stretch",
            column_config={
                "feature": st.column_config.TextColumn("Feature"),
                "method": st.column_config.TextColumn("Evidently Test"),
                "train_mean": st.column_config.NumberColumn("Train Mean", format="%.4f"),
                "early_m5_mean": st.column_config.NumberColumn("M5 Mean", format="%.4f"),
                "late_m6_mean": st.column_config.NumberColumn("M6 Mean", format="%.4f"),
                "early_m5_stat": st.column_config.NumberColumn("M5 Stat", format="%.4f"),
                "late_m6_stat": st.column_config.NumberColumn("M6 Stat", format="%.4f"),
                "early_drifted": st.column_config.CheckboxColumn("M5 Drift"),
                "late_drifted": st.column_config.CheckboxColumn("M6 Drift"),
            },
            alt="Table of Evidently drift statistics across the top 14 SHAP-ranked features comparing Train against Month 5 and Month 6.",
        )


def main() -> None:
    """Render the 4-tab Streamlit simulator."""
    data = load_dashboard_data(METRICS_PATH.stat().st_mtime_ns)
    bundle = load_inference_bundle(BUNDLE_PATH.stat().st_mtime_ns)
    _render_header(data["metrics"])

    t_exec, t_diag, t_sim, t_drift = st.tabs(
        [
            ":material/analytics: Executive summary",
            ":material/query_stats: Calibration & SHAP",
            ":material/tune: Triage simulator & live scorer",
            ":material/monitoring: Drift & SLA audit",
        ],
        on_change="rerun",
    )
    with t_exec:
        _render_executive_tab(data)
    with t_diag:
        _render_calibration_shap_tab(data)
    with t_sim:
        _render_simulator_tab(data, bundle)
    with t_drift:
        _render_drift_sla_tab(data)


if __name__ == "__main__":
    main()
