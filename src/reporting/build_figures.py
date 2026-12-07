"""Generate crisp GitHub Light analytical figures (>= 220 DPI) from SSoT JSON and parquet."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from src.models.cost_triage import TriageEconomics, compute_dynamic_thresholds
from src.utils.config import load_config, load_metrics_summary, resolve_path

matplotlib.use("Agg")

C_BLUE = "#0969DA"
C_GREEN = "#1A7F37"
C_RED = "#CF222E"
C_ORANGE = "#D97706"
C_PURPLE = "#8250DF"
C_GRAY = "#6E7781"
C_TEXT = "#1F2328"
C_GRID = "#EAECEF"


def _fmt_usd(x: float, _pos: int) -> str:
    ax = abs(x)
    sign = "-" if x < 0 else ""
    if ax >= 1e6:
        return f"{sign}${ax / 1e6:.2f}M"
    if ax >= 1e3:
        return f"{sign}${ax / 1e3:.0f}k"
    return f"{sign}${ax:.0f}"


def _fmt_count(x: float, _pos: int) -> str:
    ax = abs(x)
    if ax >= 1e6:
        return f"{ax / 1e6:.1f}M"
    if ax >= 1e3:
        return f"{ax / 1e3:.0f}k"
    return f"{ax:.0f}"


def _fmt_pct(x: float, _pos: int) -> str:
    return f"{x:.1f}%"


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#D0D7DE")
    ax.spines["bottom"].set_color("#D0D7DE")
    ax.grid(True, linestyle="--", linewidth=0.6, color=C_GRID, alpha=0.9)
    ax.tick_params(colors=C_TEXT, labelsize=9.5)


def build_all_figures(cfg: dict[str, Any] | None = None) -> list[Path]:
    """Render all 6 analytical figures to reports/figures/."""
    cfg = cfg or load_config()
    metrics = load_metrics_summary(cfg["paths"]["metrics_summary_path"])
    app_dir = resolve_path(cfg["paths"]["app_data_dir"])
    fig_dir = resolve_path(cfg["paths"]["figures_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "DejaVu Sans"],
            "axes.edgecolor": "#D0D7DE",
            "figure.facecolor": "#FFFFFF",
        }
    )

    pr_df = pd.read_parquet(app_dir / "pr_curves.parquet")
    bench_df = pd.read_parquet(app_dir / "model_benchmark.parquet")
    cal_df = pd.read_parquet(app_dir / "calibration_curves.parquet")
    shap_df = pd.read_parquet(app_dir / "global_shap.parquet")
    recal_wk = pd.read_parquet(app_dir / "monthly_recal_perf.parquet")
    parity_df = pd.read_parquet(app_dir / "segment_parity.parquet")

    saved: list[Path] = []

    # 1. Wide 2-panel: PR Curves + Calibration Reliability (14.5 x 5.1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.1), dpi=240)
    _style_ax(ax1)
    _style_ax(ax2)

    palette_map = {
        "lgbm_value_weighted": (C_BLUE, 2.4, "-"),
        "lgbm_unweighted": (C_GREEN, 2.0, "-"),
        "lgbm_focal_loss": (C_ORANGE, 1.8, "--"),
        "logistic_l2": (C_PURPLE, 1.7, "-."),
        "heuristic_velocity": (C_GRAY, 1.5, ":"),
    }
    pr_lookup = dict(zip(bench_df["model_code"], bench_df["holdout_pr_auc"], strict=False))
    for code, grp in pr_df.groupby("model_code", sort=False):
        name = grp["model_name"].iloc[0]
        col, lw, ls = palette_map.get(str(code), (C_GRAY, 1.5, "-"))
        ap = pr_lookup.get(code, 0.0)
        ax1.plot(
            grp["recall"],
            grp["precision"],
            label=f"{name} (PR-AUC {ap:.3f})",
            color=col,
            linewidth=lw,
            linestyle=ls,
        )
    ax1.set_title("Out-of-Time Holdout Precision-Recall (Month 5-6)", fontsize=12.0, fontweight="bold", color=C_TEXT, pad=10)
    ax1.set_xlabel("Fraud Recall", fontsize=10.5, color=C_TEXT)
    ax1.set_ylabel("Precision", fontsize=10.5, color=C_TEXT)
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.02)
    ax1.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{100 * x:.0f}%"))
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{100 * y:.0f}%"))
    ax1.legend(loc="upper right", fontsize=8.8, frameon=True, facecolor="#FFFFFF", edgecolor="#D0D7DE")

    # Panel 2: Reliability curve (Count-weighted + Dollar-weighted)
    ax2.plot([0, 1], [0, 1], linestyle="--", color=C_GRAY, linewidth=1.2, label="Perfect Calibration (y = x)")
    ax2.plot(
        cal_df["mean_pred_prob"],
        cal_df["observed_fraud_rate"],
        marker="o",
        markersize=5,
        color=C_BLUE,
        linewidth=2.1,
        label=f"Count-Weighted (ECE {metrics['modeling']['holdout_calibrated_ece']:.4f})",
    )
    ax2.plot(
        cal_df["dollar_weighted_pred"],
        cal_df["dollar_weighted_obs"],
        marker="s",
        markersize=4.5,
        color=C_GREEN,
        linewidth=1.9,
        linestyle="-.",
        label=f"Dollar-Weighted (DWCE {metrics['modeling']['holdout_calibrated_dwce']:.4f})",
    )
    ax2.set_title("Probability & Dollar-Weighted Reliability (Holdout)", fontsize=12.0, fontweight="bold", color=C_TEXT, pad=10)
    ax2.set_xlabel("Predicted Fraud Probability", fontsize=10.5, color=C_TEXT)
    ax2.set_ylabel("Observed Fraud Rate", fontsize=10.5, color=C_TEXT)
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 1.0)
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{100 * x:.0f}%"))
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{100 * y:.0f}%"))
    ax2.legend(loc="upper left", fontsize=8.8, frameon=True, facecolor="#FFFFFF", edgecolor="#D0D7DE")

    plt.tight_layout(pad=2.0)
    p1 = fig_dir / "model_pr_and_calibration.png"
    fig.savefig(p1, dpi=240, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    saved.append(p1)

    # 2. Single-panel: 6-Policy Net Economic Savings & Cost Breakdown (8.2 x 5.2)
    pol_df = pd.DataFrame(metrics["optimization"]["holdout_combined_policies"])
    pol_df = pol_df[pol_df["policy"] != "Approve All (No Defense)"].copy()
    pol_df = pol_df.sort_values("net_savings_usd", ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=240)
    _style_ax(ax)
    colors_bar = [
        C_GREEN if "3-Zone" in p else (C_RED if s < 0 else C_BLUE if "Top-K" in p else C_GRAY)
        for p, s in zip(pol_df["policy"], pol_df["net_savings_usd"], strict=False)
    ]
    bars = ax.barh(pol_df["policy"], pol_df["net_savings_usd"], color=colors_bar, height=0.56)
    ax.axvline(0.0, color=C_TEXT, linewidth=1.0)
    x_max = float(pol_df["net_savings_usd"].max())
    x_min = min(0.0, float(pol_df["net_savings_usd"].min()))
    pad_r = max(x_max * 0.42, 165000.0)
    pad_l = abs(x_min) * 0.10 if x_min < 0 else 15000.0
    ax.set_xlim(x_min - pad_l, x_max + pad_r)
    ax.xaxis.set_major_formatter(FuncFormatter(_fmt_usd))
    ax.set_title("Holdout Net Economic Savings vs Approve-All (Month 5-6)", fontsize=12.0, fontweight="bold", color=C_TEXT, pad=10)
    ax.set_xlabel("Net Savings vs No-Defense Baseline ($)", fontsize=10.5, color=C_TEXT)
    for bar, (_, r) in zip(bars, pol_df.iterrows(), strict=False):
        val = float(r["net_savings_usd"])
        lbl = f"${val / 1e3:,.1f}k ({r['fraud_dollar_capture_pct']:.1f}% cap)"
        if val >= 0:
            ax.text(val + x_max * 0.025, bar.get_y() + bar.get_height() / 2.0, lbl, va="center", ha="left", fontsize=9.2, fontweight="bold", color=C_TEXT)
        else:
            ax.text(val * 0.50, bar.get_y() + bar.get_height() / 2.0, f"-${abs(val) / 1e3:,.1f}k ({r['false_decline_rate_pct']:.1f}% FD)", va="center", ha="center", fontsize=9.2, fontweight="bold", color="#FFFFFF")

    plt.tight_layout(pad=1.6)
    p2 = fig_dir / "triage_policy_savings.png"
    fig.savefig(p2, dpi=240, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    saved.append(p2)

    # 3. Single-panel: Dynamic 3-Zone Decision Surface (8.2 x 5.2)
    econ = TriageEconomics(**metrics["optimization"]["base_economics"])
    lam = float(metrics["optimization"]["val_shadow_price_usd"])
    amt_grid = np.geomspace(10.0, 3000.0, 260)
    t_rev, t_blk, t_dir = compute_dynamic_thresholds(amt_grid, econ, shadow_price=lam)
    # Effective review upper boundary is max(t_rev, t_blk) when review band collapses for tiny tickets
    has_rev = t_rev < t_blk
    eff_low = np.where(has_rev, t_rev, t_dir)
    eff_high = np.where(has_rev, t_blk, t_dir)

    fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=240)
    _style_ax(ax)
    ax.fill_between(amt_grid, 0.0, eff_low, color="#DDF4FF", alpha=0.7, label="Zone 1: Auto-Approve")
    ax.fill_between(amt_grid, eff_low, eff_high, color="#FFF8C5", alpha=0.85, label=f"Zone 2: Step-Up / Review (lam=${lam:.2f})")
    ax.fill_between(amt_grid, eff_high, 1.0, color="#FFEBE9", alpha=0.75, label="Zone 3: Auto-Decline")

    ax.plot(amt_grid, eff_low, color=C_BLUE, linewidth=2.2, label="t_review(Amt)")
    ax.plot(amt_grid, eff_high, color=C_RED, linewidth=2.2, label="t_block(Amt)")
    ax.axhline(0.50, color=C_GRAY, linestyle="--", linewidth=1.4, label="Static Fixed Cutoff (p = 0.50)")

    ax.set_xscale("log")
    ax.set_xlim(10.0, 3000.0)
    ax.set_ylim(0.0, 0.72)
    ax.set_xticks([10, 25, 50, 100, 250, 500, 1000, 2500])
    ax.get_xaxis().set_major_formatter(FuncFormatter(lambda v, _: f"${int(v):,}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{100 * y:.0f}%"))
    ax.set_title("Amount-Aware 3-Zone Dynamic Decision Boundaries", fontsize=12.0, fontweight="bold", color=C_TEXT, pad=10)
    ax.set_xlabel("Transaction Amount (USD, log scale)", fontsize=10.5, color=C_TEXT)
    ax.set_ylabel("Calibrated Fraud Probability", fontsize=10.5, color=C_TEXT)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="#FFFFFF", edgecolor="#D0D7DE")

    plt.tight_layout(pad=1.6)
    p3 = fig_dir / "dynamic_triage_frontier.png"
    fig.savefig(p3, dpi=240, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    saved.append(p3)

    # 4. Single-panel: Top 12 TreeSHAP Fraud Drivers (8.2 x 5.2)
    top12 = shap_df.head(12).iloc[::-1].reset_index(drop=True)
    grp_colors = {
        "As-Of Velocity & Graph": C_GREEN,
        "Payment & Identity": C_BLUE,
        "Vesta V-Feature": C_ORANGE,
    }
    grp_totals = shap_df.groupby("feature_group")["share_pct"].sum().to_dict()
    fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=240)
    _style_ax(ax)
    bar_cols = [grp_colors.get(g, C_GRAY) for g in top12["feature_group"]]
    bars = ax.barh(top12["feature"], top12["share_pct"], color=bar_cols, height=0.62)
    max_sh = float(top12["share_pct"].max())
    ax.set_xlim(0.0, max_sh * 1.25)
    ax.xaxis.set_major_formatter(FuncFormatter(_fmt_pct))
    ax.set_title("Top 12 TreeSHAP Fraud Drivers (10k Holdout Sample)", fontsize=12.0, fontweight="bold", color=C_TEXT, pad=18)
    ax.text(
        0.5,
        1.015,
        f"All 153 features: Payment & Identity {grp_totals.get('Payment & Identity', 0):.1f}%  |  "
        f"As-Of Velocity & Graph {grp_totals.get('As-Of Velocity & Graph', 0):.1f}%  |  "
        f"Curated V-Cols {grp_totals.get('Vesta V-Feature', 0):.1f}%",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=8.6,
        color="#57606A",
    )
    ax.set_xlabel("Share of Total |TreeSHAP| Attribution (%)", fontsize=10.5, color=C_TEXT)
    for bar, (_, r) in zip(bars, top12.iterrows(), strict=False):
        ax.text(
            float(r["share_pct"]) + max_sh * 0.02,
            bar.get_y() + bar.get_height() / 2.0,
            f"{r['share_pct']:.2f}%",
            va="center",
            ha="left",
            fontsize=8.8,
            color=C_TEXT,
        )

    plt.tight_layout(pad=1.6)
    p4 = fig_dir / "shap_fraud_drivers.png"
    fig.savefig(p4, dpi=240, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    saved.append(p4)

    # 4b. Single-panel: Top 10 Strictly As-Of Velocity & Graph SHAP Drivers (8.2 x 5.2)
    vel_top10 = (
        shap_df[shap_df["feature_group"] == "As-Of Velocity & Graph"]
        .head(10)
        .iloc[::-1]
        .reset_index(drop=True)
    )
    fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=240)
    _style_ax(ax)
    bars_v = ax.barh(vel_top10["feature"], vel_top10["share_pct"], color=C_GREEN, height=0.60)
    max_sv = float(vel_top10["share_pct"].max()) if not vel_top10.empty else 1.0
    ax.set_xlim(0.0, max_sv * 1.26)
    ax.xaxis.set_major_formatter(FuncFormatter(_fmt_pct))
    ax.set_title("Top 10 Strictly As-Of Velocity & Graph Drivers", fontsize=12.0, fontweight="bold", color=C_TEXT, pad=18)
    ax.text(
        0.5,
        1.015,
        f"25 strictly causal entity & 7d graph features ({grp_totals.get('As-Of Velocity & Graph', 0):.1f}% of total |TreeSHAP|)",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=8.6,
        color="#57606A",
    )
    ax.set_xlabel("Share of Total |TreeSHAP| Attribution (%)", fontsize=10.5, color=C_TEXT)
    for bar, (_, r) in zip(bars_v, vel_top10.iterrows(), strict=False):
        ax.text(
            float(r["share_pct"]) + max_sv * 0.02,
            bar.get_y() + bar.get_height() / 2.0,
            f"{r['share_pct']:.2f}%",
            va="center",
            ha="left",
            fontsize=8.8,
            color=C_TEXT,
        )

    plt.tight_layout(pad=1.6)
    p4b = fig_dir / "shap_velocity_drivers.png"
    fig.savefig(p4b, dpi=240, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    saved.append(p4b)

    # 5. Wide 2-panel: Monthly Regime Shift + Month-6 Delayed-Label Recalibration (14.5 x 5.1)
    m_df = pd.DataFrame(metrics["data_quality"]["monthly_trend"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.1), dpi=240)
    _style_ax(ax1)
    _style_ax(ax2)

    bar_c = [C_GRAY if m <= 3 else (C_ORANGE if m == 4 else C_BLUE) for m in m_df["month"]]
    ax1.bar(m_df["label"], m_df["rows"], color=bar_c, alpha=0.35, width=0.55, label="Txn Volume")
    ax1.yaxis.set_major_formatter(FuncFormatter(_fmt_count))
    ax1.set_ylabel("Monthly Transaction Volume", fontsize=10.5, color=C_TEXT)
    ax1.set_title("6-Month Temporal Split & Fraud Rate Regime Shift", fontsize=12.0, fontweight="bold", color=C_TEXT, pad=10)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(m_df["label"], m_df["fraud_rate_pct"], color=C_RED, marker="o", linewidth=2.3, label="Fraud Rate (%)")
    ax1_r.yaxis.set_major_formatter(FuncFormatter(_fmt_pct))
    ax1_r.set_ylabel("Observed Fraud Rate (%)", fontsize=10.5, color=C_RED)
    ax1_r.set_ylim(0.0, float(m_df["fraud_rate_pct"].max()) * 1.35)
    ax1_r.tick_params(colors=C_RED, labelsize=9.5)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.6, frameon=True, facecolor="#FFFFFF", edgecolor="#D0D7DE")

    # Panel 2: Weekly Month-6 ECE (Frozen vs Delayed-Label Rolling)
    x_idx = np.arange(len(recal_wk))
    w = 0.34
    ax2.bar(x_idx - w / 2, recal_wk["frozen_ece"] * 100.0, width=w, color=C_RED, alpha=0.82, label="Frozen Month-4 Calibrator")
    ax2.bar(x_idx + w / 2, recal_wk["recal_ece"] * 100.0, width=w, color=C_GREEN, alpha=0.88, label="14-Day Delayed Rolling Recalibrator")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(recal_wk["week_label"], fontsize=9.2)
    ax2.set_title("Month-6 Weekly Calibration Drift: Frozen vs 14-Day Rolling", fontsize=12.0, fontweight="bold", color=C_TEXT, pad=10)
    ax2.set_ylabel("Weekly ECE (% points, lower is better)", fontsize=10.5, color=C_TEXT)
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.2f}%"))
    ax2.legend(loc="upper right", fontsize=8.8, frameon=True, facecolor="#FFFFFF", edgecolor="#D0D7DE")

    plt.tight_layout(pad=2.0)
    p5 = fig_dir / "concept_drift_recalibration.png"
    fig.savefig(p5, dpi=240, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    saved.append(p5)

    # 6. Wide 2-panel: ProductCD False-Decline Parity & FastAPI Latency SLA (14.5 x 5.1)
    prod_df = parity_df[parity_df["dimension"] == "ProductCD"].sort_values("n_txns", ascending=False).reset_index(drop=True)
    lat = metrics["modeling"]["latency"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.1), dpi=240)
    _style_ax(ax1)
    _style_ax(ax2)

    xp = np.arange(len(prod_df))
    ax1.bar(xp - 0.18, prod_df["fraud_capture_pct"], width=0.36, color=C_BLUE, label="Fraud $ Capture (%)")
    ax1.set_xticks(xp)
    ax1.set_xticklabels([f"{r['segment']}\n({r['n_txns'] // 1000}k)" for _, r in prod_df.iterrows()], fontsize=9.3)
    ax1.set_ylabel("Fraud Dollar Capture (%)", fontsize=10.5, color=C_BLUE)
    ax1.set_ylim(0.0, 105.0)
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.0f}%"))
    ax1.set_title("Holdout Protection & False-Decline Parity by ProductCD", fontsize=12.0, fontweight="bold", color=C_TEXT, pad=10)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(xp + 0.18, prod_df["false_decline_rate_pct"], color=C_RED, marker="D", linewidth=2.1, label="False-Decline Rate (%)")
    ax1_r.set_ylabel("False-Decline Rate (%)", fontsize=10.5, color=C_RED)
    ax1_r.set_ylim(0.0, max(float(prod_df["false_decline_rate_pct"].max()) * 1.55, 2.5))
    ax1_r.yaxis.set_major_formatter(FuncFormatter(_fmt_pct))
    ax1_r.tick_params(colors=C_RED, labelsize=9.5)
    hp1, lp1 = ax1.get_legend_handles_labels()
    hp2, lp2 = ax1_r.get_legend_handles_labels()
    ax1.legend(hp1 + hp2, lp1 + lp2, loc="upper left", fontsize=8.6, frameon=True, facecolor="#FFFFFF", edgecolor="#D0D7DE")

    # Panel 2: Single-request latency percentiles vs 50 ms SLA
    lat_labels = ["Mean", "p50 (Median)", "p95 (SLA Gate)", "p99 (Tail)", "SLA Limit"]
    lat_vals = [lat["mean_ms"], lat["p50_ms"], lat["p95_ms"], lat["p99_ms"], lat["sla_target_ms"]]
    lat_cols = [C_BLUE, C_GREEN, C_GREEN if lat["p95_ms"] < 50.0 else C_RED, C_ORANGE, C_GRAY]
    bars_l = ax2.bar(lat_labels, lat_vals, color=lat_cols, width=0.52)
    ax2.axhline(50.0, color=C_RED, linestyle="--", linewidth=1.6, label="50.0 ms Real-Time SLA")
    ax2.set_ylim(0.0, max(lat_vals) * 1.18)
    ax2.set_ylabel("Latency (ms per transaction)", fontsize=10.5, color=C_TEXT)
    ax2.set_title("Single-Transaction Scoring + TreeSHAP + Triage Latency", fontsize=12.0, fontweight="bold", color=C_TEXT, pad=10)
    for b, v in zip(bars_l, lat_vals, strict=False):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 1.1, f"{v:.2f} ms", ha="center", va="bottom", fontsize=9.3, fontweight="bold", color=C_TEXT)
    ax2.legend(loc="upper left", fontsize=8.8, frameon=True, facecolor="#FFFFFF", edgecolor="#D0D7DE")

    plt.tight_layout(pad=2.0)
    p6 = fig_dir / "segment_parity_and_latency.png"
    fig.savefig(p6, dpi=240, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    saved.append(p6)

    print(f"[figures] Generated {len(saved)} figures under {fig_dir}")
    return saved


def main() -> None:
    """CLI entrypoint for building static figures."""
    build_all_figures()


if __name__ == "__main__":
    main()
