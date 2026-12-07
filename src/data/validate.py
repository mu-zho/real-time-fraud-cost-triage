"""Full-population DuckDB data quality reconciliation and Pandera schema audit."""

from __future__ import annotations

from typing import Any

import duckdb
from pandera.pandas import Check, Column, DataFrameSchema

from src.utils.config import load_config, resolve_path, save_json_file, update_metrics_summary

CORE_CONTRACT_SCHEMA = DataFrameSchema(
    {
        "TransactionID": Column(int, checks=Check.gt(0), unique=True, nullable=False, coerce=True),
        "isFraud": Column(int, checks=Check.isin([0, 1]), nullable=False, coerce=True),
        "TransactionDT": Column(float, checks=Check.gt(0), nullable=False, coerce=True),
        "TransactionAmt": Column(float, checks=Check.gt(0), nullable=False, coerce=True),
        "ProductCD": Column(str, checks=Check.isin(["W", "H", "C", "S", "R"]), nullable=False),
        "has_identity": Column(int, checks=Check.isin([0, 1]), nullable=False, coerce=True),
        "txn_day": Column(int, checks=Check.ge(0), nullable=False, coerce=True),
        "split_id": Column(int, checks=Check.isin([0, 1, 2, 3]), nullable=False, coerce=True),
    },
    strict=False,
)


def run_data_quality_audit(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validate joined IEEE-CIS Parquet via Pandera and DuckDB reconciliation."""
    cfg = cfg or load_config()
    joined_path = resolve_path(cfg["data"]["joined_parquet_path"])
    if not joined_path.exists():
        raise FileNotFoundError(f"Joined Parquet not found at {joined_path}. Run src.data.ingest first.")

    sql_path = joined_path.resolve().as_posix().replace("'", "''")
    con = duckdb.connect(database=":memory:")
    try:
        con.execute(f"SET memory_limit='{cfg['data']['duckdb_memory_limit']}';")
        con.execute(f"SET threads={int(cfg['data']['duckdb_threads'])};")

        core_df = con.execute(
            f"""
            SELECT
                TransactionID, isFraud, TransactionDT, TransactionAmt,
                ProductCD, has_identity, txn_day, split_id
            FROM read_parquet('{sql_path}')
            """
        ).fetch_df()
        CORE_CONTRACT_SCHEMA.validate(core_df, lazy=True)

        summary_row = con.execute(
            f"""
            SELECT
                COUNT(*) AS total_rows,
                COUNT(DISTINCT TransactionID) AS distinct_txns,
                SUM(has_identity) AS identity_matched_rows,
                SUM(CASE WHEN TransactionAmt <= 0 OR TransactionAmt IS NULL THEN 1 ELSE 0 END) AS non_positive_amounts,
                SUM(isFraud) AS total_frauds,
                100.0 * AVG(isFraud) AS fraud_rate_pct,
                SUM(TransactionAmt) AS total_gmv_usd,
                SUM(CASE WHEN isFraud = 1 THEN TransactionAmt ELSE 0.0 END) AS total_fraud_usd,
                MEDIAN(TransactionAmt) AS median_amt_usd,
                QUANTILE_CONT(TransactionAmt, 0.95) AS p95_amt_usd,
                MIN(txn_day) AS min_day,
                MAX(txn_day) AS max_day
            FROM read_parquet('{sql_path}')
            """
        ).fetchone()

        total_rows = int(summary_row[0])
        distinct_txns = int(summary_row[1])
        id_matched = int(summary_row[2])

        split_names = {
            0: "train_m1_m3",
            1: "val_m4",
            2: "early_holdout_m5",
            3: "late_holdout_m6",
        }
        split_rows = con.execute(
            f"""
            SELECT
                split_id,
                COUNT(*) AS n_rows,
                SUM(isFraud) AS n_fraud,
                100.0 * AVG(isFraud) AS fraud_rate_pct,
                SUM(TransactionAmt) AS gmv_usd,
                SUM(CASE WHEN isFraud = 1 THEN TransactionAmt ELSE 0.0 END) AS fraud_usd,
                MIN(txn_day) AS min_day,
                MAX(txn_day) AS max_day,
                MIN(TransactionDT) AS min_dt,
                MAX(TransactionDT) AS max_dt
            FROM read_parquet('{sql_path}')
            GROUP BY split_id
            ORDER BY split_id
            """
        ).fetchall()

        splits: dict[str, dict[str, Any]] = {}
        for row in split_rows:
            name = split_names[int(row[0])]
            splits[name] = {
                "split_id": int(row[0]),
                "rows": int(row[1]),
                "frauds": int(row[2]),
                "fraud_rate_pct": round(float(row[3]), 4),
                "gmv_usd": round(float(row[4]), 2),
                "fraud_usd": round(float(row[5]), 2),
                "min_day": int(row[6]),
                "max_day": int(row[7]),
                "min_dt": float(row[8]),
                "max_dt": float(row[9]),
            }

        monthly_rows = con.execute(
            f"""
            SELECT
                LEAST(CAST(FLOOR(txn_day / 30.0) AS INTEGER) + 1, 6) AS month_idx,
                COUNT(*) AS n_rows,
                SUM(isFraud) AS n_fraud,
                100.0 * AVG(isFraud) AS fraud_rate_pct,
                AVG(TransactionAmt) AS mean_amt_usd,
                MEDIAN(TransactionAmt) AS median_amt_usd
            FROM read_parquet('{sql_path}')
            GROUP BY 1
            ORDER BY 1
            """
        ).fetchall()

        monthly_trend = [
            {
                "month": int(r[0]),
                "label": f"Month {int(r[0])}",
                "rows": int(r[1]),
                "frauds": int(r[2]),
                "fraud_rate_pct": round(float(r[3]), 4),
                "mean_amt_usd": round(float(r[4]), 2),
                "median_amt_usd": round(float(r[5]), 2),
            }
            for r in monthly_rows
        ]

        product_rows = con.execute(
            f"""
            SELECT
                ProductCD,
                COUNT(*) AS n_rows,
                SUM(isFraud) AS n_fraud,
                100.0 * AVG(isFraud) AS fraud_rate_pct,
                AVG(TransactionAmt) AS mean_amt_usd,
                SUM(CASE WHEN isFraud = 1 THEN TransactionAmt ELSE 0.0 END) AS fraud_usd
            FROM read_parquet('{sql_path}')
            GROUP BY ProductCD
            ORDER BY n_rows DESC
            """
        ).fetchall()

        product_breakdown = [
            {
                "product_cd": str(r[0]),
                "rows": int(r[1]),
                "frauds": int(r[2]),
                "fraud_rate_pct": round(float(r[3]), 4),
                "mean_amt_usd": round(float(r[4]), 2),
                "fraud_usd": round(float(r[5]), 2),
            }
            for r in product_rows
        ]
    finally:
        con.close()

    audit = {
        "dataset": "IEEE-CIS Fraud Detection (Vesta)",
        "total_rows": total_rows,
        "distinct_transaction_ids": distinct_txns,
        "duplicate_transaction_ids": total_rows - distinct_txns,
        "join_fanout_violations": total_rows - distinct_txns,
        "identity_matched_rows": id_matched,
        "identity_match_rate_pct": round(100.0 * id_matched / total_rows, 2),
        "non_positive_amounts": int(summary_row[3]),
        "total_frauds": int(summary_row[4]),
        "overall_fraud_rate_pct": round(float(summary_row[5]), 4),
        "total_gmv_usd": round(float(summary_row[6]), 2),
        "total_fraud_usd": round(float(summary_row[7]), 2),
        "median_amt_usd": round(float(summary_row[8]), 2),
        "p95_amt_usd": round(float(summary_row[9]), 2),
        "time_span_days": int(summary_row[11]) - int(summary_row[10]) + 1,
        "pandera_passed": True,
        "splits": splits,
        "monthly_trend": monthly_trend,
        "product_cd_breakdown": product_breakdown,
    }

    save_json_file(cfg["paths"]["audit_path"], audit)
    update_metrics_summary("data_quality", audit, cfg["paths"]["metrics_summary_path"])
    print(
        f"[validate] Audited {total_rows:,} txns | fraud={audit['overall_fraud_rate_pct']:.2f}% "
        f"(${audit['total_fraud_usd']:,.0f}) | identity={audit['identity_match_rate_pct']:.2f}% | Pandera OK"
    )
    return audit


def main() -> None:
    """CLI entrypoint for data validation and audit reporting."""
    run_data_quality_audit()


if __name__ == "__main__":
    main()
