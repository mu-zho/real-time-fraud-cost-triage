"""Out-of-core download and DuckDB Parquet join for IEEE-CIS Fraud Detection."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import duckdb
import httpx

from src.utils.config import load_config, resolve_path


def _download_stream(url: str, target_path: Path, min_bytes: int) -> Path:
    """Stream-download a remote file atomically with minimum byte verification."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.exists() and target_path.stat().st_size >= min_bytes:
        size_mb = target_path.stat().st_size / 1e6
        print(f"[ingest] Reusing existing file: {target_path} ({size_mb:.2f} MB)")
        return target_path

    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    print(f"[ingest] Downloading {target_path.name} from {url} ...")
    try:
        with httpx.stream("GET", url, follow_redirects=True, timeout=600.0) as resp:
            resp.raise_for_status()
            downloaded = 0
            next_log = 100_000_000
            with tmp_path.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    fh.write(chunk)
                    downloaded += len(chunk)
                    if downloaded >= next_log:
                        print(f"[ingest]   {target_path.name}: {downloaded / 1e6:.1f} MB ...")
                        next_log += 100_000_000
        if downloaded < min_bytes:
            raise RuntimeError(
                f"Downloaded {target_path.name} unexpectedly small: {downloaded} bytes (< {min_bytes})"
            )
        os.replace(tmp_path, target_path)
        print(f"[ingest] Saved {target_path} ({downloaded / 1e6:.2f} MB)")
        return target_path
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _fallback_kaggle_download(raw_dir: Path) -> None:
    """Attempt Kaggle CLI download if Hugging Face mirror is unavailable."""
    kaggle_exe = shutil.which("kaggle")
    cmd = [kaggle_exe] if kaggle_exe else [sys.executable, "-m", "kaggle.cli"]
    cmd.extend(["competitions", "download", "-c", "ieee-fraud-detection", "-p", str(raw_dir)])
    subprocess.run(cmd, check=True)
    for zpath in raw_dir.glob("*.zip"):
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(raw_dir)


def download_ieee_cis(cfg: dict[str, Any] | None = None, force: bool = False) -> tuple[Path, Path]:
    """Download full train_transaction.csv and train_identity.csv if absent or forced."""
    cfg = cfg or load_config()
    data_cfg = cfg["data"]
    txn_path = resolve_path(data_cfg["raw_transaction_path"])
    id_path = resolve_path(data_cfg["raw_identity_path"])

    if force:
        for p in (txn_path, id_path):
            if p.exists():
                p.unlink()

    try:
        _download_stream(data_cfg["transaction_url"], txn_path, min_bytes=600_000_000)
        _download_stream(data_cfg["identity_url"], id_path, min_bytes=20_000_000)
    except Exception as hf_exc:
        print(f"[ingest] Primary mirror failed ({hf_exc}); trying Kaggle CLI fallback ...")
        _fallback_kaggle_download(txn_path.parent)

    if not txn_path.exists() or not id_path.exists():
        raise FileNotFoundError(
            "IEEE-CIS files missing. Provide train_transaction.csv & train_identity.csv under data/raw/."
        )
    return txn_path, id_path


def build_joined_parquet(cfg: dict[str, Any] | None = None, force: bool = False) -> Path:
    """Left-join train_transaction and train_identity in DuckDB with chronological split_id."""
    cfg = cfg or load_config()
    data_cfg = cfg["data"]
    out_path = resolve_path(data_cfg["joined_parquet_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not force and out_path.exists() and out_path.stat().st_size > 40_000_000:
        print(f"[ingest] Reusing joined Parquet: {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
        return out_path

    txn_path, id_path = download_ieee_cis(cfg=cfg, force=False)
    mem_limit = data_cfg["duckdb_memory_limit"]
    threads = int(data_cfg["duckdb_threads"])
    train_max_day = int(data_cfg["train_max_day"])
    val_max_day = int(data_cfg["val_max_day"])
    early_max_day = int(data_cfg["early_holdout_max_day"])

    txn_sql = txn_path.resolve().as_posix().replace("'", "''")
    id_sql = id_path.resolve().as_posix().replace("'", "''")
    out_sql = out_path.resolve().as_posix().replace("'", "''")

    con = duckdb.connect(database=":memory:")
    try:
        con.execute(f"SET memory_limit='{mem_limit}';")
        con.execute(f"SET threads={threads};")
        con.execute("SET preserve_insertion_order=false;")

        txn_counts = con.execute(
            f"SELECT COUNT(*), COUNT(DISTINCT TransactionID) FROM read_csv_auto('{txn_sql}', sample_size=50000);"
        ).fetchone()
        id_counts = con.execute(
            f"SELECT COUNT(*), COUNT(DISTINCT TransactionID) FROM read_csv_auto('{id_sql}', sample_size=50000);"
        ).fetchone()
        if txn_counts[0] != txn_counts[1]:
            raise ValueError(f"Duplicate TransactionID in train_transaction: {txn_counts}")
        if id_counts[0] != id_counts[1]:
            raise ValueError(f"Duplicate TransactionID in train_identity: {id_counts}")

        query = f"""
        COPY (
            WITH txn AS (
                SELECT * FROM read_csv_auto('{txn_sql}', sample_size=100000, ignore_errors=false)
            ),
            ident AS (
                SELECT * FROM read_csv_auto('{id_sql}', sample_size=100000, ignore_errors=false)
            ),
            bounds AS (
                SELECT MIN(TransactionDT) AS min_dt FROM txn
            )
            SELECT
                t.*,
                i.* EXCLUDE (TransactionID),
                CASE WHEN i.TransactionID IS NOT NULL THEN CAST(1 AS TINYINT) ELSE CAST(0 AS TINYINT) END AS has_identity,
                CAST(FLOOR((t.TransactionDT - b.min_dt) / 86400.0) AS INTEGER) AS txn_day,
                CASE
                    WHEN CAST(FLOOR((t.TransactionDT - b.min_dt) / 86400.0) AS INTEGER) <= {train_max_day} THEN CAST(0 AS TINYINT)
                    WHEN CAST(FLOOR((t.TransactionDT - b.min_dt) / 86400.0) AS INTEGER) <= {val_max_day} THEN CAST(1 AS TINYINT)
                    WHEN CAST(FLOOR((t.TransactionDT - b.min_dt) / 86400.0) AS INTEGER) <= {early_max_day} THEN CAST(2 AS TINYINT)
                    ELSE CAST(3 AS TINYINT)
                END AS split_id
            FROM txn AS t
            CROSS JOIN bounds AS b
            LEFT JOIN ident AS i
                ON t.TransactionID = i.TransactionID
            ORDER BY t.TransactionDT ASC, t.TransactionID ASC
        ) TO '{out_sql}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000);
        """
        print(f"[ingest] Joining IEEE-CIS tables out-of-core into {out_path} ...")
        con.execute(query)
    finally:
        con.close()

    print(f"[ingest] Built {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
    return out_path


def main() -> None:
    """CLI entrypoint for IEEE-CIS download and DuckDB Parquet conversion."""
    build_joined_parquet()


if __name__ == "__main__":
    main()
