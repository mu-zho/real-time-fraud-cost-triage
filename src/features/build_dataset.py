"""Strict as-of entity/graph velocity features and Train-only V-feature selection."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from src.utils.config import load_config, resolve_path, save_json_file

FORBIDDEN_FEATURE_COLS: frozenset[str] = frozenset(
    {
        "TransactionID",
        "TransactionDT",
        "isFraud",
        "split_id",
        "txn_day",
        "card_addr_key",
        "uid_proxy",
        "email_key",
        "device_key",
    }
)

ASOF_FEATURE_COLS: tuple[str, ...] = (
    "card_txn_cnt_1h",
    "card_txn_cnt_24h",
    "card_txn_cnt_7d",
    "card_amt_sum_24h",
    "card_amt_sum_7d",
    "card_prior_cnt",
    "card_hist_amt_mean",
    "card_hist_amt_std",
    "card_amt_ratio",
    "card_amt_zscore",
    "card_secs_since_prev",
    "card_distinct_emails_7d",
    "card_distinct_devices_7d",
    "uid_txn_cnt_24h",
    "uid_txn_cnt_7d",
    "uid_amt_sum_24h",
    "uid_prior_cnt",
    "uid_hist_amt_mean",
    "uid_amt_ratio",
    "uid_secs_since_prev",
    "email_txn_cnt_24h",
    "email_amt_sum_24h",
    "email_distinct_cards_7d",
    "device_txn_cnt_24h",
    "device_distinct_cards_7d",
)

CORE_NUMERIC_COLS: tuple[str, ...] = (
    "TransactionAmt",
    "card1",
    "card2",
    "card3",
    "card5",
    "addr1",
    "addr2",
    "dist1",
    "dist2",
    "C1",
    "C2",
    "C3",
    "C4",
    "C5",
    "C6",
    "C7",
    "C8",
    "C9",
    "C10",
    "C11",
    "C12",
    "C13",
    "C14",
    "D1",
    "D2",
    "D3",
    "D4",
    "D5",
    "D8",
    "D9",
    "D10",
    "D11",
    "D15",
    "id_01",
    "id_02",
    "id_03",
    "id_05",
    "id_06",
    "id_11",
    "id_13",
    "id_17",
    "id_19",
    "id_20",
    "has_identity",
)

CATEGORICAL_COLS: tuple[str, ...] = (
    "ProductCD",
    "card4",
    "card6",
    "P_emaildomain",
    "R_emaildomain",
    "M1",
    "M2",
    "M3",
    "M4",
    "M5",
    "M6",
    "M7",
    "M8",
    "M9",
    "DeviceType",
    "id_12",
    "id_15",
    "id_28",
    "id_29",
    "id_31",
)

FREE_EMAIL_DOMAINS: frozenset[str] = frozenset(
    {"gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "aol.com", "icloud.com", "live.com", "msn.com"}
)


def assert_clean_feature_matrix(feature_cols: list[str] | tuple[str, ...]) -> None:
    """Block identifiers, raw timestamps, and targets from entering model features."""
    bad = set(feature_cols) & set(FORBIDDEN_FEATURE_COLS)
    if bad:
        raise ValueError(f"Forbidden leakage columns present in feature matrix: {sorted(bad)}")
    for col in feature_cols:
        if col.lower().startswith("isfraud") or col == "TransactionDT":
            raise ValueError(f"Forbidden target/timestamp column in feature matrix: {col}")


def _safe_str_series(df: pd.DataFrame, col: str, fill: str = "MISSING") -> pd.Series:
    """Safely convert any column (including nullable pandas boolean/Int64) to clean str."""
    if col not in df.columns:
        return pd.Series([fill] * len(df), index=df.index, dtype="object")
    s = df[col].astype("object")
    return s.where(~s.isna(), fill).astype(str)


def _make_entity_keys(df: pd.DataFrame) -> tuple[list[str], list[str], list[str], list[str]]:
    """Construct entity keys from strictly current-row payment and identity attributes."""
    card1 = df["card1"].fillna(-1).astype("int64").astype(str) if "card1" in df else pd.Series(["-1"] * len(df))
    addr1 = df["addr1"].fillna(-1).astype("int64").astype(str) if "addr1" in df else pd.Series(["-1"] * len(df))
    card_addr = (card1 + "_" + addr1).tolist()

    d1 = df["D1"].fillna(0.0).to_numpy(dtype=np.float64) if "D1" in df else np.zeros(len(df), dtype=np.float64)
    dt = df["TransactionDT"].to_numpy(dtype=np.float64)
    open_day = np.floor(dt / 86400.0 - d1).astype(np.int64)
    uid_proxy = [f"{ca}_{od}" for ca, od in zip(card_addr, open_day, strict=False)]

    p_email = _safe_str_series(df, "P_emaildomain", "MISSING").tolist()

    if "DeviceInfo" in df or "DeviceType" in df:
        dinfo = _safe_str_series(df, "DeviceInfo", "MISSING")
        dtype = _safe_str_series(df, "DeviceType", "MISSING")
        device_key = [
            "MISSING" if (di == "MISSING" and dt_ == "MISSING") else f"{di}_{dt_}"
            for di, dt_ in zip(dinfo.tolist(), dtype.tolist(), strict=False)
        ]
    else:
        device_key = ["MISSING"] * len(df)

    return card_addr, uid_proxy, p_email, device_key


def compute_asof_entity_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly past-only (t_prev < t_curr) velocity and 7-day graph fan-in features.

    Processes rows in ascending (TransactionDT, TransactionID) order and flushes entity state
    only when TransactionDT strictly advances, guaranteeing zero same-second or future leakage.
    """
    n = len(df)
    if n == 0:
        return pd.DataFrame(columns=list(ASOF_FEATURE_COLS))

    sort_cols = ["TransactionDT", "TransactionID"] if "TransactionID" in df.columns else ["TransactionDT"]
    order = df.sort_values(sort_cols, kind="mergesort").index.to_numpy()
    ordered = df.loc[order].reset_index(drop=True)

    dts = ordered["TransactionDT"].to_numpy(dtype=np.float64)
    amts = ordered["TransactionAmt"].to_numpy(dtype=np.float64)
    card_keys, uid_keys, email_keys, device_keys = _make_entity_keys(ordered)

    out = {col: np.zeros(n, dtype=np.float32) for col in ASOF_FEATURE_COLS}
    out["card_secs_since_prev"].fill(-1.0)
    out["uid_secs_since_prev"].fill(-1.0)
    out["card_amt_ratio"].fill(1.0)
    out["uid_amt_ratio"].fill(1.0)

    # State stores for strictly past transactions
    card_win_1h: dict[str, deque[float]] = defaultdict(deque)
    card_win_24h: dict[str, deque[tuple[float, float]]] = defaultdict(deque)
    card_sum_24h: dict[str, float] = defaultdict(float)
    card_win_7d: dict[str, deque[tuple[float, float, str, str]]] = defaultdict(deque)
    card_sum_7d: dict[str, float] = defaultdict(float)
    card_emails_7d: dict[str, Counter[str]] = defaultdict(Counter)
    card_devices_7d: dict[str, Counter[str]] = defaultdict(Counter)
    card_stats: dict[str, list[float]] = {}  # [count, mean, m2, last_dt]

    uid_win_24h: dict[str, deque[tuple[float, float]]] = defaultdict(deque)
    uid_sum_24h: dict[str, float] = defaultdict(float)
    uid_win_7d: dict[str, deque[float]] = defaultdict(deque)
    uid_stats: dict[str, list[float]] = {}  # [count, mean, last_dt]

    email_win_24h: dict[str, deque[tuple[float, float]]] = defaultdict(deque)
    email_sum_24h: dict[str, float] = defaultdict(float)
    email_win_7d: dict[str, deque[tuple[float, str]]] = defaultdict(deque)
    email_cards_7d: dict[str, Counter[str]] = defaultdict(Counter)

    dev_win_24h: dict[str, deque[float]] = defaultdict(deque)
    dev_win_7d: dict[str, deque[tuple[float, str]]] = defaultdict(deque)
    dev_cards_7d: dict[str, Counter[str]] = defaultdict(Counter)

    pending: list[tuple[float, float, str, str, str, str]] = []
    current_dt = float(dts[0])

    def _flush_pending() -> None:
        for p_dt, p_amt, p_card, p_uid, p_email, p_dev in pending:
            card_win_1h[p_card].append(p_dt)
            card_win_24h[p_card].append((p_dt, p_amt))
            card_sum_24h[p_card] += p_amt
            card_win_7d[p_card].append((p_dt, p_amt, p_email, p_dev))
            card_sum_7d[p_card] += p_amt
            if p_email != "MISSING":
                card_emails_7d[p_card][p_email] += 1
            if p_dev != "MISSING":
                card_devices_7d[p_card][p_dev] += 1

            st = card_stats.get(p_card)
            if st is None:
                card_stats[p_card] = [1.0, p_amt, 0.0, p_dt]
            else:
                cnt_new = st[0] + 1.0
                delta = p_amt - st[1]
                mean_new = st[1] + delta / cnt_new
                st[2] += delta * (p_amt - mean_new)
                st[1] = mean_new
                st[0] = cnt_new
                st[3] = p_dt

            uid_win_24h[p_uid].append((p_dt, p_amt))
            uid_sum_24h[p_uid] += p_amt
            uid_win_7d[p_uid].append(p_dt)
            ust = uid_stats.get(p_uid)
            if ust is None:
                uid_stats[p_uid] = [1.0, p_amt, p_dt]
            else:
                cnt_u = ust[0] + 1.0
                ust[1] += (p_amt - ust[1]) / cnt_u
                ust[0] = cnt_u
                ust[2] = p_dt

            if p_email != "MISSING":
                email_win_24h[p_email].append((p_dt, p_amt))
                email_sum_24h[p_email] += p_amt
                email_win_7d[p_email].append((p_dt, p_card))
                email_cards_7d[p_email][p_card] += 1

            if p_dev != "MISSING":
                dev_win_24h[p_dev].append(p_dt)
                dev_win_7d[p_dev].append((p_dt, p_card))
                dev_cards_7d[p_dev][p_card] += 1
        pending.clear()

    for i in range(n):
        dt_i = float(dts[i])
        amt_i = float(amts[i])
        ck = card_keys[i]
        uk = uid_keys[i]
        ek = email_keys[i]
        dk = device_keys[i]

        if dt_i > current_dt:
            _flush_pending()
            current_dt = dt_i

        # Expire card_addr windows
        c1h = card_win_1h[ck]
        cut_1h = dt_i - 3600.0
        while c1h and c1h[0] < cut_1h:
            c1h.popleft()
        out["card_txn_cnt_1h"][i] = float(len(c1h))

        c24 = card_win_24h[ck]
        cut_24h = dt_i - 86400.0
        while c24 and c24[0][0] < cut_24h:
            _, old_amt = c24.popleft()
            card_sum_24h[ck] -= old_amt
        out["card_txn_cnt_24h"][i] = float(len(c24))
        out["card_amt_sum_24h"][i] = float(max(0.0, card_sum_24h[ck]))

        c7 = card_win_7d[ck]
        cut_7d = dt_i - 604800.0
        ce = card_emails_7d[ck]
        cd = card_devices_7d[ck]
        while c7 and c7[0][0] < cut_7d:
            _, old_amt, old_em, old_dv = c7.popleft()
            card_sum_7d[ck] -= old_amt
            if old_em != "MISSING":
                ce[old_em] -= 1
                if ce[old_em] <= 0:
                    del ce[old_em]
            if old_dv != "MISSING":
                cd[old_dv] -= 1
                if cd[old_dv] <= 0:
                    del cd[old_dv]
        out["card_txn_cnt_7d"][i] = float(len(c7))
        out["card_amt_sum_7d"][i] = float(max(0.0, card_sum_7d[ck]))
        out["card_distinct_emails_7d"][i] = float(len(ce))
        out["card_distinct_devices_7d"][i] = float(len(cd))

        st = card_stats.get(ck)
        if st is not None:
            cnt, mean_val, m2_val, last_dt = st
            out["card_prior_cnt"][i] = float(cnt)
            out["card_hist_amt_mean"][i] = float(mean_val)
            std_val = float(np.sqrt(m2_val / cnt)) if cnt > 1.0 and m2_val > 0.0 else 0.0
            out["card_hist_amt_std"][i] = std_val
            out["card_amt_ratio"][i] = float(amt_i / max(mean_val, 1.0))
            out["card_amt_zscore"][i] = float((amt_i - mean_val) / max(std_val, 5.0))
            out["card_secs_since_prev"][i] = float(dt_i - last_dt)

        # Expire uid_proxy windows
        u24 = uid_win_24h[uk]
        while u24 and u24[0][0] < cut_24h:
            _, old_amt = u24.popleft()
            uid_sum_24h[uk] -= old_amt
        out["uid_txn_cnt_24h"][i] = float(len(u24))
        out["uid_amt_sum_24h"][i] = float(max(0.0, uid_sum_24h[uk]))

        u7 = uid_win_7d[uk]
        while u7 and u7[0] < cut_7d:
            u7.popleft()
        out["uid_txn_cnt_7d"][i] = float(len(u7))

        ust = uid_stats.get(uk)
        if ust is not None:
            out["uid_prior_cnt"][i] = float(ust[0])
            out["uid_hist_amt_mean"][i] = float(ust[1])
            out["uid_amt_ratio"][i] = float(amt_i / max(ust[1], 1.0))
            out["uid_secs_since_prev"][i] = float(dt_i - ust[2])

        # Expire email_key windows
        if ek != "MISSING":
            e24 = email_win_24h[ek]
            while e24 and e24[0][0] < cut_24h:
                _, old_amt = e24.popleft()
                email_sum_24h[ek] -= old_amt
            out["email_txn_cnt_24h"][i] = float(len(e24))
            out["email_amt_sum_24h"][i] = float(max(0.0, email_sum_24h[ek]))

            e7 = email_win_7d[ek]
            ec = email_cards_7d[ek]
            while e7 and e7[0][0] < cut_7d:
                _, old_c = e7.popleft()
                ec[old_c] -= 1
                if ec[old_c] <= 0:
                    del ec[old_c]
            out["email_distinct_cards_7d"][i] = float(len(ec))

        # Expire device_key windows
        if dk != "MISSING":
            d24 = dev_win_24h[dk]
            while d24 and d24[0] < cut_24h:
                d24.popleft()
            out["device_txn_cnt_24h"][i] = float(len(d24))

            d7 = dev_win_7d[dk]
            dc = dev_cards_7d[dk]
            while d7 and d7[0][0] < cut_7d:
                _, old_c = d7.popleft()
                dc[old_c] -= 1
                if dc[old_c] <= 0:
                    del dc[old_c]
            out["device_distinct_cards_7d"][i] = float(len(dc))

        pending.append((dt_i, amt_i, ck, uk, ek, dk))

    # Map back to original input row order
    asof_ordered = pd.DataFrame(out)
    result = pd.DataFrame(index=df.index)
    for col in ASOF_FEATURE_COLS:
        vals = np.empty(n, dtype=np.float32)
        vals[order] = asof_ordered[col].to_numpy(dtype=np.float32)
        result[col] = vals
    return result


def _select_train_v_features(
    train_df: pd.DataFrame,
    v_cols: list[str],
    max_v: int,
    max_missing_rate: float,
    corr_threshold: float,
) -> list[str]:
    """Select top non-redundant V-features strictly on Month 1-3 Train data."""
    if not v_cols:
        return []
    y = train_df["isFraud"].to_numpy(dtype=np.float64)
    y_centered = y - y.mean()
    y_norm = float(np.sqrt(np.sum(y_centered**2))) + 1e-12

    scored: list[tuple[float, str]] = []
    for col in v_cols:
        arr = train_df[col].to_numpy(dtype=np.float64)
        miss = float(np.isnan(arr).mean())
        if miss > max_missing_rate:
            continue
        med = float(np.nanmedian(arr)) if miss < 1.0 else 0.0
        filled = np.where(np.isnan(arr), med, arr)
        std = float(filled.std())
        if std < 1e-8:
            continue
        xc = filled - filled.mean()
        corr = abs(float(np.dot(xc, y_centered)) / ((float(np.sqrt(np.sum(xc**2))) + 1e-12) * y_norm))
        scored.append((corr, col))

    scored.sort(reverse=True)
    candidates = [col for _, col in scored[: max_v * 3]]
    if not candidates:
        return []

    sub = train_df[candidates].copy()
    for col in candidates:
        med = float(sub[col].median())
        sub[col] = sub[col].fillna(0.0 if np.isnan(med) else med)
    corr_mat = sub.corr().abs()

    selected: list[str] = []
    for col in candidates:
        if all(float(corr_mat.loc[col, prev]) <= corr_threshold for prev in selected):
            selected.append(col)
        if len(selected) >= max_v:
            break
    return selected


def build_feature_matrix(cfg: dict[str, Any] | None = None, force: bool = False) -> pd.DataFrame:
    """Build leakage-proof feature matrix with Train-fitted encoders and curated V-features."""
    cfg = cfg or load_config()
    joined_path = resolve_path(cfg["data"]["joined_parquet_path"])
    out_path = resolve_path(cfg["data"]["features_parquet_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not force and out_path.exists() and out_path.stat().st_size > 20_000_000:
        print(f"[features] Reusing existing feature matrix: {out_path}")
        return pd.read_parquet(out_path)

    if not joined_path.exists():
        raise FileNotFoundError(f"Joined Parquet not found at {joined_path}. Run src.data.ingest first.")

    sql_path = joined_path.resolve().as_posix().replace("'", "''")
    con = duckdb.connect(database=":memory:")
    try:
        con.execute(f"SET memory_limit='{cfg['data']['duckdb_memory_limit']}';")
        con.execute(f"SET threads={int(cfg['data']['duckdb_threads'])};")
        df = con.execute(f"SELECT * FROM read_parquet('{sql_path}') ORDER BY TransactionDT ASC, TransactionID ASC").fetch_df()
    finally:
        con.close()

    print(f"[features] Loaded {len(df):,} chronological transactions; computing strictly past as-of velocity & graph features ...")
    asof_df = compute_asof_entity_features(df)

    # Domain & calendar features
    amt = df["TransactionAmt"].to_numpy(dtype=np.float64)
    dt = df["TransactionDT"].to_numpy(dtype=np.float64)
    hour = ((dt / 3600.0) % 24.0).astype(np.float32)
    dow = (np.floor(dt / 86400.0) % 7.0).astype(np.float32)

    p_email = _safe_str_series(df, "P_emaildomain", "MISSING")
    r_email = _safe_str_series(df, "R_emaildomain", "MISSING")

    v_cols = [c for c in df.columns if c.startswith("V") and c[1:].isdigit()]
    d_cols = [c for c in df.columns if c.startswith("D") and c[1:].isdigit()]
    m_cols = [f"M{i}" for i in range(1, 10) if f"M{i}" in df.columns]
    id_num_cols = [f"id_{i:02d}" for i in range(1, 12) if f"id_{i:02d}" in df.columns]

    domain_df = pd.DataFrame(
        {
            "log1p_amt": np.log1p(amt).astype(np.float32),
            "amt_cents": (amt - np.floor(amt)).astype(np.float32),
            "is_round_dollar": (np.abs(amt - np.round(amt)) < 1e-4).astype(np.float32),
            "hour_of_day": hour,
            "hour_sin": np.sin(2.0 * np.pi * hour / 24.0).astype(np.float32),
            "hour_cos": np.cos(2.0 * np.pi * hour / 24.0).astype(np.float32),
            "day_of_week": dow,
            "is_night_hour": ((hour < 6.0) | (hour >= 23.0)).astype(np.float32),
            "email_domain_match": ((p_email != "MISSING") & (p_email == r_email)).astype(np.float32),
            "p_email_is_free": p_email.isin(FREE_EMAIL_DOMAINS).astype(np.float32),
            "r_email_present": (r_email != "MISSING").astype(np.float32),
            "v_missing_count": df[v_cols].isna().sum(axis=1).to_numpy(dtype=np.float32),
            "d_missing_count": df[d_cols].isna().sum(axis=1).to_numpy(dtype=np.float32),
            "m_missing_count": df[m_cols].isna().sum(axis=1).to_numpy(dtype=np.float32),
            "id_missing_count": df[id_num_cols].isna().sum(axis=1).to_numpy(dtype=np.float32),
        },
        index=df.index,
    )

    # Train-only V-feature selection
    train_mask = df["split_id"] == 0
    feat_cfg = cfg["features"]
    selected_v = _select_train_v_features(
        df.loc[train_mask],
        v_cols=v_cols,
        max_v=int(feat_cfg["max_v_features"]),
        max_missing_rate=float(feat_cfg["v_max_missing_rate"]),
        corr_threshold=float(feat_cfg["v_corr_threshold"]),
    )

    # Train-only categorical ordinal + frequency encoding
    cat_mappings: dict[str, dict[str, int]] = {}
    cat_freq_maps: dict[str, dict[str, float]] = {}
    encoded_cat_cols: dict[str, np.ndarray] = {}

    train_len = float(train_mask.sum())
    for col in CATEGORICAL_COLS:
        raw_ser = _safe_str_series(df, col, "MISSING")
        train_ser = raw_ser.loc[train_mask]
        vc = train_ser.value_counts()
        cats = list(vc.index)
        mapping = {cat: idx + 1 for idx, cat in enumerate(cats)}
        freq_map = {cat: float(cnt / train_len) for cat, cnt in vc.items()}
        cat_mappings[col] = mapping
        cat_freq_maps[col] = freq_map

        encoded_cat_cols[f"{col}_ord"] = raw_ser.map(mapping).fillna(0).to_numpy(dtype=np.float32)
        if col in {"ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain", "DeviceType", "id_31"}:
            encoded_cat_cols[f"{col}_freq"] = raw_ser.map(freq_map).fillna(0.0).to_numpy(dtype=np.float32)

    numeric_present = [c for c in CORE_NUMERIC_COLS if c in df.columns]
    numeric_block = df[numeric_present].astype(np.float32)
    v_block = df[selected_v].astype(np.float32)
    cat_block = pd.DataFrame(encoded_cat_cols, index=df.index)

    feature_frames = [numeric_block, domain_df, asof_df, cat_block, v_block]
    X_all = pd.concat(feature_frames, axis=1)
    feature_cols = list(X_all.columns)
    assert_clean_feature_matrix(feature_cols)

    # Impute medians computed strictly on Train for downstream linear/API fallback defaults
    train_medians: dict[str, float] = {}
    for col in feature_cols:
        med = float(X_all.loc[train_mask, col].median())
        train_medians[col] = 0.0 if np.isnan(med) else round(med, 6)

    meta_cols = pd.DataFrame(
        {
            "TransactionID": df["TransactionID"].to_numpy(dtype=np.int64),
            "TransactionDT": df["TransactionDT"].to_numpy(dtype=np.float64),
            "txn_day": df["txn_day"].to_numpy(dtype=np.int32),
            "split_id": df["split_id"].to_numpy(dtype=np.int8),
            "isFraud": df["isFraud"].to_numpy(dtype=np.int8),
            "ProductCD_raw": _safe_str_series(df, "ProductCD", "MISSING").to_numpy(),
            "card4_raw": _safe_str_series(df, "card4", "missing").to_numpy(),
        },
        index=df.index,
    )

    final_df = pd.concat([meta_cols, X_all], axis=1)
    final_df.to_parquet(out_path, index=False, compression="zstd")

    metadata = {
        "n_rows": int(len(final_df)),
        "n_features": int(len(feature_cols)),
        "feature_cols": feature_cols,
        "selected_v_features": selected_v,
        "asof_feature_cols": list(ASOF_FEATURE_COLS),
        "categorical_mappings": cat_mappings,
        "categorical_freq_maps": cat_freq_maps,
        "train_medians": train_medians,
    }
    save_json_file(cfg["paths"]["feature_metadata_path"], metadata)
    print(
        f"[features] Built {len(feature_cols)} leakage-proof features ({len(selected_v)} Train-curated V-cols, "
        f"{len(ASOF_FEATURE_COLS)} as-of velocity/graph cols) -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)"
    )
    return final_df


def main() -> None:
    """CLI entrypoint for building the strict as-of feature matrix."""
    build_feature_matrix()


if __name__ == "__main__":
    main()
