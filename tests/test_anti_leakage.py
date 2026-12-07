"""Strict anti-leakage structural guards and future-perturbation invariance tests."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest

from src.features.build_dataset import (
    ASOF_FEATURE_COLS,
    assert_clean_feature_matrix,
    compute_asof_entity_features,
)
from src.utils.config import resolve_path


def test_assert_clean_feature_matrix_blocks_forbidden_columns() -> None:
    """Identifiers, raw timestamps, and targets must raise ValueError."""
    assert_clean_feature_matrix(["TransactionAmt", "card_txn_cnt_1h", "V258"])
    for bad in ("TransactionID", "TransactionDT", "isFraud", "split_id", "txn_day"):
        with pytest.raises(ValueError):
            assert_clean_feature_matrix(["TransactionAmt", bad])


def test_saved_feature_metadata_contains_zero_leakage_columns() -> None:
    """Tracked production bundle feature schema must pass assert_clean_feature_matrix cleanly."""
    bundle = joblib.load(resolve_path("app/data/fraud_bundle.joblib"))
    feature_cols = bundle["feature_cols"]
    assert_clean_feature_matrix(feature_cols)
    assert len(feature_cols) >= 100
    assert set(ASOF_FEATURE_COLS).issubset(set(feature_cols))


def test_asof_velocity_and_graph_features_are_invariant_to_future_perturbation() -> None:
    """Mutating future rows (t > t0) or appending new future frauds must never alter t <= t0 features."""
    base_df = pd.DataFrame(
        {
            "TransactionID": [101, 102, 103, 104, 105],
            "TransactionDT": [1000.0, 2000.0, 5000.0, 12000.0, 90000.0],
            "TransactionAmt": [50.0, 80.0, 120.0, 300.0, 950.0],
            "card1": [9001, 9001, 9001, 9001, 9001],
            "addr1": [200, 200, 200, 200, 200],
            "D1": [5.0, 5.0, 5.0, 5.0, 5.0],
            "P_emaildomain": ["a@x.com", "b@x.com", "a@x.com", "c@x.com", "d@x.com"],
            "DeviceInfo": ["iOS", "iOS", "Chrome", "iOS", "Firefox"],
            "DeviceType": ["mobile", "mobile", "desktop", "mobile", "desktop"],
        }
    )

    # Perturb rows at t > 5000 and append two extra future transactions
    perturbed_df = base_df.copy()
    perturbed_df.loc[perturbed_df["TransactionDT"] > 5000.0, "TransactionAmt"] = [9999.0, 8888.0]
    perturbed_df.loc[perturbed_df["TransactionDT"] > 5000.0, "P_emaildomain"] = ["evil1.com", "evil2.com"]
    extra = pd.DataFrame(
        {
            "TransactionID": [106, 107],
            "TransactionDT": [100000.0, 105000.0],
            "TransactionAmt": [5000.0, 6000.0],
            "card1": [9001, 9001],
            "addr1": [200, 200],
            "D1": [5.0, 5.0],
            "P_emaildomain": ["z1.com", "z2.com"],
            "DeviceInfo": ["iOS", "iOS"],
            "DeviceType": ["mobile", "mobile"],
        }
    )
    perturbed_df = pd.concat([perturbed_df, extra], ignore_index=True)

    feat_base = compute_asof_entity_features(base_df)
    feat_pert = compute_asof_entity_features(perturbed_df)

    # Prefix rows (t <= 5000, first 3 rows) must be bit-for-bit identical
    pd.testing.assert_frame_equal(
        feat_base.iloc[:3].reset_index(drop=True),
        feat_pert.iloc[:3].reset_index(drop=True),
    )


def test_same_second_transactions_do_not_leak_across_each_other() -> None:
    """Two transactions sharing the exact same TransactionDT must not see each other's counts."""
    df = pd.DataFrame(
        {
            "TransactionID": [1, 2, 3],
            "TransactionDT": [10000.0, 10000.0, 10500.0],
            "TransactionAmt": [100.0, 500.0, 200.0],
            "card1": [777, 777, 777],
            "addr1": [10, 10, 10],
            "D1": [1.0, 1.0, 1.0],
            "P_emaildomain": ["gmail.com", "yahoo.com", "gmail.com"],
            "DeviceInfo": ["Mac", "Mac", "Mac"],
            "DeviceType": ["desktop", "desktop", "desktop"],
        }
    )
    feats = compute_asof_entity_features(df)
    assert feats.loc[0, "card_prior_cnt"] == 0.0
    assert feats.loc[1, "card_prior_cnt"] == 0.0
    assert feats.loc[2, "card_prior_cnt"] == 2.0
    assert np.isclose(feats.loc[2, "card_amt_sum_24h"], 600.0)
