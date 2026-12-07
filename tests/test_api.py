"""FastAPI endpoint contracts, SHAP driver format, validation, and latency tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.main import app


def test_health_and_model_info_endpoints() -> None:
    """GET /health and /model-info must return loaded model metadata and SLA status."""
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        body_h = r_health.json()
        assert body_h["status"] == "ok"
        assert body_h["verified_p95_latency_ms"] < 50.0

        r_info = client.get("/model-info")
        assert r_info.status_code == 200
        body_i = r_info.json()
        assert body_i["total_rows"] == 590540
        assert body_i["modeling"]["n_features"] >= 100


def test_score_transaction_returns_valid_3zone_triage_and_shap_drivers() -> None:
    """POST /score-transaction must return calibrated probability, dynamic cutoffs, and 5 TreeSHAP drivers."""
    with TestClient(app) as client:
        payload = {
            "TransactionAmt": 480.0,
            "ProductCD": "C",
            "card4": "visa",
            "card6": "credit",
            "P_emaildomain": "gmail.com",
            "card_txn_cnt_1h": 4.0,
            "card_amt_ratio": 3.5,
            "device_distinct_cards_7d": 3.0,
        }
        resp = client.post("/score-transaction", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert 0.0 <= data["calibrated_probability"] <= 1.0
        assert data["triage_decision"] in {"APPROVE", "STEP_UP_REVIEW", "DECLINE"}
        assert len(data["top_shap_drivers"]) == 5
        assert set(data["dynamic_thresholds"].keys()) == {"t_review", "t_block", "t_direct"}
        assert data["inference_latency_ms"] < 150.0


def test_score_transaction_warm_latency_under_50ms() -> None:
    """Warm single-transaction API call must satisfy < 50 ms inference budget."""
    with TestClient(app) as client:
        payload = {"TransactionAmt": 120.0, "ProductCD": "W"}
        client.post("/score-transaction", json=payload)
        lats = [client.post("/score-transaction", json=payload).json()["inference_latency_ms"] for _ in range(10)]
        assert sorted(lats)[8] < 50.0


def test_score_transaction_rejects_non_positive_amount() -> None:
    """Pydantic schema must reject non-positive TransactionAmt with 422."""
    with TestClient(app) as client:
        resp = client.post("/score-transaction", json={"TransactionAmt": -10.0})
        assert resp.status_code == 422


def test_triage_policy_endpoint_simulates_custom_economics() -> None:
    """POST /triage-policy must run exact Holdout simulation for requested period."""
    with TestClient(app) as client:
        resp = client.post(
            "/triage-policy",
            json={"chargeback_fee_usd": 25.0, "ops_review_cap_pct": 0.02, "period": "late_holdout"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["period"] == "late_holdout"
        assert body["triage_3zone"]["review_rate_pct"] <= 2.1
        assert body["triage_3zone"]["net_savings_usd"] > body["fixed_cutoff_50"]["net_savings_usd"]
