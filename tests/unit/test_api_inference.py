"""Unit guards for Task 7.4 — model inventory and scoring service.

No database required: inventory reads committed bundles; scoring routes are
tested through monkeypatched failures and a fake scored frame (the live
pipeline is guarded in tests/integration/test_api_inference.py).
"""

from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError

from nexus.api import create_app
from nexus.api.app import TOKEN_ENV_VAR
from nexus.api.services import inference
from nexus.api.services.inference import MODEL_SPECS, MODELS_DIR, sha256_file

# ------------------------------------------------------------- inventory


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app())


def test_inventory_lists_all_four_committed_bundles(client):
    r = client.get("/api/v1/models")
    assert r.status_code == 200
    models = r.json()["models"]
    assert [m["model_id"] for m in models] == ["churn", "clv", "forecast", "rfm"]
    for m in models:
        spec = MODEL_SPECS[m["model_id"]]
        assert m["bundle"] == f"models/{spec['bundle']}"
        # sha is of the exact bytes on disk (pin-what-you-serve)
        assert m["bundle_sha256"] == sha256_file(MODELS_DIR / spec["bundle"])
        assert m["metrics"] == f"models/{spec['metrics']}"


def test_inventory_headlines_match_observed_metrics(client):
    models = client.get("/api/v1/models").json()["models"]
    headlines = {m["model_id"]: m["headline"] for m in models}
    assert headlines["churn"]["best_model"] == "logistic_regression"
    assert headlines["churn"]["threshold"] == 0.791
    assert headlines["churn"]["positive_class"] == "will_reorder"
    assert headlines["clv"]["propensity_model"] == "logistic_regression"
    assert headlines["clv"]["value_model"] == "lightgbm_value"
    assert headlines["forecast"]["best_model"] == "ridge"
    assert headlines["forecast"]["mase_scale"]["value"] == pytest.approx(36.54957507082153)
    assert headlines["rfm"] == {"chosen_k": 2, "segments": 2}
    # customer-level models share the scoring snapshot; forecast does not
    snaps = {m["model_id"]: m["snapshot"] for m in client.get("/api/v1/models").json()["models"]}
    assert snaps["churn"] == snaps["clv"] == snaps["rfm"] == "2018-06-01"
    assert snaps["forecast"] is None


def test_inventory_is_byte_deterministic(client):
    a = client.get("/api/v1/models")
    b = client.get("/api/v1/models")
    assert a.content == b.content


def test_churn_detail_exposes_the_documented_bundle_contract(client):
    r = client.get("/api/v1/models/churn")
    assert r.status_code == 200
    d = r.json()
    assert set(d["bundle_keys"]) == {
        "model", "model_name", "feature_names", "state_categories",
        "fill_values", "threshold", "config", "selection_metric",
    }
    assert d["threshold"] == 0.791
    assert len(d["feature_names"]) == 21
    assert d["config"]["snapshot"] == "2018-06-01"
    assert d["metrics_payload"]["task"]  # evidence JSON served through


def test_unknown_model_is_404(client):
    assert client.get("/api/v1/models/nope").status_code == 404
    assert "nope" not in client.get("/api/v1/models/nope").text  # generic body


# ------------------------------------------------------- request validation


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"customer_ids": []},
        {"customer_ids": ["x"] * 501},
        {"customer_ids": [1, 2]},  # ids are strings
        {"customer_ids": ["ok"], "extra": True},  # extra=forbid
    ],
)
def test_invalid_prediction_request_is_422(client, body):
    assert client.post("/api/v1/predictions", json=body).status_code == 422


# ------------------------------------------------------------- auth


def test_inference_routes_require_the_token_when_configured(client, monkeypatch):
    monkeypatch.setenv(TOKEN_ENV_VAR, "secret-token")
    assert client.get("/api/v1/models").status_code == 401
    assert client.get("/api/v1/models/churn").status_code == 401
    assert client.post("/api/v1/predictions", json={"customer_ids": ["x"]}).status_code == 401
    ok = client.get("/api/v1/models", headers={"Authorization": "Bearer secret-token"})
    assert ok.status_code == 200


# -------------------------------------------------------- 503 degradation


def test_warehouse_failure_maps_to_503_without_leaking_details(client, monkeypatch):
    inference.reset_caches()  # ensure the failure path is actually exercised

    def _boom(*_args, **_kwargs):
        raise SQLAlchemyError("connection refused: nexus_admin@secret-host")

    monkeypatch.setattr(inference, "load_churn_data", _boom)
    r = client.post("/api/v1/predictions", json={"customer_ids": ["any"]})
    assert r.status_code == 503
    assert "secret-host" not in r.text
    assert "connection refused" not in r.text


def test_missing_bundle_maps_to_503(client, monkeypatch):
    def _gone(_model_id):
        raise inference.ModelUnavailable("bundle churn_model.joblib unavailable")

    monkeypatch.setattr(inference, "load_bundle", _gone)
    assert client.get("/api/v1/models").status_code == 503
    assert client.post("/api/v1/predictions", json={"customer_ids": ["x"]}).status_code == 503


# --------------------------------------------- score assembly (fake frame)


@pytest.fixture
def fake_scored(monkeypatch):
    frame = pd.DataFrame(
        {
            "p_reorder_raw": [0.9, 0.1],
            "p_reorder_calibrated": [0.4, 0.05],
            "churn_risk": [0.6, 0.95],
            "value_pred_60d_brl": [100.0, 20.0],
            "expected_revenue_60d_brl": [40.0, 1.0],
            "decile": [0, 9],
            "segment_id": [1, 0],
            "segment_name": ["Recent · High-value · Repeat-heavy", "Other"],
            "recency_days": [12, 300],
            "frequency_orders": [2, 1],
            "monetary_total_brl": [2340.08, 55.5],
        },
        index=pd.Index(["cust-a", "cust-b"], name="customer_unique_id"),
    )
    provenance = {
        "snapshot": "2018-06-01",
        "threshold": 0.791,
        "bundle_shas": {"churn": "aa", "clv": "bb", "rfm": "cc"},
    }
    monkeypatch.setattr(inference, "_scored", lambda: (frame, provenance))
    return frame


def test_score_assembles_dedupes_and_reports_not_found(fake_scored):
    out = inference.score_customers(["cust-b", "cust-a", "cust-b", "ghost"])
    assert out["requested"] == 4
    assert out["scored"] == 2
    assert out["not_found"] == ["ghost"]
    assert [p["customer_id"] for p in out["predictions"]] == ["cust-b", "cust-a"]
    first = out["predictions"][1]  # cust-a: raw 0.9 >= 0.791 -> reorder predicted
    assert first["churn"]["predicted_reorder"] is True
    assert first["value"]["decile"] == 0
    assert first["segment"]["segment_id"] == 1
    assert first["profile"]["monetary_total_brl"] == 2340.08
    assert out["snapshot"] == "2018-06-01"
    # hurdle identity: expected = calibrated p x value
    assert first["value"]["expected_revenue_60d_brl"] == pytest.approx(0.4 * 100.0)
