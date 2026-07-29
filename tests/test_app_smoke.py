"""
tests/test_app_smoke.py
~~~~~~~~~~~~~~~~~~~~~~~~
Integration smoke tests for the Flask app (app/app.py).

Per spec Section 8: "Integration tests: full inference path (image in ->
explanation JSON out) on a small fixed set of known images" and the
README's "Import smoke-tests" section
(`python -c "from app.app import app; print('Flask OK')"`).

These tests exercise the routes that don't require a trained checkpoint
(health check, precomputed fallback, validation errors) so the suite can
run before M2 (baseline classifier training) is complete.
"""

import pytest

from app.app import app as flask_app


@pytest.fixture
def client():
    flask_app.config["TESTING"] = True
    with flask_app.test_client() as c:
        yield c


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "ok"


def test_index_renders(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"LeafScan" in resp.data


def test_predict_without_image_field_returns_400(client):
    resp = client.post("/predict", data={})
    assert resp.status_code == 400
    assert "error" in resp.get_json()


def test_precomputed_known_case_returns_full_explanation(client):
    resp = client.get("/precomputed/demo1")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["predicted_class"] == "tomato_early_blight"
    assert data["_source"] == "precomputed"
    assert "differential_reasoning" in data
    assert "treatment" in data


def test_precomputed_unknown_case_returns_404_with_valid_options(client):
    resp = client.get("/precomputed/does_not_exist")
    assert resp.status_code == 404
    body = resp.get_json()
    assert "error" in body
    # Should list the real available case ids to help the caller recover
    assert any(cid in str(body) for cid in ("demo1", "demo2", "demo3"))


@pytest.mark.parametrize("case_id", ["demo1", "demo2", "demo3"])
def test_all_precomputed_demo_cases_have_required_fields(client, case_id):
    resp = client.get(f"/precomputed/{case_id}")
    assert resp.status_code == 200
    data = resp.get_json()
    for field in (
        "predicted_class", "display_name", "confidence", "top_k",
        "hot_regions", "symptom_description", "differential_reasoning",
        "treatment", "confidence_flag",
    ):
        assert field in data, f"{case_id} missing required field '{field}'"
