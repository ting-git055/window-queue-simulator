"""Contract and validation tests for the FastAPI queue simulator."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api import app
from queue_lab import __version__

client = TestClient(app)


def make_payload(**overrides):
    payload = {
        "arrival_rate": 1.2,
        "mean_service_time": 2.0,
        "duration": 90.0,
        "warmup": 15.0,
        "threshold": 5.0,
        "replications": 5,
        "base_seed": 77,
        "window_counts": [3, 4],
        "target_probability": 0.10,
    }
    payload.update(overrides)
    return payload


def test_health_returns_ok():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "window-queue-api",
        "version": __version__,
    }


def test_simulate_returns_contract_rows_and_recommendation():
    response = client.post("/simulate", json=make_payload())
    assert response.status_code == 200
    body = response.json()

    assert set(body) == {"config", "recommended_windows", "results"}
    assert [row["windows"] for row in body["results"]] == [3, 4]
    assert body["config"]["replications"] == 5

    required = {
        "windows",
        "n_simulated",
        "n_observed",
        "n_over",
        "avg_wait",
        "avg_wait_ci_lower",
        "avg_wait_ci_upper",
        "utilization",
        "p_wait_over",
        "p_wait_over_ci_lower",
        "p_wait_over_ci_upper",
        "theory_stable",
        "theory_avg_wait",
        "theory_p_wait_over",
        "meets_target",
        "recommended",
    }
    for row in body["results"]:
        assert required <= set(row)


def test_simulate_returns_erlang_c_reference_values():
    response = client.post("/simulate", json=make_payload())
    row = next(x for x in response.json()["results"] if x["windows"] == 4)
    assert row["theory_stable"] is True
    assert row["theory_avg_wait"] == pytest.approx(0.3588039867109634)
    assert row["theory_p_wait_over"] == pytest.approx(0.005257379401948947)
    assert row["theory_utilization"] == pytest.approx(0.60)


def test_simulate_is_reproducible_with_same_seed():
    payload = make_payload()
    first = client.post("/simulate", json=payload)
    second = client.post("/simulate", json=payload)

    assert first.status_code == second.status_code == 200
    assert first.json()["results"] == second.json()["results"]


def test_recommendation_matches_target_and_result_flags():
    response = client.post(
        "/simulate",
        json=make_payload(target_probability=0.99),
    )
    body = response.json()
    assert body["recommended_windows"] is not None
    recommended = body["recommended_windows"]
    flagged = [row["windows"] for row in body["results"] if row["recommended"]]
    assert flagged == [recommended]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("arrival_rate", 0),
        ("arrival_rate", 5.1),
        ("mean_service_time", 0),
        ("duration", 0),
        ("warmup", -1),
        ("threshold", -1),
        ("replications", 1),
        ("base_seed", -1),
        ("target_probability", 0),
        ("target_probability", 1),
    ],
)
def test_simulate_rejects_invalid_scalar_values(field, value):
    response = client.post("/simulate", json=make_payload(**{field: value}))
    assert response.status_code == 422


@pytest.mark.parametrize(
    "window_counts",
    [[], [0, 4], [9], [4, 4]],
)
def test_simulate_rejects_invalid_window_counts(window_counts):
    response = client.post(
        "/simulate",
        json=make_payload(window_counts=window_counts),
    )
    assert response.status_code == 422


def test_simulate_rejects_warmup_not_less_than_duration():
    response = client.post(
        "/simulate",
        json=make_payload(duration=60, warmup=60),
    )
    assert response.status_code == 422
    assert "预热时长必须小于仿真时长" in response.text


def test_simulate_rejects_too_many_expected_arrivals():
    response = client.post(
        "/simulate",
        json=make_payload(
            arrival_rate=5.0,
            duration=480.0,
            warmup=120.0,
            replications=200,
            window_counts=list(range(1, 9)),
        ),
    )
    assert response.status_code == 422
    assert "超过上限" in response.text


def test_simulate_rejects_unknown_fields():
    payload = make_payload()
    payload["unexpected"] = 1
    response = client.post("/simulate", json=payload)
    assert response.status_code == 422


def test_openapi_documents_health_and_simulate():
    response = client.get("/openapi.json")
    assert response.status_code == 200
    schema = response.json()
    assert schema["info"]["title"] == "Window Queue Simulator API"
    assert "/health" in schema["paths"]
    assert "/simulate" in schema["paths"]
