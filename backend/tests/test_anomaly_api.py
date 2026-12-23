
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.api import datasets


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "Total Revenue": [10, 11, 12, 13, 14, 100],
        "Profit": [1, 2, 3, 4, 5, 100],
        "Quantity": [1, 2, 3, 4, 5, 100],
        "Product": ["A", "B", "C", "D", "E", "F"],
    })


@pytest.fixture
def uploaded_dataset(monkeypatch, sample_df):
    monkeypatch.setattr(datasets, "current_dataset", sample_df)
    return sample_df


def test_detect_anomalies_without_dataset(client, monkeypatch):
    monkeypatch.setattr(datasets, "current_dataset", None)

    response = client.get("/api/anomaly/detect")

    assert response.status_code == 400
    assert "upload a dataset" in response.json()["detail"].lower()


def test_detect_anomalies_with_empty_dataset(client, monkeypatch):
    monkeypatch.setattr(datasets, "current_dataset", pd.DataFrame())

    response = client.get("/api/anomaly/detect")

    assert response.status_code == 400


def test_detect_anomalies_success(client, uploaded_dataset):
    response = client.get("/api/anomaly/detect")

    assert response.status_code == 200

    data = response.json()

    assert data["metric"] == "revenue"
    assert data["column"] == "Total Revenue"
    assert data["method"] == "IQR"
    assert data["summary"]["total_rows"] == 6
    assert data["summary"]["anomalies_detected"] == 1
    assert len(data["anomalies"]) == 1
    assert data["anomalies"][0]["type"] == "high"


@pytest.mark.parametrize(
    ("metric", "column"),
    [
        ("profit", "Profit"),
        ("quantity", "Quantity"),
    ],
)
def test_detect_anomalies_for_selected_metric(
    client, uploaded_dataset, metric, column
):
    response = client.get(
        "/api/anomaly/detect",
        params={"metric": metric},
    )

    assert response.status_code == 200
    assert response.json()["metric"] == metric
    assert response.json()["column"] == column


def test_detect_anomalies_with_custom_parameters(client, uploaded_dataset):
    response = client.get(
        "/api/anomaly/detect",
        params={
            "metric": "revenue",
            "multiplier": 0.5,
            "limit": 1,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["multiplier"] == 0.5
    assert data["returned_count"] <= 1


def test_detect_anomalies_rejects_invalid_metric(client, uploaded_dataset):
    response = client.get(
        "/api/anomaly/detect",
        params={"metric": "sales"},
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "multiplier",
    ["0.4", "3.1"],
)
def test_detect_anomalies_rejects_invalid_multiplier(
    client, uploaded_dataset, multiplier
):
    response = client.get(
        "/api/anomaly/detect",
        params={"multiplier": multiplier},
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "limit",
    ["0", "501"],
)
def test_detect_anomalies_rejects_invalid_limit(
    client, uploaded_dataset, limit
):
    response = client.get(
        "/api/anomaly/detect",
        params={"limit": limit},
    )

    assert response.status_code == 422


def test_detect_anomalies_when_metric_column_is_missing(client, monkeypatch):
    df = pd.DataFrame({
        "Product": ["A", "B", "C", "D"],
        "Category": ["X", "Y", "X", "Y"],
    })
    monkeypatch.setattr(datasets, "current_dataset", df)

    response = client.get("/api/anomaly/detect")

    assert response.status_code == 400
    assert "revenue" in response.json()["detail"].lower()


def test_detect_anomalies_with_insufficient_numeric_values(
    client, monkeypatch
):
    df = pd.DataFrame({
        "Total Revenue": [10, None, None],
    })
    monkeypatch.setattr(datasets, "current_dataset", df)

    response = client.get("/api/anomaly/detect")

    assert response.status_code == 400
    assert "at least 4" in response.json()["detail"].lower()
