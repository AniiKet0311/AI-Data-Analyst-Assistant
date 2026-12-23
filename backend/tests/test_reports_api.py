
from io import BytesIO

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook

from app.main import app
from app.api import datasets


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "order_id": ["O001", "O002", "O003", "O004"],
        "order_date": [
            "2026-01-05",
            "2026-01-15",
            "2026-02-10",
            "2026-02-20",
        ],
        "region": ["West", "East", "West", "East"],
        "product": ["Laptop", "Mobile", "Laptop", "Tablet"],
        "quantity": [1, 2, 3, 4],
        "revenue": [100.0, 200.0, 150.0, 50.0],
        "profit": [20.0, 50.0, 30.0, -5.0],
    })


@pytest.fixture
def uploaded_dataset(monkeypatch, sample_df):
    monkeypatch.setattr(datasets, "current_dataset", sample_df)
    monkeypatch.setattr(
        datasets,
        "current_filename",
        "sales_data.xlsx",
    )
    return sample_df


def test_reports_summary_requires_uploaded_dataset(
    client,
    monkeypatch,
):
    monkeypatch.setattr(datasets, "current_dataset", None)
    monkeypatch.setattr(datasets, "current_filename", None)

    response = client.get("/api/reports/summary")

    assert response.status_code == 404
    assert "No dataset uploaded" in response.json()["detail"]


def test_reports_summary_rejects_empty_dataset(
    client,
    monkeypatch,
):
    monkeypatch.setattr(
        datasets,
        "current_dataset",
        pd.DataFrame(),
    )

    response = client.get("/api/reports/summary")

    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_reports_summary_returns_business_metrics(
    client,
    uploaded_dataset,
):
    response = client.get("/api/reports/summary")

    assert response.status_code == 200

    data = response.json()

    assert data["filename"] == "sales_data.xlsx"
    assert data["rows"] == 4
    assert data["columns"] == 7

    assert data["total_revenue"] == 500.0
    assert data["total_profit"] == 95.0
    assert data["total_orders"] == 4
    assert data["average_order_value"] == 125.0
    assert data["profit_margin"] == 19.0
    assert data["total_quantity"] == 10.0

    assert data["revenue_available"] is True
    assert data["profit_available"] is True


def test_reports_summary_applies_region_filter(
    client,
    uploaded_dataset,
):
    response = client.get(
        "/api/reports/summary",
        params={"region": "West"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["rows"] == 2
    assert data["total_revenue"] == 250.0
    assert data["total_profit"] == 50.0
    assert data["applied_filters"]["region"] == "West"


def test_reports_summary_applies_product_filter(
    client,
    uploaded_dataset,
):
    response = client.get(
        "/api/reports/summary",
        params={"product": "Laptop"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["rows"] == 2
    assert data["total_revenue"] == 250.0
    assert data["total_profit"] == 50.0
    assert data["applied_filters"]["product"] == "Laptop"


def test_reports_summary_applies_date_filter(
    client,
    uploaded_dataset,
):
    response = client.get(
        "/api/reports/summary",
        params={
            "start_date": "2026-02-01",
            "end_date": "2026-02-28",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["rows"] == 2
    assert data["total_revenue"] == 200.0
    assert data["total_profit"] == 25.0
    assert data["applied_filters"]["start_date"] == "2026-02-01"
    assert data["applied_filters"]["end_date"] == "2026-02-28"


def test_reports_summary_rejects_invalid_date_range(
    client,
    uploaded_dataset,
):
    response = client.get(
        "/api/reports/summary",
        params={
            "start_date": "2026-02-28",
            "end_date": "2026-02-01",
        },
    )

    assert response.status_code == 400
    assert "start_date" in response.json()["detail"]


def test_reports_summary_rejects_filters_without_matching_records(
    client,
    uploaded_dataset,
):
    response = client.get(
        "/api/reports/summary",
        params={"region": "Unknown Region"},
    )

    assert response.status_code == 400
    assert "No records" in response.json()["detail"]


def test_reports_summary_rejects_unsupported_region_filter(
    client,
    monkeypatch,
):
    df = pd.DataFrame({
        "order_id": ["O001", "O002"],
        "revenue": [100, 200],
    })

    monkeypatch.setattr(datasets, "current_dataset", df)
    monkeypatch.setattr(datasets, "current_filename", "simple.xlsx")

    response = client.get(
        "/api/reports/summary",
        params={"region": "West"},
    )

    assert response.status_code == 400


def test_reports_pdf_export_returns_valid_pdf(
    client,
    uploaded_dataset,
):
    response = client.get("/api/reports/export/pdf")

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert "InsightAI_Business_Report.pdf" in response.headers[
        "content-disposition"
    ]
    assert response.content.startswith(b"%PDF")


def test_reports_excel_export_returns_valid_workbook(
    client,
    uploaded_dataset,
):
    response = client.get("/api/reports/export/excel")

    assert response.status_code == 200

    assert (
        "application/vnd.openxmlformats-officedocument."
        "spreadsheetml.sheet"
        in response.headers["content-type"]
    )

    assert "InsightAI_Business_Report.xlsx" in response.headers[
        "content-disposition"
    ]

    workbook = load_workbook(
        BytesIO(response.content),
        read_only=True,
    )

    assert "Executive Summary" in workbook.sheetnames
    assert "Regional Revenue" in workbook.sheetnames
    assert "Applied Filters" in workbook.sheetnames

    workbook.close()


def test_reports_pdf_export_requires_uploaded_dataset(
    client,
    monkeypatch,
):
    monkeypatch.setattr(datasets, "current_dataset", None)

    response = client.get("/api/reports/export/pdf")

    assert response.status_code == 404


def test_reports_excel_export_requires_uploaded_dataset(
    client,
    monkeypatch,
):
    monkeypatch.setattr(datasets, "current_dataset", None)

    response = client.get("/api/reports/export/excel")

    assert response.status_code == 404


def test_reports_exports_respect_region_filter(
    client,
    uploaded_dataset,
):
    pdf_response = client.get(
        "/api/reports/export/pdf",
        params={"region": "West"},
    )

    excel_response = client.get(
        "/api/reports/export/excel",
        params={"region": "West"},
    )

    assert pdf_response.status_code == 200
    assert pdf_response.content.startswith(b"%PDF")

    assert excel_response.status_code == 200

    workbook = load_workbook(
        BytesIO(excel_response.content),
        read_only=True,
    )

    summary = workbook["Executive Summary"]

    assert summary["B4"].value == 2

    workbook.close()
