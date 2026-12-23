
from io import BytesIO

import pandas as pd
import pytest
from openpyxl import load_workbook

from app.services.reports import (
    build_business_report,
    generate_excel_report,
    generate_pdf_report,
)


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
def report(sample_df):
    return build_business_report(
        sample_df,
        filename="sales_data.xlsx",
        applied_filters={"region": "All"},
    )


def test_build_business_report_calculates_correct_metrics(report):
    assert report["rows"] == 4
    assert report["columns"] == 7

    assert report["total_revenue"] == 500.0
    assert report["total_profit"] == 95.0
    assert report["total_orders"] == 4
    assert report["average_order_value"] == 125.0
    assert report["profit_margin"] == 19.0
    assert report["total_quantity"] == 10.0

    assert report["revenue_available"] is True
    assert report["profit_available"] is True
    assert report["quantity_available"] is True


def test_build_business_report_preserves_metadata(report):
    assert report["filename"] == "sales_data.xlsx"
    assert report["applied_filters"] == {"region": "All"}
    assert report["generated_at"]


def test_build_business_report_groups_regional_performance(report):
    assert report["revenue_by_region"] == [
        {"region": "East", "value": 250.0},
        {"region": "West", "value": 250.0},
    ]

    assert report["profit_by_region"] == [
        {"region": "West", "value": 50.0},
        {"region": "East", "value": 45.0},
    ]


def test_build_business_report_groups_product_performance(report):
    assert report["revenue_by_product"][0] == {
        "product": "Laptop",
        "value": 250.0,
    }

    assert report["quantity_by_product"][0] == {
        "product": "Laptop",
        "value": 4.0,
    }

    assert report["profit_by_product"][0] == {
        "product": "Laptop",
        "value": 50.0,
    }


def test_build_business_report_generates_monthly_trends(report):
    assert report["revenue_trend"] == [
        {"month": "2026-01", "revenue": 300.0},
        {"month": "2026-02", "revenue": 200.0},
    ]

    assert report["profit_trend"] == [
        {"month": "2026-01", "profit": 70.0},
        {"month": "2026-02", "profit": 25.0},
    ]


def test_build_business_report_generates_insights_and_recommendations(report):
    assert len(report["insights"]) >= 2
    assert len(report["recommendations"]) >= 2

    assert any("revenue" in item.lower() for item in report["insights"])
    assert any("profit" in item.lower() for item in report["insights"])


def test_build_business_report_rejects_empty_dataframe():
    with pytest.raises(ValueError, match="No records"):
        build_business_report(pd.DataFrame())


def test_build_business_report_handles_missing_business_metrics():
    df = pd.DataFrame({
        "customer": ["A", "B", "C"],
        "remarks": ["Good", "Average", "Good"],
    })

    result = build_business_report(df)

    assert result["rows"] == 3
    assert result["total_revenue"] is None
    assert result["total_profit"] is None
    assert result["total_quantity"] is None

    assert result["revenue_available"] is False
    assert result["profit_available"] is False
    assert result["quantity_available"] is False

    assert result["insights"]
    assert result["recommendations"]


def test_build_business_report_handles_duplicate_order_ids():
    df = pd.DataFrame({
        "order_id": ["O001", "O001", "O002"],
        "revenue": [100, 150, 200],
    })

    result = build_business_report(df)

    assert result["total_orders"] == 2
    assert result["total_revenue"] == 450.0
    assert result["average_order_value"] == 225.0


def test_build_business_report_handles_zero_revenue():
    df = pd.DataFrame({
        "revenue": [0, 0],
        "profit": [10, -5],
    })

    result = build_business_report(df)

    assert result["total_revenue"] == 0.0
    assert result["total_profit"] == 5.0
    assert result["profit_margin"] is None


def test_build_business_report_handles_negative_profit_margin():
    df = pd.DataFrame({
        "revenue": [100, 200],
        "profit": [-20, -30],
    })

    result = build_business_report(df)

    assert result["profit_margin"] == -16.67
    assert any(
        "negative" in item.lower()
        for item in result["recommendations"]
    )


def test_generate_excel_report_returns_valid_workbook(report):
    excel_bytes = generate_excel_report(report)

    assert isinstance(excel_bytes, bytes)
    assert len(excel_bytes) > 0

    workbook = load_workbook(BytesIO(excel_bytes), read_only=True)

    expected_sheets = {
        "Executive Summary",
        "Regional Revenue",
        "Regional Profit",
        "Product Revenue",
        "Product Profit",
        "Product Quantity",
        "Revenue Trend",
        "Profit Trend",
        "Applied Filters",
    }

    assert set(workbook.sheetnames) == expected_sheets

    summary = workbook["Executive Summary"]

    assert summary["A1"].value == "INSIGHTAI - BUSINESS REPORT"
    assert summary["A4"].value == "Records Analyzed"
    assert summary["B4"].value == 4

    workbook.close()


def test_generate_excel_report_includes_regional_data(report):
    excel_bytes = generate_excel_report(report)

    workbook = load_workbook(BytesIO(excel_bytes), read_only=True)
    sheet = workbook["Regional Revenue"]

    rows = list(sheet.iter_rows(values_only=True))

    assert rows[0] == ("Region", "Value")
    assert ("East", 250.0) in rows
    assert ("West", 250.0) in rows

    workbook.close()


def test_generate_pdf_report_returns_valid_pdf(report):
    pdf_bytes = generate_pdf_report(report)

    assert isinstance(pdf_bytes, bytes)
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 500


def test_generate_pdf_report_handles_special_characters():
    df = pd.DataFrame({
        "region": ["Research & Development", "North <Zone>"],
        "product": ["A&B Laptop", "Tablet <Pro>"],
        "revenue": [100, 200],
        "profit": [20, 40],
    })

    report = build_business_report(
        df,
        filename="sales & products <2026>.xlsx",
    )

    pdf_bytes = generate_pdf_report(report)

    assert pdf_bytes.startswith(b"%PDF")
