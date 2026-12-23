
import pandas as pd
import pytest

from app.api.assistant import (
    normalize_name,
    find_column,
    get_column_map,
    detect_unsupported_metric,
    find_requested_metric,
    requested_metrics,
    normalize_month_names,
    get_extreme,
    get_group_intent,
    get_metric_intent,
    missing_metric_column_response,
    missing_group_column_response,
    unsupported_metric_response,
)


# =========================================================
# COLUMN NAME NORMALIZATION
# =========================================================

@pytest.mark.parametrize(
    "value, expected",
    [
        ("Total Revenue", "totalrevenue"),
        ("Order-Date", "orderdate"),
        ("Discount %", "discount"),
        ("Product_Name", "productname"),
        ("CUSTOMER ID", "customerid"),
        ("Profit (Net)", "profitnet"),
    ],
)
def test_normalize_name(value, expected):
    assert normalize_name(value) == expected


# =========================================================
# COLUMN DETECTION
# =========================================================

def test_find_column_exact_match():
    df = pd.DataFrame({
        "Total Revenue": [100, 200],
        "Profit": [20, 40],
    })

    result = find_column(df, ["Total Revenue"])

    assert result == "Total Revenue"


def test_find_column_normalized_match():
    df = pd.DataFrame({
        "Total-Revenue": [100, 200],
    })

    result = find_column(df, ["Total Revenue"])

    assert result == "Total-Revenue"


def test_find_column_returns_none_when_not_found():
    df = pd.DataFrame({
        "Product": ["A", "B"],
    })

    result = find_column(df, ["Total Revenue", "Sales"])

    assert result is None


def test_find_column_respects_candidate_priority():
    df = pd.DataFrame({
        "Revenue": [100],
        "Sales": [200],
    })

    result = find_column(df, ["Sales", "Revenue"])

    assert result == "Sales"


def test_get_column_map():
    df = pd.DataFrame({
        "Order Date": ["2026-01-01"],
        "Product Name": ["Laptop"],
        "Category": ["Electronics"],
        "Sub-Category": ["Computers"],
        "Total Revenue": [50000],
        "Profit": [10000],
        "Quantity": [2],
        "Discount %": [5],
        "Customer Name": ["A"],
        "Region": ["West"],
    })

    result = get_column_map(df)

    assert result["date"] == "Order Date"
    assert result["product"] == "Product Name"
    assert result["category"] == "Category"
    assert result["subcategory"] == "Sub-Category"
    assert result["revenue"] == "Total Revenue"
    assert result["profit"] == "Profit"
    assert result["quantity"] == "Quantity"
    assert result["discount"] == "Discount %"
    assert result["customer"] == "Customer Name"
    assert result["region"] == "Region"


def test_get_column_map_with_missing_columns():
    df = pd.DataFrame({
        "Product": ["Laptop"],
        "Sales": [5000],
    })

    result = get_column_map(df)

    assert result["product"] == "Product"
    assert result["revenue"] == "Sales"
    assert result["profit"] is None
    assert result["date"] is None


# =========================================================
# UNSUPPORTED METRIC DETECTION
# =========================================================

@pytest.mark.parametrize(
    "question, expected",
    [
        ("Show employee salaries", "salary"),
        ("Calculate payroll", "wages"),
        ("Show product costs", "cost"),
        ("Calculate taxes", "tax"),
        ("Check inventory levels", "inventory"),
        ("Show shipping costs", "shipping cost"),
    ],
)
def test_detect_unsupported_metric(question, expected):
    assert detect_unsupported_metric(question) == expected


def test_detect_unsupported_metric_allows_discount():
    assert detect_unsupported_metric("Show total discounts") is None


def test_detect_unsupported_metric_returns_none_for_supported_metric():
    assert detect_unsupported_metric("Calculate total revenue") is None


# =========================================================
# REQUESTED METRIC DETECTION
# =========================================================

@pytest.fixture
def metric_columns():
    return {
        "revenue": "Total Revenue",
        "profit": "Profit",
        "quantity": "Quantity",
        "discount": "Discount %",
    }


@pytest.mark.parametrize(
    "question, expected_metric, expected_column",
    [
        ("Calculate revenue", "revenue", "Total Revenue"),
        ("Calculate profit", "profit", "Profit"),
        ("Show quantity sold", "quantity", "Quantity"),
        ("Show discount percentage", "discount percentage", "Discount %"),
    ],
)
def test_find_requested_metric(
    question,
    expected_metric,
    expected_column,
    metric_columns,
):
    metric, column = find_requested_metric(question, metric_columns)

    assert metric == expected_metric
    assert column == expected_column


def test_find_requested_metric_defaults_to_revenue(metric_columns):
    metric, column = find_requested_metric(
        "Show business performance",
        metric_columns,
    )

    assert metric == "revenue"
    assert column == "Total Revenue"


def test_find_requested_metric_when_no_supported_columns():
    columns = {
        "revenue": None,
        "profit": None,
        "quantity": None,
        "discount": None,
    }

    metric, column = find_requested_metric(
        "Show business performance",
        columns,
    )

    assert metric is None
    assert column is None


def test_requested_metrics_multiple_metrics(metric_columns):
    result = requested_metrics(
        "Compare revenue, profit and quantity",
        metric_columns,
    )

    assert result == [
        ("revenue", "Total Revenue"),
        ("profit", "Profit"),
        ("quantity", "Quantity"),
    ]


def test_requested_metrics_without_metric():
    result = requested_metrics(
        "Show business performance",
        {},
    )

    assert result == []


# =========================================================
# MONTH NAME NORMALIZATION
# =========================================================

@pytest.mark.parametrize(
    "question, expected",
    [
        ("Show sales in Jan", "Show sales in January"),
        ("Revenue in Feb 2025", "Revenue in February 2025"),
        ("Profit in Sept", "Profit in September"),
        ("Sales in Oct.", "Sales in October"),
        ("Revenue in des", "Revenue in December"),
        ("Profit in NOV", "Profit in November"),
    ],
)
def test_normalize_month_names(question, expected):
    assert normalize_month_names(question) == expected


def test_normalize_month_names_preserves_full_month():
    question = "Show revenue in January"

    assert normalize_month_names(question) == question


# =========================================================
# QUESTION INTENT DETECTION
# =========================================================

@pytest.mark.parametrize(
    "question, expected",
    [
        ("Which product has the lowest revenue?", "lowest"),
        ("Which region has the highest profit?", "highest"),
        ("Show the smallest category", "lowest"),
        ("Show the top products", "highest"),
    ],
)
def test_get_extreme(question, expected):
    assert get_extreme(question) == expected


@pytest.mark.parametrize(
    "question, expected",
    [
        ("Which product has the highest revenue?", "product"),
        ("Show sales by category", "category"),
        ("Compare sub-category performance", "sub-category"),
        ("Which region has the highest profit?", "region"),
        ("Show customer revenue", "customer"),
    ],
)
def test_get_group_intent(question, expected):
    assert get_group_intent(question) == expected


def test_get_group_intent_defaults_to_product():
    assert get_group_intent("Show overall performance") == "product"


@pytest.mark.parametrize(
    "question, expected",
    [
        ("Calculate total revenue", "revenue"),
        ("Show profit by region", "profit"),
        ("Compare quantity sold", "quantity"),
    ],
)
def test_get_metric_intent(question, expected):
    assert get_metric_intent(question) == expected


def test_get_metric_intent_defaults_to_revenue():
    assert get_metric_intent("Show business performance") == "revenue"


# =========================================================
# RESPONSE HELPER FUNCTIONS
# =========================================================

def test_missing_metric_column_response():
    result = missing_metric_column_response("revenue")

    assert "revenue" in result["answer"]
    assert result["data"] == []
    assert result["insight"] is None


def test_missing_group_column_response():
    result = missing_group_column_response("region")

    assert "region" in result["answer"]
    assert result["data"] == []
    assert result["insight"] is None


def test_missing_subcategory_column_response():
    result = missing_group_column_response("sub-category")

    assert "Sub-Category" in result["answer"]
    assert result["data"] == []
    assert result["insight"] is None


def test_unsupported_metric_response():
    result = unsupported_metric_response("salary")

    assert "salary" in result["answer"]
    assert "not currently supported" in result["answer"]
    assert result["data"] == []
    assert result["insight"] is None
