
import pandas as pd
import pytest

from app.api.assistant import (
    answer_average_per_order,
    answer_average_profit_margin_per_order,
    answer_profit_margin,
    numeric_series,
    prepare_date_series,
)


@pytest.fixture
def sample_columns():
    return {
        "revenue": "Total Revenue",
        "profit": "Profit",
    }


@pytest.fixture
def sample_df():
    """Small dataset containing valid, invalid, and missing records."""
    return pd.DataFrame({
        "Order ID": ["A", "A", "B", "Z", "R", "P", None],
        "Total Revenue": [
            100, 50, 100, 0, "invalid", 100, 100
        ],
        "Profit": [
            20, 10, 50, 5, 10, "invalid", 20
        ],
    })


# =========================================================
# 1. AVERAGE REVENUE PER ORDER
# =========================================================

def test_average_revenue_per_order(sample_columns):
    df = pd.DataFrame({
        "Order ID": ["A", "A", "B", "C", None, " "],
        "Total Revenue": [100, 50, 200, 0, 80, 90],
        "Profit": [20, 10, 40, 0, 16, 18],
    })

    result = answer_average_per_order(
        df,
        "Calculate average revenue per order.",
        sample_columns,
    )

    assert result is not None
    assert result["data"][0]["metric"] == "Average revenue per order"
    assert result["data"][0]["value"] == 116.67
    assert result["data"][0]["order_count"] == 3
    assert result["data"][0]["valid_records"] == 4
    assert result["data"][0]["excluded_records"] == 2
    assert result["data"][0]["missing_order_id_records"] == 2


# =========================================================
# 2. AVERAGE PROFIT PER ORDER
# =========================================================

def test_average_profit_per_order(sample_columns):
    df = pd.DataFrame({
        "Order ID": ["A", "A", "B", "C", "D", None],
        "Total Revenue": [100, 50, 200, 0, 40, 80],
        "Profit": [20, 10, 40, 0, 8, 16],
    })

    result = answer_average_per_order(
        df,
        "Calculate average profit per order.",
        sample_columns,
    )

    assert result is not None
    assert result["data"][0]["metric"] == "Average profit per order"
    assert result["data"][0]["value"] == 19.5
    assert result["data"][0]["order_count"] == 4
    assert result["data"][0]["valid_records"] == 5
    assert result["data"][0]["excluded_records"] == 1


# =========================================================
# 3. AVERAGE PROFIT MARGIN PER ORDER
# =========================================================

def test_average_profit_margin_per_order(sample_df, sample_columns):
    result = answer_average_profit_margin_per_order(
        sample_df,
        "Calculate average profit margin per order.",
        sample_columns,
    )

    assert result is not None

    data = result["data"][0]

    # Order A: 30 / 150 * 100 = 20%
    # Order B: 50 / 100 * 100 = 50%
    # Order Z has zero revenue and is excluded.
    # Average = (20 + 50) / 2 = 35%
    assert data["value"] == 35.0
    assert data["order_count"] == 2
    assert data["total_rows"] == 7
    assert data["valid_records"] == 4
    assert data["excluded_records"] == 3
    assert data["missing_order_id_records"] == 1
    assert data["invalid_revenue_records"] == 1
    assert data["invalid_profit_records"] == 1
    assert data["orders_excluded_zero_revenue"] == 1


# =========================================================
# 4. OVERALL PROFIT MARGIN
# =========================================================

def test_overall_profit_margin(sample_df, sample_columns):
    result = answer_profit_margin(
        sample_df,
        "Calculate overall profit margin.",
        sample_columns,
    )

    assert result is not None

    data = result["data"]

    # Valid paired records include the row with missing Order ID.
    # Total revenue = 350; total profit = 105.
    # Overall margin = 105 / 350 * 100 = 30%.
    assert data[0]["value"] == 350.0
    assert data[1]["value"] == 105.0
    assert data[2]["value"] == 30.0

    quality = data[3]

    assert quality["total_rows"] == 7
    assert quality["valid_revenue_records"] == 6
    assert quality["valid_profit_records"] == 6
    assert quality["valid_paired_records"] == 5
    assert quality["excluded_records"] == 2
    assert quality["invalid_revenue_records"] == 1
    assert quality["invalid_profit_records"] == 1


# =========================================================
# 5. ZERO REVENUE EDGE CASES
# =========================================================

def test_average_order_margin_when_all_orders_have_zero_revenue(
    sample_columns,
):
    df = pd.DataFrame({
        "Order ID": ["A", "B"],
        "Total Revenue": [0, 0],
        "Profit": [10, 20],
    })

    result = answer_average_profit_margin_per_order(
        df,
        "Calculate average profit margin per order.",
        sample_columns,
    )

    assert result is not None
    assert result["data"][0]["order_count"] == 0
    assert result["data"][0]["orders_excluded_zero_revenue"] == 2
    assert "zero total revenue" in result["answer"].lower()


def test_overall_margin_when_total_revenue_is_zero(sample_columns):
    df = pd.DataFrame({
        "Total Revenue": [0, 0],
        "Profit": [10, 20],
    })

    result = answer_profit_margin(
        df,
        "Calculate overall profit margin.",
        sample_columns,
    )

    assert result is not None
    assert "total revenue" in result["answer"].lower()
    assert "zero" in result["answer"].lower()


# =========================================================
# 6. MISSING REQUIRED COLUMNS
# =========================================================

def test_average_per_order_without_order_id(sample_columns):
    df = pd.DataFrame({
        "Total Revenue": [100, 200],
        "Profit": [20, 40],
    })

    result = answer_average_per_order(
        df,
        "Calculate average revenue per order.",
        sample_columns,
    )

    assert result is not None
    assert result["data"] == []
    assert "order id" in result["answer"].lower()


def test_average_order_margin_without_revenue_column():
    df = pd.DataFrame({
        "Order ID": ["A", "B"],
        "Profit": [20, 40],
    })

    columns = {
        "revenue": None,
        "profit": "Profit",
    }

    result = answer_average_profit_margin_per_order(
        df,
        "Calculate average profit margin per order.",
        columns,
    )

    assert result is not None
    assert result["data"] == []
    assert "revenue" in result["answer"].lower()


# =========================================================
# 7. QUESTION DETECTION
# =========================================================

def test_unrelated_question_returns_none(sample_df, sample_columns):
    result = answer_average_profit_margin_per_order(
        sample_df,
        "Show me the top products.",
        sample_columns,
    )

    assert result is None


# =========================================================
# 8. ADDITIONAL DATA-QUALITY EDGE CASES
# =========================================================

def test_overall_margin_with_no_valid_revenue_profit_pairs(
    sample_columns,
):
    df = pd.DataFrame({
        "Total Revenue": ["invalid", 100],
        "Profit": [50, "invalid"],
    })

    result = answer_profit_margin(
        df,
        "Calculate overall profit margin.",
        sample_columns,
    )

    assert result is not None
    assert len(result["data"]) == 1

    quality = result["data"][0]

    assert quality["total_rows"] == 2
    assert quality["valid_revenue_records"] == 1
    assert quality["valid_profit_records"] == 1
    assert quality["valid_paired_records"] == 0
    assert quality["excluded_records"] == 2
    assert quality["invalid_revenue_records"] == 1
    assert quality["invalid_profit_records"] == 1

    assert "no valid" in result["answer"].lower()
def test_average_order_margin_without_order_id(sample_columns):
    df = pd.DataFrame({
        "Total Revenue": [100, 200],
        "Profit": [20, 40],
    })

    result = answer_average_profit_margin_per_order(
        df,
        "Calculate average profit margin per order.",
        sample_columns,
    )

    assert result is not None
    assert result["data"] == []
    assert "order id" in result["answer"].lower()


def test_average_order_margin_without_profit_column():
    df = pd.DataFrame({
        "Order ID": ["A", "B"],
        "Total Revenue": [100, 200],
    })

    columns = {
        "revenue": "Total Revenue",
        "profit": None,
    }

    result = answer_average_profit_margin_per_order(
        df,
        "Calculate average profit margin per order.",
        columns,
    )

    assert result is not None
    assert result["data"] == []
    assert "profit" in result["answer"].lower()


def test_average_revenue_per_order_with_currency_formatted_values(
    sample_columns,
):
    df = pd.DataFrame({
        "Order ID": ["A", "B"],
        "Total Revenue": ["₹1,250.50", "₹500.00"],
        "Profit": [200, 100],
    })

    result = answer_average_per_order(
        df,
        "Calculate average revenue per order.",
        sample_columns,
    )

    assert result is not None

    data = result["data"][0]

    # (1250.50 + 500.00) / 2 = 875.25
    assert data["value"] == 875.25
    assert data["order_count"] == 2
    assert data["valid_records"] == 2
    assert data["excluded_records"] == 0

# =========================================================
# 8. MULTIPLE ROWS BELONGING TO THE SAME ORDER
# =========================================================

def test_average_order_margin_with_multiple_rows_per_order(
    sample_columns,
):
    df = pd.DataFrame({
        "Order ID": ["A", "A", "B"],
        "Total Revenue": [100, 300, 200],
        "Profit": [10, 90, 100],
    })

    result = answer_average_profit_margin_per_order(
        df,
        "Calculate average profit margin per order.",
        sample_columns,
    )

    assert result is not None

    data = result["data"][0]

    # Order A:
    # Total revenue = 100 + 300 = 400
    # Total profit = 10 + 90 = 100
    # Margin = 25%

    # Order B:
    # Margin = 100 / 200 * 100 = 50%

    # Average order margin = (25 + 50) / 2 = 37.5%

    assert data["value"] == 37.5
    assert data["order_count"] == 2
    assert data["total_rows"] == 3
    assert data["valid_records"] == 3
    assert data["excluded_records"] == 0

# =========================================================
# 9. NUMERIC CONVERSION
# =========================================================

def test_numeric_series_currency_and_invalid_values():
    values = pd.Series([
        "1,250.50",
        "₹500",
        "8.5%",
        "(250.50)",
        "invalid",
    ])

    result = numeric_series(values)

    assert result.iloc[0] == 1250.50
    assert result.iloc[1] == 500.00
    assert result.iloc[2] == 8.5
    assert result.iloc[3] == -250.50
    assert pd.isna(result.iloc[4])


# =========================================================
# 10. DATE SERIES PREPARATION
# =========================================================

def test_prepare_date_series_with_valid_dates():
    df = pd.DataFrame({
        "Order Date": [
            "2024-01-01",
            "2024-01-02",
            "2024-01-03",
        ]
    })

    result = prepare_date_series(df, "Order Date")

    assert result is not None
    assert len(result) == 3
    assert result.notna().all()
    assert str(result.iloc[0].date()) == "2024-01-01"


def test_prepare_date_series_with_invalid_dates():
    df = pd.DataFrame({
        "Order Date": [
            "2024-01-01",
            "invalid",
            "2024-01-03",
        ]
    })

    result = prepare_date_series(df, "Order Date")

    assert result is not None
    assert len(result) == 3
    assert result.notna().sum() == 2
    assert pd.isna(result.iloc[1])


def test_prepare_date_series_without_valid_dates():
    df = pd.DataFrame({
        "Order Date": [None, None, None]
    })

    result = prepare_date_series(df, "Order Date")

    assert result is None



