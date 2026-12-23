import pandas as pd
import pytest

from app.api.assistant import analyze_question


@pytest.fixture
def sample_df():
    """A small business dataset for testing question routing and analysis."""
    return pd.DataFrame({
        "Order Date": [
            "2025-01-01",
            "2025-01-02",
            "2025-01-03",
            "2025-01-04",
        ],
        "Order ID": ["ORD001", "ORD002", "ORD003", "ORD004"],
        "Product": ["Laptop", "Laptop", "Mouse", "Keyboard"],
        "Region": ["East", "East", "West", "West"],
        "Total Revenue": [100.0, 200.0, 150.0, 50.0],
        "Profit": [20.0, 30.0, 25.0, 5.0],
        "Quantity": [1, 2, 3, 1],
    })


# =========================================================
# EMPTY DATASET
# =========================================================

def test_analyze_question_with_empty_dataframe():
    df = pd.DataFrame()

    result = analyze_question(df, "Show total revenue")

    assert result["answer"] == (
        "The uploaded dataset contains no records to analyze."
    )
    assert result["data"] == []
    assert result["insight"] is None
    assert result["rows_analyzed"] == 0


# =========================================================
# DATASET OVERVIEW
# =========================================================

def test_analyze_question_dataset_overview(sample_df):
    result = analyze_question(sample_df, "Give me a dataset overview")

    assert "4 rows" in result["answer"]
    assert "7 columns" in result["answer"]
    assert "2025-01-01" in result["answer"]
    assert "2025-01-04" in result["answer"]

    assert result["rows_analyzed"] == 4
    assert result["insight"] is None

    assert result["data"] == [
        {"metric": "Rows", "value": 4},
        {"metric": "Columns", "value": 7},
        {"metric": "Missing values", "value": 0},
        {"metric": "Duplicate rows", "value": 0},
    ]


def test_analyze_question_dataset_overview_with_missing_values():
    df = pd.DataFrame({
        "Product": ["Laptop", "Mouse", None],
        "Total Revenue": [100, None, 150],
    })

    result = analyze_question(df, "Give me a dataset overview")

    assert "3 rows" in result["answer"]
    assert "2 columns" in result["answer"]
    assert "2 missing values" in result["answer"]
    assert result["rows_analyzed"] == 3


# =========================================================
# AVAILABLE COLUMNS
# =========================================================

def test_analyze_question_available_columns(sample_df):
    result = analyze_question(sample_df, "List columns")

    assert "Order Date" in result["answer"]
    assert "Total Revenue" in result["answer"]
    assert "Product" in result["answer"]

    assert len(result["data"]) == 7
    assert result["rows_analyzed"] == 4
    assert result["insight"] is None


# =========================================================
# DATA QUALITY
# =========================================================

def test_analyze_question_data_quality_with_multiple_issues():
    df = pd.DataFrame({
        "Order Date": [
            "2025-01-01",
            "invalid-date",
            "2025-01-03",
            "2025-01-03",
        ],
        "Product": ["Laptop", "Mouse", "Keyboard", "Keyboard"],
        "Total Revenue": [100, None, "invalid-value", "invalid-value"],
        "Profit": [20, 10, 15, 15],
        "Quantity": [1, 2, 1, 1],
    })

    result = analyze_question(df, "Check the data quality")

    assert "Detected data-quality issues" in result["answer"]
    assert result["rows_analyzed"] == 4

    assert result["quality_summary"]["rows"] == 4
    assert result["quality_summary"]["columns"] == 5
    assert result["quality_summary"]["missing_values"] == 1
    assert result["quality_summary"]["duplicate_rows"] == 1
    assert result["quality_summary"]["issues_detected"] >= 3

    assert isinstance(result["data"], list)
    assert result["insight"] is not None


def test_analyze_question_data_quality_without_issues(sample_df):
    result = analyze_question(sample_df, "Check the data quality")

    assert "No missing values" in result["answer"]
    assert result["quality_summary"]["missing_values"] == 0
    assert result["quality_summary"]["duplicate_rows"] == 0
    assert result["quality_summary"]["issues_detected"] == 0
    assert result["rows_analyzed"] == 4


# =========================================================
# MISSING VALUES
# =========================================================

def test_analyze_question_missing_values():
    df = pd.DataFrame({
        "Product": ["Laptop", None, "Mouse", None],
        "Total Revenue": [100, 200, None, 400],
    })

    result = analyze_question(df, "Show missing values")

    assert "Missing values by column" in result["answer"]

    assert result["data"] == [
        {
            "column": "Product",
            "missing_values": 2,
            "missing_percentage": 50.0,
        },
        {
            "column": "Total Revenue",
            "missing_values": 1,
            "missing_percentage": 25.0,
        },
    ]

    assert "2 columns contain missing values." == result["insight"]
    assert result["rows_analyzed"] == 4


def test_analyze_question_missing_values_when_none_exist(sample_df):
    result = analyze_question(sample_df, "Show missing values")

    assert result["answer"] == (
        "No missing values were found in any column."
    )
    assert result["insight"] == (
        "All columns are complete according to the missing-value check."
    )
    assert result["rows_analyzed"] == 4


# =========================================================
# DUPLICATE ROWS
# =========================================================

def test_analyze_question_duplicate_rows():
    df = pd.DataFrame({
        "Product": ["Laptop", "Mouse", "Laptop"],
        "Total Revenue": [100, 200, 100],
    })

    result = analyze_question(df, "Show duplicate rows")

    assert "1 duplicate rows" in result["answer"]
    assert result["data"][0]["value"] == 1
    assert result["data"][0]["percentage"] == pytest.approx(33.33)
    assert result["insight"] == (
        "Review duplicate records before further analysis."
    )
    assert result["rows_analyzed"] == 3


def test_analyze_question_duplicate_rows_when_none_exist(sample_df):
    result = analyze_question(sample_df, "Show duplicate rows")

    assert "0 duplicate rows" in result["answer"]
    assert result["data"][0]["value"] == 0
    assert result["insight"] == "No duplicate rows were detected."


# =========================================================
# INVALID DATES
# =========================================================

def test_analyze_question_invalid_dates():
    df = pd.DataFrame({
        "Order Date": [
            "2025-01-01",
            "wrong-date",
            None,
            "2025-01-04",
        ],
        "Total Revenue": [100, 200, 300, 400],
    })

    result = analyze_question(df, "Show invalid dates")

    assert "Found 1 invalid date values" in result["answer"]
    assert "Missing values: 1" in result["answer"]

    assert result["data"][0]["invalid_dates"] == 1
    assert result["data"][0]["missing_dates"] == 1
    assert result["data"][0]["invalid_examples"] == ["wrong-date"]

    assert result["rows_analyzed"] == 4


def test_analyze_question_invalid_dates_without_date_column():
    df = pd.DataFrame({
        "Product": ["Laptop", "Mouse"],
        "Total Revenue": [100, 200],
    })

    result = analyze_question(df, "Show invalid dates")

    assert result["answer"] == "No recognized date column was found."
    assert result["data"] == []
    assert result["insight"] is None
    assert result["rows_analyzed"] == 2


# =========================================================
# NON-NUMERIC VALUES
# =========================================================

def test_analyze_question_non_numeric_values():
    df = pd.DataFrame({
        "Total Revenue": [100, "invalid", 300],
        "Profit": [20, "wrong", 40],
        "Quantity": [1, 2, "unknown"],
    })

    result = analyze_question(df, "Show non-numeric values")

    assert "3 non-numeric values" in result["answer"]
    assert len(result["data"]) == 3

    assert result["data"][0]["metric"] == "revenue"
    assert result["data"][0]["non_numeric_values"] == 1
    assert result["data"][0]["examples"] == ["invalid"]

    assert result["data"][1]["metric"] == "profit"
    assert result["data"][1]["non_numeric_values"] == 1

    assert result["data"][2]["metric"] == "quantity"
    assert result["data"][2]["non_numeric_values"] == 1

    assert result["rows_analyzed"] == 3


# =========================================================
# TOTAL ANALYSIS
# =========================================================

def test_analyze_question_average_profit(sample_df):
    result = analyze_question(sample_df, "What is the average profit?")

    assert result["answer"] == "Average profit is **20.00**."
    assert result["data"][0]["metric"] == "Average"
    assert result["data"][0]["value"] == 20.0
    assert result["data"][0]["column"] == "Profit"

def test_analyze_question_average_profit(sample_df):
    result = analyze_question(sample_df, "What is the average profit?")

    assert result["answer"] == "Average profit is **20.00**."
    assert result["data"][0]["metric"] == "Average"
    assert result["data"][0]["value"] == 20.0
    assert result["data"][0]["column"] == "Profit"


# =========================================================
# EXTREME VALUE ANALYSIS
# =========================================================

def test_analyze_question_highest_revenue_product(sample_df):
    result = analyze_question(
        sample_df,
        "Which product has the highest revenue?",
    )

    assert "highest total revenue" in result["answer"]
    assert "Laptop" in result["answer"]
    assert result["data"][0]["Product"] == "Laptop"
    assert result["data"][0]["Revenue"] == 300.0


# =========================================================
# GROUPED ANALYSIS
# =========================================================

def test_analyze_question_revenue_breakdown_by_region(sample_df):
    result = analyze_question(
        sample_df,
        "Show revenue breakdown by region",
    )

    assert "breakdown by region" in result["answer"]
    assert len(result["data"]) == 2

    assert result["data"][0]["Region"] == "East"
    assert result["data"][0]["Revenue"] == 300.0

    assert result["data"][1]["Region"] == "West"
    assert result["data"][1]["Revenue"] == 200.0

    assert result["rows_analyzed"] == 4


# =========================================================
# RECORD COUNT
# =========================================================

def test_analyze_question_record_count(sample_df):
    result = analyze_question(sample_df, "What is the record count?")

    assert result["answer"] == (
        "The dataset contains **4 records**."
    )
    assert result["data"] == [{"records": 4}]
    assert result["rows_analyzed"] == 4


# =========================================================
# FALLBACK RESPONSE
# =========================================================

def test_analyze_question_unknown_question(sample_df):
    result = analyze_question(
        sample_df,
        "Explain the meaning of the moon.",
    )

    assert "couldn't determine the exact analysis" in result["answer"]
    assert result["data"] == []
    assert result["insight"] is None
    assert result["rows_analyzed"] == 4