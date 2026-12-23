
import numpy as np
import pandas as pd
import pytest

from app.services.anomaly import (
    detect_anomalies,
    find_metric_column,
    normalize_column,
    to_numeric,
)


# =========================================================
# TEST DATA
# =========================================================

@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "Total Revenue": [100, 200, 150, 50],
        "Profit": [20, 30, 25, 5],
        "Quantity": [1, 2, 3, 1],
    })


@pytest.fixture
def anomaly_df():
    return pd.DataFrame({
        "Total Revenue": [-100, 10, 11, 12, 13, 14, 100],
        "Product": [
            "A", "B", "C", "D", "E", "F", "G"
        ],
    })


# =========================================================
# 1. COLUMN NORMALIZATION AND DETECTION
# =========================================================

def test_normalize_column():
    assert normalize_column("Total Revenue") == "totalrevenue"
    assert normalize_column("NET_PROFIT") == "netprofit"
    assert normalize_column("Units-Sold") == "unitssold"


@pytest.mark.parametrize(
    "metric,column",
    [
        ("revenue", "Total Revenue"),
        ("profit", "Net Profit"),
        ("quantity", "Qty"),
    ],
)
def test_find_metric_column(metric, column):
    df = pd.DataFrame({column: [10, 20, 30, 40]})

    assert find_metric_column(df, metric) == column


def test_find_metric_column_when_missing():
    df = pd.DataFrame({"Product": ["A", "B"]})

    assert find_metric_column(df, "revenue") is None


# =========================================================
# 2. NUMERIC CONVERSION
# =========================================================

def test_to_numeric_with_formatted_values():
    values = pd.Series([
        "1,250.50",
        "₹500",
        "$200",
        "8.5%",
        "invalid",
        None,
    ])

    result = to_numeric(values)

    assert result.iloc[0] == 1250.50
    assert result.iloc[1] == 500.0
    assert result.iloc[2] == 200.0
    assert result.iloc[3] == 8.5
    assert pd.isna(result.iloc[4])
    assert pd.isna(result.iloc[5])


def test_to_numeric_excludes_infinite_values():
    values = pd.Series([10, np.inf, -np.inf, 20])

    result = to_numeric(values)

    assert result.iloc[0] == 10
    assert pd.isna(result.iloc[1])
    assert pd.isna(result.iloc[2])
    assert result.iloc[3] == 20


# =========================================================
# 3. BASIC ANOMALY DETECTION
# =========================================================

def test_detect_anomalies_returns_expected_structure(sample_df):
    result = detect_anomalies(sample_df)

    assert result["metric"] == "revenue"
    assert result["column"] == "Total Revenue"
    assert result["method"] == "IQR"
    assert result["multiplier"] == 1.5

    assert "summary" in result
    assert "anomalies" in result
    assert "insight" in result

    assert result["summary"]["total_rows"] == 4
    assert result["summary"]["valid_numeric_values"] == 4
    assert result["summary"]["anomalies_detected"] == 0


def test_detects_low_and_high_anomalies(anomaly_df):
    result = detect_anomalies(anomaly_df)

    summary = result["summary"]

    assert summary["anomalies_detected"] == 2
    assert summary["low_anomalies"] == 1
    assert summary["high_anomalies"] == 1
    assert summary["anomaly_percentage"] == 28.57

    assert result["anomalies"][0]["value"] == -100.0
    assert result["anomalies"][0]["type"] == "low"

    assert result["anomalies"][1]["value"] == 100.0
    assert result["anomalies"][1]["type"] == "high"


def test_iqr_bounds_are_calculated_correctly(anomaly_df):
    result = detect_anomalies(anomaly_df)

    summary = result["summary"]

    assert summary["q1"] == 10.5
    assert summary["q3"] == 13.5
    assert summary["iqr"] == 3.0
    assert summary["lower_bound"] == 6.0
    assert summary["upper_bound"] == 18.0


# =========================================================
# 4. METRIC SELECTION
# =========================================================

@pytest.mark.parametrize(
    "metric,column",
    [
        ("revenue", "Total Revenue"),
        ("profit", "Profit"),
        ("quantity", "Quantity"),
    ],
)
def test_detect_anomalies_for_supported_metrics(
    sample_df,
    metric,
    column,
):
    result = detect_anomalies(sample_df, metric=metric)

    assert result["metric"] == metric
    assert result["column"] == column


def test_detect_anomalies_with_currency_values():
    df = pd.DataFrame({
        "Revenue": [
            "₹10,000",
            "₹11,000",
            "₹12,000",
            "₹13,000",
            "₹100,000",
        ]
    })

    result = detect_anomalies(df)

    assert result["column"] == "Revenue"
    assert result["summary"]["valid_numeric_values"] == 5
    assert result["summary"]["anomalies_detected"] == 1


# =========================================================
# 5. DATA QUALITY
# =========================================================

def test_detect_anomalies_with_invalid_and_missing_values():
    df = pd.DataFrame({
        "Revenue": [
            10,
            12,
            14,
            16,
            "invalid",
            None,
            np.inf,
        ]
    })

    result = detect_anomalies(df)

    summary = result["summary"]

    assert summary["total_rows"] == 7
    assert summary["valid_numeric_values"] == 4
    assert summary["invalid_or_missing_values"] == 3


def test_anomaly_records_preserve_original_row_data():
    df = pd.DataFrame({
        "Revenue": [10, 11, 12, 13, 14, 100],
        "Product": ["A", "B", "C", "D", "E", "F"],
    })

    result = detect_anomalies(df)

    high_anomaly = next(
        item for item in result["anomalies"]
        if item["type"] == "high"
    )

    assert high_anomaly["row_number"] == 5
    assert high_anomaly["row_data"]["Product"] == "F"
    assert high_anomaly["row_data"]["Revenue"] == 100


# =========================================================
# 6. LIMIT AND SENSITIVITY
# =========================================================

def test_anomaly_record_limit():
    df = pd.DataFrame({
        "Revenue": [-100, -90, 10, 11, 12, 13, 14, 100, 110]
    })

    result = detect_anomalies(df, limit=1)

    assert result["summary"]["anomalies_detected"] >= 2
    assert result["returned_count"] == 1
    assert result["truncated"] is True


def test_anomaly_sensitivity_multiplier():
    df = pd.DataFrame({
        "Revenue": [10, 11, 12, 13, 14, 20, 30]
    })

    normal = detect_anomalies(df, multiplier=1.5)
    sensitive = detect_anomalies(df, multiplier=0.5)

    assert (
        sensitive["summary"]["anomalies_detected"]
        >= normal["summary"]["anomalies_detected"]
    )


def test_zero_iqr_detects_outlier():
    df = pd.DataFrame({
        "Revenue": [10, 10, 10, 10, 100]
    })

    result = detect_anomalies(df)

    assert result["summary"]["iqr"] == 0
    assert result["summary"]["anomalies_detected"] == 1
    assert result["anomalies"][0]["value"] == 100


def test_identical_values_produce_no_anomalies():
    df = pd.DataFrame({
        "Revenue": [10, 10, 10, 10, 10]
    })

    result = detect_anomalies(df)

    assert result["summary"]["anomalies_detected"] == 0
    assert result["returned_count"] == 0
    assert result["truncated"] is False


# =========================================================
# 7. INPUT VALIDATION
# =========================================================

def test_rejects_unsupported_metric(sample_df):
    with pytest.raises(ValueError, match="Unsupported metric"):
        detect_anomalies(sample_df, metric="discount")


def test_rejects_non_string_metric(sample_df):
    with pytest.raises(ValueError, match="Unsupported metric"):
        detect_anomalies(sample_df, metric=123)


def test_rejects_missing_metric_column():
    df = pd.DataFrame({
        "Product": ["A", "B", "C", "D"]
    })

    with pytest.raises(ValueError, match="No recognized revenue column"):
        detect_anomalies(df)


def test_rejects_insufficient_numeric_values():
    df = pd.DataFrame({
        "Revenue": [10, 20, "invalid", None]
    })

    with pytest.raises(ValueError, match="At least 4 valid numeric values"):
        detect_anomalies(df)


def test_rejects_empty_dataframe():
    with pytest.raises(ValueError, match="empty"):
        detect_anomalies(pd.DataFrame())


def test_rejects_invalid_multiplier(sample_df):
    for multiplier in [0.4, 3.1, np.inf, np.nan, True]:
        with pytest.raises(ValueError, match="Multiplier"):
            detect_anomalies(sample_df, multiplier=multiplier)


def test_rejects_invalid_limit(sample_df):
    for limit in [0, 501, 1.5, True]:
        with pytest.raises(ValueError, match="Limit"):
            detect_anomalies(sample_df, limit=limit)


# =========================================================
# 8. BUSINESS INSIGHT
# =========================================================

def test_business_insight_mentions_detected_anomalies(anomaly_df):
    result = detect_anomalies(anomaly_df)

    assert "2 potential revenue anomalies" in result["insight"]
    assert "below the lower bound" in result["insight"]
    assert "exceed the upper bound" in result["insight"]
    assert "Review the flagged records" in result["insight"]

