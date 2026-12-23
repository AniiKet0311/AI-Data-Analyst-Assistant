
from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd


# =========================================================
# SUPPORTED BUSINESS METRICS
# =========================================================

METRIC_CANDIDATES = {
    "revenue": [
        "Total Revenue",
        "Revenue",
        "Sales",
        "Sales Amount",
        "Total Sales",
        "Amount",
        "Net Sales",
    ],
    "profit": [
        "Profit",
        "Net Profit",
        "Total Profit",
        "Profit Amount",
        "Gross Profit",
    ],
    "quantity": [
        "Quantity",
        "Units Sold",
        "Units",
        "Qty",
    ],
}


# =========================================================
# COLUMN UTILITIES
# =========================================================

def normalize_column(value: Any) -> str:
    """Normalize column names for case- and format-insensitive matching."""
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def find_metric_column(
    df: pd.DataFrame,
    metric: str,
) -> str | None:
    """Find the dataset column corresponding to a supported metric."""
    normalized_columns = {
        normalize_column(column): str(column)
        for column in df.columns
    }

    for candidate in METRIC_CANDIDATES[metric]:
        normalized_candidate = normalize_column(candidate)

        if normalized_candidate in normalized_columns:
            return normalized_columns[normalized_candidate]

    return None


def to_numeric(series: pd.Series) -> pd.Series:
    """
    Convert business metric values to numeric values.

    Handles common formatting such as commas, currency symbols,
    percentages, and surrounding whitespace.
    Non-numeric and non-finite values become NaN.
    """
    cleaned = (
        series.astype("string")
        .str.replace(",", "", regex=False)
        .str.replace("$", "", regex=False)
        .str.replace("₹", "", regex=False)
        .str.replace("%", "", regex=False)
        .str.strip()
    )

    numeric = pd.to_numeric(cleaned, errors="coerce")

    # Exclude infinity and negative infinity from statistical calculations.
    return numeric.where(np.isfinite(numeric), np.nan)


def make_json_safe(value: Any) -> Any:
    """Convert common Pandas and NumPy values into JSON-safe values."""
    if value is None or value is pd.NA or value is pd.NaT:
        return None

    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()

    if isinstance(value, np.datetime64):
        timestamp = pd.Timestamp(value)
        return None if pd.isna(timestamp) else timestamp.isoformat()

    if isinstance(value, (np.bool_, bool)):
        return bool(value)

    if isinstance(value, (np.integer, int)):
        return int(value)

    if isinstance(value, (np.floating, float)):
        numeric_value = float(value)
        return numeric_value if np.isfinite(numeric_value) else None

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    if isinstance(value, str):
        return value

    return str(value)


# =========================================================
# ANOMALY DETECTION
# =========================================================

def detect_anomalies(
    df: pd.DataFrame,
    metric: str = "revenue",
    multiplier: float = 1.5,
    limit: int = 100,
) -> dict[str, Any]:
    """
    Detect potential low and high business metric anomalies using IQR.

    Lower bound = Q1 - multiplier * IQR
    Upper bound = Q3 + multiplier * IQR

    Flagged values are candidates for investigation, not confirmed errors.
    Row numbers are zero-based DataFrame positions.
    """

    # -----------------------------------------------------
    # 1. VALIDATE INPUT
    # -----------------------------------------------------

    if not isinstance(metric, str):
        raise ValueError(
            "Unsupported metric. Choose revenue, profit, or quantity."
        )

    metric = metric.lower().strip()

    if metric not in METRIC_CANDIDATES:
        raise ValueError(
            "Unsupported metric. Choose revenue, profit, or quantity."
        )

    if not isinstance(df, pd.DataFrame):
        raise ValueError("The supplied dataset must be a Pandas DataFrame.")

    if df.empty:
        raise ValueError("The uploaded dataset is empty.")

    if (
        isinstance(multiplier, bool)
        or not isinstance(multiplier, (int, float, np.integer, np.floating))
        or not np.isfinite(multiplier)
        or not 0.5 <= multiplier <= 3.0
    ):
        raise ValueError("Multiplier must be between 0.5 and 3.0.")

    if not isinstance(limit, (int, np.integer)) or isinstance(limit, bool):
        raise ValueError("Limit must be an integer between 1 and 500.")

    if not 1 <= limit <= 500:
        raise ValueError("Limit must be between 1 and 500.")

    # -----------------------------------------------------
    # 2. FIND THE METRIC COLUMN
    # -----------------------------------------------------

    column = find_metric_column(df, metric)

    if column is None:
        expected_columns = ", ".join(METRIC_CANDIDATES[metric])

        raise ValueError(
            f"No recognized {metric} column was found. "
            f"Expected one of: {expected_columns}."
        )

    # -----------------------------------------------------
    # 3. CONVERT VALUES TO NUMERIC
    # -----------------------------------------------------

    numeric_values = to_numeric(df[column])

    valid_mask = numeric_values.notna()
    valid_values = numeric_values.loc[valid_mask]

    valid_count = int(valid_mask.sum())
    invalid_count = int((~valid_mask).sum())

    if valid_count < 4:
        raise ValueError(
            f"At least 4 valid numeric values are required to detect "
            f"{metric} anomalies. Found {valid_count}."
        )

    # -----------------------------------------------------
    # 4. CALCULATE IQR BOUNDS
    # -----------------------------------------------------

    q1 = float(valid_values.quantile(0.25))
    q3 = float(valid_values.quantile(0.75))
    iqr = q3 - q1

    lower_bound = q1 - multiplier * iqr
    upper_bound = q3 + multiplier * iqr

    # -----------------------------------------------------
    # 5. IDENTIFY LOW AND HIGH ANOMALIES
    # -----------------------------------------------------

    low_mask = valid_mask & (numeric_values < lower_bound)
    high_mask = valid_mask & (numeric_values > upper_bound)

    anomaly_mask = low_mask | high_mask

    anomaly_positions = np.flatnonzero(anomaly_mask.to_numpy())

    total_anomalies = int(len(anomaly_positions))
    low_count = int(low_mask.sum())
    high_count = int(high_mask.sum())

    # -----------------------------------------------------
    # 6. BUILD ANOMALY RECORDS
    # -----------------------------------------------------

    selected_positions = anomaly_positions[:limit]
    records: list[dict[str, Any]] = []

    for position in selected_positions:
        original_row = df.iloc[position]

        row_data = {
            str(key): make_json_safe(value)
            for key, value in original_row.items()
        }

        value = float(numeric_values.iloc[position])

        records.append({
            "row_number": int(position),
            "metric": metric,
            "column": column,
            "value": value,
            "type": "low" if value < lower_bound else "high",
            "row_data": row_data,
        })

    # -----------------------------------------------------
    # 7. CALCULATE SUMMARY STATISTICS
    # -----------------------------------------------------

    anomaly_percentage = (
        total_anomalies / valid_count * 100
        if valid_count > 0
        else 0.0
    )

    summary = {
        "total_rows": int(len(df)),
        "valid_numeric_values": valid_count,
        "invalid_or_missing_values": invalid_count,
        "anomalies_detected": total_anomalies,
        "low_anomalies": low_count,
        "high_anomalies": high_count,
        "anomaly_percentage": round(anomaly_percentage, 2),
        "q1": q1,
        "q3": q3,
        "iqr": float(iqr),
        "lower_bound": float(lower_bound),
        "upper_bound": float(upper_bound),
    }

    # -----------------------------------------------------
    # 8. GENERATE BUSINESS INSIGHT
    # -----------------------------------------------------

    insight = (
        f"Detected {total_anomalies} potential {metric} anomalies "
        f"among {valid_count} valid numeric values. "
        f"{low_count} value(s) fall below the lower bound and "
        f"{high_count} value(s) exceed the upper bound. "
        "Review the flagged records to determine whether they reflect "
        "data errors, unusual transactions, or legitimate business activity."
    )

    # -----------------------------------------------------
    # 9. RETURN API RESPONSE
    # -----------------------------------------------------

    return {
        "metric": metric,
        "column": column,
        "method": "IQR",
        "multiplier": float(multiplier),
        "summary": summary,
        "anomalies": records,
        "returned_count": len(records),
        "truncated": total_anomalies > len(records),
        "insight": insight,
    }
