from datetime import timedelta
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
import app.api.datasets as datasets
router = APIRouter(prefix="/api/forecasting", tags=["Forecasting"])
DATE_CANDIDATES = {
    "date", "orderdate", "salesdate", "transactiondate",
    "timestamp", "datetime", "createdat", "invoicedate",
    "reportdate", "day",
}
REVENUE_CANDIDATES = {
    "revenue", "sales", "salesamount", "totalrevenue", "totalamount",
    "amount",
}
QUANTITY_CANDIDATES = {
    "quantity", "qty", "units", "unitsold", "quantitysold",
}
PRICE_CANDIDATES = {
    "unitprice", "price", "unitcost", "sellingprice",
}
METRIC_PRIORITY = [
    "totalkwh", "energyconsumption", "energyused", "consumption",
    "usage", "estimatedcost", "estcost", "revenue", "sales",
    "profit", "amount", "cost", "salary", "total", "average", "peak",
]


# ---------------------------------------------------------


# GENERAL HELPERS


# ---------------------------------------------------------


def normalize_column(name: str) -> str:
    return "".join(
        character.lower()
        for character in str(name)
        if character.isalnum()
    )


def find_matching_column(df: pd.DataFrame, candidates: set[str]):
    for column in df.columns:
        if normalize_column(column) in candidates:
            return column
    return None


def to_numeric_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = (
        series.astype("string")
        .str.strip()
        .str.replace(",", "", regex=False)
        .str.replace("$", "", regex=False)
        .str.replace("₹", "", regex=False)
        .str.replace("€", "", regex=False)
        .str.replace("£", "", regex=False)
        .str.replace("%", "", regex=False)
        .str.replace(r"^\((.*)\)$", r"-\1", regex=True)
    )
    return pd.to_numeric(cleaned, errors="coerce")


# ---------------------------------------------------------


# DATE DETECTION


# ---------------------------------------------------------


def parse_date_series(series: pd.Series) -> pd.Series:
    """Parse mixed date formats consistently without pandas inference warnings."""
    return pd.to_datetime(series, format="mixed", errors="coerce")


def find_date_column(df: pd.DataFrame):
    column = find_matching_column(df, DATE_CANDIDATES)
    if column is not None:
        parsed = parse_date_series(df[column])
        if parsed.notna().mean() >= 0.7:
            return column, parsed
    for column in df.columns:
        if pd.api.types.is_numeric_dtype(df[column]):
            continue
        parsed = parse_date_series(df[column])
        if parsed.notna().mean() >= 0.8:
            return column, parsed
    return None, None


def get_available_date_columns(df: pd.DataFrame):
    result = []
    for column in df.columns:
        if normalize_column(column) in DATE_CANDIDATES:
            parsed = parse_date_series(df[column])
            if parsed.notna().mean() >= 0.7:
                result.append(str(column))
            continue
        if pd.api.types.is_numeric_dtype(df[column]):
            continue
        parsed = parse_date_series(df[column])
        if parsed.notna().mean() >= 0.8:
            result.append(str(column))
    return result


# ---------------------------------------------------------


# NUMERIC METRIC DETECTION


# ---------------------------------------------------------


def get_numeric_columns(df: pd.DataFrame, date_column: str):
    result = []
    identifier_names = {
        "id", "orderid", "customerid", "employeeid", "phone",
        "phonenumber", "zipcode", "postalcode", "rowid", "productid",
    }
    for column in df.columns:
        if column == date_column:
            continue
        normalized = normalize_column(column)
        if (
            normalized in identifier_names
            or normalized.endswith("identifier")
        ):
            continue
        numeric = to_numeric_series(df[column])
        if numeric.notna().sum() >= 3:
            result.append(str(column))
    return result


def get_metric_series(
    df: pd.DataFrame,
    metric_column: str | None,
    date_column: str,
):
    if metric_column:
        if metric_column not in df.columns:
            raise HTTPException(
                status_code=400,
                detail=f"Metric column '{metric_column}' was not found.",
            )
        if metric_column == date_column:
            raise HTTPException(
                status_code=400,
                detail="The date column cannot also be the forecast metric.",
            )
        values = to_numeric_series(df[metric_column])
        if values.notna().sum() < 3:
            raise HTTPException(
                status_code=400,
                detail=f"'{metric_column}' must contain at least 3 valid numeric values.",
            )
        return values, str(metric_column), f"Selected metric column: {metric_column}"
    revenue_column = find_matching_column(df, REVENUE_CANDIDATES)
    if revenue_column is not None:
        values = to_numeric_series(df[revenue_column])
        if values.notna().sum() >= 3:
            return values, str(revenue_column), f"Used revenue column: {revenue_column}"
    quantity_column = find_matching_column(df, QUANTITY_CANDIDATES)
    price_column = find_matching_column(df, PRICE_CANDIDATES)
    if quantity_column is not None and price_column is not None:
        values = (
            to_numeric_series(df[quantity_column])
            * to_numeric_series(df[price_column])
        )
        if values.notna().sum() >= 3:
            return (
                values,
                "Calculated Revenue",
                f"Calculated revenue using {quantity_column} × {price_column}",
            )
    numeric_columns = get_numeric_columns(df, date_column)
    if not numeric_columns:
        raise HTTPException(
            status_code=400,
            detail="No suitable numeric metric was found in the dataset.",
        )
    def priority(column):
        normalized = normalize_column(column)
        for index, candidate in enumerate(METRIC_PRIORITY):
            if candidate in normalized:
                return index
        return len(METRIC_PRIORITY)
    selected = sorted(numeric_columns, key=priority)[0]
    return (
        to_numeric_series(df[selected]),
        selected,
        f"Automatically selected numeric metric: {selected}",
    )


# ---------------------------------------------------------


# METRIC AGGREGATION


# ---------------------------------------------------------


def get_aggregation(metric_name: str) -> str:
    name = normalize_column(metric_name)
    max_terms = (
        "peak", "maximum", "maxvalue", "highest",
        "maximumtemperature", "peakdemand",
    )
    if any(term in name for term in max_terms):
        return "max"
    mean_terms = (
        "average", "avg", "mean", "unitprice", "sellingprice",
        "unitcost", "temperature", "humidity", "speed",
        "percentage", "percent", "margin", "rate", "discount",
        "ratio", "conversionrate", "profitmargin",
    )
    if any(term in name for term in mean_terms):
        return "mean"
    return "sum"


def get_aggregation_label(aggregation: str) -> str:
    return {
        "sum": "Daily total",
        "mean": "Daily average",
        "max": "Daily maximum",
    }.get(aggregation, "Daily value")


# ---------------------------------------------------------


# MISSING-DATE POLICY


# ---------------------------------------------------------


def select_missing_date_policy(
    requested_policy: str,
    metric_name: str,
    aggregation: str,
):
    if requested_policy != "auto":
        return requested_policy, f"Manual policy selected: {requested_policy}."
    if aggregation == "sum":
        return "zero", (
            f"Auto selected 'zero' because '{metric_name}' uses daily-total "
            "aggregation. Verify that missing dates represent no activity."
        )
    return "interpolate", (
        f"Auto selected 'interpolate' because '{metric_name}' uses "
        f"'{aggregation}' aggregation. Missing-date values are estimates."
    )


# ---------------------------------------------------------


# METRIC UNITS


# ---------------------------------------------------------


def get_metric_unit(metric_name: str) -> str:
    name = str(metric_name)
    normalized = normalize_column(name)
    if "$" in name or "usd" in normalized:
        return "USD"
    if "₹" in name or "inr" in normalized:
        return "INR"
    if "€" in name or "eur" in normalized:
        return "EUR"
    if "£" in name or "gbp" in normalized:
        return "GBP"
    if (
        "%" in name
        or "percentage" in normalized
        or "percent" in normalized
        or "margin" in normalized
        or "conversionrate" in normalized
        or "discount" in normalized
        or "humidity" in normalized
    ):
        return "%"
    if "kwh" in normalized:
        return "kWh"
    if normalized.endswith("kw"):
        return "kW"
    if (
        "quantity" in normalized
        or "unitsold" in normalized
        or normalized in {"qty", "units"}
    ):
        return "units"
    if "temperature" in normalized:
        return "degrees"
    if any(
        word in normalized
        for word in (
            "revenue", "sales", "profit", "salary", "price",
            "amount", "cost", "income",
        )
    ):
        return "currency units"
    return "value"


# ---------------------------------------------------------


# FORECAST MODELS


# ---------------------------------------------------------


def calculate_mae(actual, predicted) -> float:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.size == 0 or actual.size != predicted.size:
        raise ValueError(
            "Actual and predicted arrays must have equal, non-zero lengths."
        )
    valid = np.isfinite(actual) & np.isfinite(predicted)
    if not valid.any():
        raise ValueError("No valid values are available to calculate MAE.")
    return float(np.mean(np.abs(actual[valid] - predicted[valid])))


def fit_linear_forecast(values, periods):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        raise ValueError("At least two values are required for a linear trend.")
    x = np.arange(len(values), dtype=float)
    slope, intercept = np.polyfit(x, values, 1)
    future_x = np.arange(
        len(values),
        len(values) + periods,
        dtype=float,
    )
    return slope * future_x + intercept


def fit_average_forecast(values, periods):
    values = np.asarray(values, dtype=float)
    recent_values = values[-min(28, len(values)):]
    return np.full(periods, float(np.mean(recent_values)), dtype=float)


def fill_training_series(
    train_values,
    train_observed_mask,
    missing_date_policy,
):
    train_series = pd.Series(np.asarray(train_values, dtype=float))
    observed_mask = np.asarray(train_observed_mask, dtype=bool)
    if len(train_series) != len(observed_mask):
        raise ValueError("Training values and observation mask differ in length.")
    train_series.loc[~observed_mask] = np.nan
    if missing_date_policy == "zero":
        train_series = train_series.fillna(0)
    elif missing_date_policy == "forward_fill":
        train_series = train_series.ffill().bfill()
    else:
        train_series = train_series.interpolate(
            method="linear",
            limit_direction="both",
        )
    if train_series.isna().any():
        raise ValueError("Could not prepare the historical training series.")
    return train_series.to_numpy(dtype=float)


def get_model_predictions(
    values,
    periods,
    observed_mask=None,
    missing_date_policy="interpolate",
):
    values = np.asarray(values, dtype=float)
    if len(values) < 8:
        raise HTTPException(
            status_code=400,
            detail="At least 8 calendar days are required for forecasting and validation.",
        )
    if not np.isfinite(values).all():
        raise HTTPException(
            status_code=400,
            detail="The prepared historical series contains invalid values.",
        )
    if observed_mask is None:
        observed_mask = np.isfinite(values)
    else:
        observed_mask = np.asarray(observed_mask, dtype=bool)
    if len(observed_mask) != len(values):
        raise HTTPException(
            status_code=500,
            detail="The observation mask does not match the daily series.",
        )
    horizon = min(14, max(1, len(values) // 4))
    validation_starts = [
        len(values) - horizon * step
        for step in (3, 2, 1)
    ]
    linear_actual = []
    linear_predicted = []
    average_actual = []
    average_predicted = []
    validation_days = 0
    validation_windows = 0
    for start in validation_starts:
        if start < 2:
            continue
        end = min(start + horizon, len(values))
        train_raw = values[:start]
        train_observed = observed_mask[:start]
        try:
            train = fill_training_series(
                train_raw,
                train_observed,
                missing_date_policy,
            )
        except ValueError:
            continue
        actual_window = values[start:end]
        observed_window = observed_mask[start:end]
        if not observed_window.any():
            continue
        try:
            linear_predictions = fit_linear_forecast(train, end - start)
            average_predictions = fit_average_forecast(train, end - start)
        except (ValueError, np.linalg.LinAlgError):
            continue
        actual = actual_window[observed_window]
        linear_actual.extend(actual.tolist())
        linear_predicted.extend(linear_predictions[observed_window].tolist())
        average_actual.extend(actual.tolist())
        average_predicted.extend(average_predictions[observed_window].tolist())
        validation_days += int(observed_window.sum())
        validation_windows += 1
    if validation_days == 0:
        raise HTTPException(
            status_code=400,
            detail=(
                "No genuine observations were available in the validation "
                "windows. More historical data is required."
            ),
        )
    linear_mae = calculate_mae(linear_actual, linear_predicted)
    average_mae = calculate_mae(average_actual, average_predicted)
    if linear_mae <= average_mae:
        model_name = "Linear trend baseline"
        predictions = fit_linear_forecast(values, periods)
        selected_mae = linear_mae
    else:
        model_name = "Recent 28-day average"
        predictions = fit_average_forecast(values, periods)
        selected_mae = average_mae
    comparison = {
        "linear_trend_mae": round(linear_mae, 4),
        "recent_average_mae": round(average_mae, 4),
        "validation_windows": validation_windows,
        "validation_days": validation_days,
    }
    return predictions, model_name, selected_mae, comparison


# ---------------------------------------------------------


# MAIN FORECAST ENDPOINT


# ---------------------------------------------------------
@router.get("")


def get_forecast(
    periods: int = Query(default=7, ge=7, le=30),
    date_column: str | None = Query(default=None),
    metric: str | None = Query(default=None),
    missing_date_policy: str = Query(
        default="auto",
        pattern="^(auto|interpolate|zero|forward_fill)$",
    ),
    forecast_mode: str = Query(
        default="dataset_end",
        pattern="^(dataset_end|current_date)$",
        description=(
            "dataset_end forecasts after the last dataset date. "
            "current_date forecasts after today's date and reports "
            "the unobserved gap."
        ),
    ),
):
    df = datasets.current_dataset
    if df is None or df.empty:
        raise HTTPException(
            status_code=404,
            detail="No dataset uploaded. Upload a dataset first.",
        )
    # 1. DETECT OR VALIDATE DATE COLUMN
    if date_column:
        if date_column not in df.columns:
            raise HTTPException(
                status_code=400,
                detail=f"Date column '{date_column}' was not found.",
            )
        dates = parse_date_series(df[date_column])
        if dates.notna().mean() < 0.7:
            raise HTTPException(
                status_code=400,
                detail=f"Column '{date_column}' does not contain enough valid dates.",
            )
    else:
        date_column, dates = find_date_column(df)
    if date_column is None or dates is None:
        raise HTTPException(
            status_code=400,
            detail="A valid date column is required.",
        )
    # 2. SELECT METRIC AND AGGREGATION
    metric_values, metric_name, metric_method = get_metric_series(
        df,
        metric,
        date_column,
    )
    aggregation = get_aggregation(metric_name)
    aggregation_label = get_aggregation_label(aggregation)
    metric_unit = get_metric_unit(metric_name)
    requested_missing_date_policy = missing_date_policy
    effective_policy, policy_selection_reason = select_missing_date_policy(
        requested_policy=requested_missing_date_policy,
        metric_name=metric_name,
        aggregation=aggregation,
    )
    numeric_values = pd.to_numeric(metric_values, errors="coerce")
    numeric_values = numeric_values.replace([np.inf, -np.inf], np.nan)
    if numeric_values.notna().sum() < 3:
        raise HTTPException(
            status_code=400,
            detail="The selected metric has fewer than 3 valid numeric values.",
        )
    # 3. PREPARE VALID RECORDS
    working = pd.DataFrame({
        "date": dates,
        "value": numeric_values,
    }).dropna(subset=["date", "value"])
    if working.empty:
        raise HTTPException(
            status_code=400,
            detail="No valid date and numeric metric records were found.",
        )
    working["date"] = working["date"].dt.normalize()
    if aggregation == "sum":
        actual_recorded_total = float(working["value"].sum())
    else:
        actual_recorded_total = None
    # 4. AGGREGATE INTO DAILY OBSERVATIONS
    daily_observed = (
        working.groupby("date")["value"]
        .agg(aggregation)
        .sort_index()
    )
    start_date = daily_observed.index.min()
    last_date = daily_observed.index.max()
    observed_days = int(len(daily_observed))
    full_dates = pd.date_range(start=start_date, end=last_date, freq="D")
    daily = daily_observed.reindex(full_dates)
    # Preserve which dates have genuine observations.
    observed_mask = daily.notna().to_numpy()
    missing_days = int(daily.isna().sum())
    calendar_days = int(len(daily))
    # 5. FILL MISSING CALENDAR DATES
    if effective_policy == "zero":
        daily = daily.fillna(0)
        assumption = (
            "Dates without observations were treated as zero. Use this only "
            "when missing dates genuinely mean no activity."
        )
    elif effective_policy == "forward_fill":
        daily = daily.ffill().bfill()
        assumption = (
            "Missing dates were filled using the most recent available value. "
            "Leading gaps use the first available value."
        )
    else:
        daily = daily.interpolate(method="time").ffill().bfill()
        assumption = (
            "Missing dates were estimated using time interpolation where "
            "possible. Edge gaps use the nearest available value."
        )
    daily.index.name = "date"
    values = daily.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise HTTPException(
            status_code=400,
            detail="The selected metric contains invalid numeric values.",
        )
    if len(values) < 8:
        raise HTTPException(
            status_code=400,
            detail="At least 8 calendar days are required for forecasting and validation.",
        )
    # 6. DETERMINE FORECAST TARGET DATES
    # Use the server's local date. Confirm that the server clock and
    # timezone match the intended business location.
    today = pd.Timestamp.now().normalize()
    if forecast_mode == "current_date":
        if last_date >= today:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Current-date mode requires the dataset's last recorded "
                    "date to be earlier than today. The dataset currently "
                    "reaches today or contains future-dated records. Use "
                    "'dataset_end' mode or review the date column."
                ),
            )
        forecast_origin_date = today
        forecast_gap_days = int((today - last_date).days)
        # Generate predictions across the unobserved gap, then select
        # only the values corresponding to dates after today.
        model_forecast_horizon = forecast_gap_days + periods
        forecast_dates = [
            (today + timedelta(days=step)).strftime("%Y-%m-%d")
            for step in range(1, periods + 1)
        ]
        if forecast_gap_days == 1:
            gap_description = (
                "There is one calendar day between the last recorded date "
                "and today."
            )
        else:
            gap_description = (
                f"There are {forecast_gap_days} calendar days between the "
                "last recorded date and today."
            )
        if forecast_gap_days > 30:
            forecast_mode_warning = (
                f"{gap_description} The model must extrapolate across a long "
                "period with no observed data. Forecasts after today's date "
                "may be highly unreliable. Upload recent data before using "
                "these results for business decisions."
            )
        elif forecast_gap_days > 7:
            forecast_mode_warning = (
                f"{gap_description} The model extrapolates across an "
                "unobserved period, so the forecast is less reliable than "
                "a forecast made from recent data."
            )
        else:
            forecast_mode_warning = (
                f"{gap_description} Predictions for the unobserved period "
                "are estimates, not actual historical observations."
            )
    else:
        forecast_origin_date = last_date
        forecast_gap_days = 0
        model_forecast_horizon = periods
        forecast_dates = [
            (last_date + timedelta(days=step)).strftime("%Y-%m-%d")
            for step in range(1, periods + 1)
        ]
        forecast_mode_warning = (
            "This forecast starts immediately after the dataset's last "
            "recorded date. It may not represent the next days from today "
            "if the dataset is outdated."
        )
    # 7. HISTORICAL STATISTICS
    model_input_average = float(np.mean(values))
    if aggregation == "sum":
        model_input_total = float(np.sum(values))
    else:
        model_input_total = None
    # 8. TRAIN, VALIDATE, AND FORECAST
    (
        all_predictions,
        model_name,
        validation_mae,
        model_comparison,
    ) = get_model_predictions(
        values,
        model_forecast_horizon,
        observed_mask=observed_mask,
        missing_date_policy=effective_policy,
    )
    all_predictions = np.asarray(all_predictions, dtype=float)
    if not np.isfinite(all_predictions).all():
        raise HTTPException(
            status_code=500,
            detail="The forecasting model generated invalid predictions.",
        )
    # In current_date mode, discard estimated predictions for the gap.
    # Only predictions for dates after today are returned to the frontend.
    if forecast_mode == "current_date":
        predictions = all_predictions[forecast_gap_days:forecast_gap_days + periods]
    else:
        predictions = all_predictions[:periods]
    if len(predictions) != periods:
        raise HTTPException(
            status_code=500,
            detail="The model did not generate the requested number of predictions.",
        )
    if not np.isfinite(predictions).all():
        raise HTTPException(
            status_code=500,
            detail="The selected forecast contains invalid predictions.",
        )
    # 9. FORMAT HISTORY AND FORECAST
    history = [
        {
            "date": date.strftime("%Y-%m-%d"),
            "value": round(float(value), 4),
            "revenue": round(float(value), 4),
        }
        for date, value in daily.tail(30).items()
    ]
    forecast = [
        {
            "date": forecast_date,
            "predicted_value": round(float(value), 4),
            "predicted_revenue": round(float(value), 4),
        }
        for forecast_date, value in zip(forecast_dates, predictions)
    ]
    forecast_average = float(np.mean(predictions))
    if aggregation == "sum":
        forecast_total = float(np.sum(predictions))
    else:
        forecast_total = None
    growth_percent = None
    if not np.isclose(model_input_average, 0):
        growth_percent = round(
            (
                (forecast_average - model_input_average)
                / abs(model_input_average)
            ) * 100,
            2,
        )
    # 10. DATA QUALITY
    missing_percentage = (
        round(missing_days / calendar_days * 100, 2)
        if calendar_days
        else 0
    )
    warnings = []
    if missing_days > 0:
        warnings.append(
            f"{missing_days} calendar days have no recorded observations "
            f"({missing_percentage}%). {assumption} {policy_selection_reason}"
        )
    warnings.append(forecast_mode_warning)
    warning = " ".join(warnings) if warnings else None
    available_dates = get_available_date_columns(df)
    available_metrics = get_numeric_columns(df, date_column)
    historical_total = (
        round(actual_recorded_total, 4)
        if actual_recorded_total is not None
        else None
    )
    model_input_total_response = (
        round(model_input_total, 4)
        if model_input_total is not None
        else None
    )
    forecast_total_response = (
        round(forecast_total, 4)
        if forecast_total is not None
        else None
    )
    # 11. API RESPONSE
    # Existing keys are retained for frontend compatibility.
    return {
        "filename": datasets.current_filename,
        "date_column": str(date_column),
        "metric_column": metric_name,
        "metric_label": metric_name,
        "metric_method": metric_method,
        "metric_unit": metric_unit,
        "metric_aggregation": aggregation,
        "metric_aggregation_label": aggregation_label,
        "historical_total_is_additive": aggregation == "sum",
        "forecast_total_is_additive": aggregation == "sum",
        "start_date": start_date.strftime("%Y-%m-%d"),
        "end_date": last_date.strftime("%Y-%m-%d"),
        "historical_days": calendar_days,
        "transaction_days": observed_days,
        "missing_calendar_days": missing_days,
        "forecast_periods": periods,
        # New forecast-mode fields
        "forecast_mode": forecast_mode,
        "forecast_origin_date": forecast_origin_date.strftime("%Y-%m-%d"),
        "forecast_gap_days": forecast_gap_days,
        "model_forecast_horizon": model_forecast_horizon,
        "forecast_mode_warning": forecast_mode_warning,
        "actual_recorded_total": historical_total,
        "model_input_total": model_input_total_response,
        "model_input_average_daily": round(model_input_average, 4),
        "historical_total": historical_total,
        "historical_average_daily": round(model_input_average, 4),
        "forecast_total": forecast_total_response,
        "forecast_average_daily": round(forecast_average, 4),
        # Legacy fields for the existing React page
        "historical_total_revenue": historical_total,
        "historical_average_daily_revenue": round(model_input_average, 4),
        "forecast_total_revenue": forecast_total_response,
        "forecast_average_daily_revenue": round(forecast_average, 4),
        "growth_percent": growth_percent,
        "model": model_name,
        "validation_mae": round(float(validation_mae), 4),
        "model_comparison": model_comparison,
        "history": history,
        "forecast": forecast,
        "missing_date_policy": effective_policy,
        "requested_missing_date_policy": requested_missing_date_policy,
        "policy_selection_reason": policy_selection_reason,
        "missing_date_assumption": assumption,
        "data_quality": {
            "calendar_days": calendar_days,
            "days_with_transactions": observed_days,
            "days_without_transactions": missing_days,
            "missing_date_percentage": missing_percentage,
            "warning": warning,
            "available_date_columns": available_dates,
            "available_metric_columns": available_metrics,
        },
        "available_date_columns": available_dates,
        "available_metric_columns": available_metrics,
    }
