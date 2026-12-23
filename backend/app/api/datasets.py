
from datetime import date
from io import BytesIO
import re

import numpy as np
import pandas as pd
from fastapi import APIRouter, File, HTTPException, Query, UploadFile

router = APIRouter(prefix="/api/datasets", tags=["Datasets"])

ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls"}
MAX_FILE_SIZE = 25 * 1024 * 1024

current_dataset: pd.DataFrame | None = None
current_filename: str | None = None

DATE_CANDIDATES = {
    "date", "orderdate", "transactiondate", "salesdate",
    "invoicedate", "purchasedate", "createddate",
    "datetime", "timestamp",
}

REGION_CANDIDATES = {
    "region", "salesregion", "territory", "market",
}

PRODUCT_CANDIDATES = {
    "product", "productname", "item", "itemname", "producttitle",
}

ORDER_CANDIDATES = {
    "orderid", "ordernumber", "orderno",
    "transactionid", "invoiceid",
}

REVENUE_CANDIDATES = {
    "revenue", "totalrevenue", "sales", "totalsales",
    "amount", "totalamount", "orderamount", "ordervalue",
    "totalvalue", "netsales",
}

PROFIT_CANDIDATES = {
    "profit", "totalprofit", "netprofit", "grossprofit",
    "profitamount", "profitvalue",
}


# ---------------------------------------------------------
# COLUMN AND NUMERIC HELPERS
# ---------------------------------------------------------

def normalize_column(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def to_numeric_series(series: pd.Series) -> pd.Series:
    """Convert formatted numeric values into numeric data."""

    values = series.astype("string").str.strip()

    values = values.replace(
        {
            "": pd.NA,
            "N/A": pd.NA,
            "NA": pd.NA,
            "NULL": pd.NA,
            "None": pd.NA,
            "nan": pd.NA,
            "NaN": pd.NA,
        }
    )

    # Parentheses indicate negative values, e.g. (250) or ($250).
    negative_mask = values.str.match(r"^\(.*\)$", na=False)

    values = values.mask(
        negative_mask,
        values.str.slice(1, -1),
    )

    # Remove common currency symbols and thousands separators.
    values = values.str.replace(
        r"[₹$€£,\s]",
        "",
        regex=True,
    )

    numeric = pd.to_numeric(values, errors="coerce")

    numeric = numeric.where(
        ~negative_mask,
        -numeric.abs(),
    )

    # Exclude infinity from analytics and JSON responses.
    numeric = numeric.where(np.isfinite(numeric), np.nan)

    return numeric


def find_column(
    df: pd.DataFrame,
    candidates: set[str],
):
    for column in df.columns:
        if normalize_column(str(column)) in candidates:
            return column

    return None


def get_revenue_data(df: pd.DataFrame):
    revenue_column = find_column(df, REVENUE_CANDIDATES)

    if revenue_column is not None:
        revenue = to_numeric_series(df[revenue_column])

        if revenue.notna().any():
            return revenue, f"Used column: {revenue_column}"

        return revenue, (
            f"Revenue column '{revenue_column}' contains no valid numeric values"
        )

    quantity_column = find_column(
        df, {"quantity", "qty", "units", "unitsold"}
    )

    price_column = find_column(
        df, {"unitprice", "priceperunit", "sellingprice"}
    )

    if quantity_column is not None and price_column is not None:
        quantity = to_numeric_series(df[quantity_column])
        price = to_numeric_series(df[price_column])

        revenue = quantity * price
        revenue = revenue.where(np.isfinite(revenue), np.nan)

        return revenue, (
            f"Calculated using {quantity_column} × {price_column}"
        )

    return None, "No revenue column or quantity and unit-price pair found"


def get_profit_data(df: pd.DataFrame):
    profit_column = find_column(df, PROFIT_CANDIDATES)

    if profit_column is None:
        return None, None

    return (
        to_numeric_series(df[profit_column]),
        str(profit_column),
    )


def detect_filter_columns(df: pd.DataFrame):
    return {
        "date_column": find_column(df, DATE_CANDIDATES),
        "region_column": find_column(df, REGION_CANDIDATES),
        "product_column": find_column(df, PRODUCT_CANDIDATES),
    }


# ---------------------------------------------------------
# DATASET FILTERING
# ---------------------------------------------------------

def apply_dataset_filters(
    df: pd.DataFrame,
    start_date: date | None = None,
    end_date: date | None = None,
    region: str | None = None,
    product: str | None = None,
) -> pd.DataFrame:

    filtered = df.copy()
    columns = detect_filter_columns(df)

    if start_date is not None or end_date is not None:
        date_column = columns["date_column"]

        if date_column is None:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Date filtering is unavailable because "
                    "no recognized date column was found."
                ),
            )

        parsed_dates = pd.to_datetime(
            filtered[date_column],
            errors="coerce",
            utc=True,
        )

        if start_date is not None:
            start_timestamp = pd.Timestamp(start_date, tz="UTC")

            filtered = filtered.loc[
                parsed_dates >= start_timestamp
            ]

            parsed_dates = parsed_dates.loc[filtered.index]

        if end_date is not None:
            end_exclusive = (
                pd.Timestamp(end_date, tz="UTC")
                + pd.Timedelta(days=1)
            )

            filtered = filtered.loc[
                parsed_dates < end_exclusive
            ]

    if region and region.strip():
        region_column = columns["region_column"]

        if region_column is None:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Region filtering is unavailable because "
                    "no recognized region column was found."
                ),
            )

        values = (
            filtered[region_column]
            .astype("string")
            .str.strip()
        )

        filtered = filtered.loc[
            values.str.casefold() == region.strip().casefold()
        ]

    if product and product.strip():
        product_column = columns["product_column"]

        if product_column is None:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Product filtering is unavailable because "
                    "no recognized product column was found."
                ),
            )

        values = (
            filtered[product_column]
            .astype("string")
            .str.strip()
        )

        filtered = filtered.loc[
            values.str.casefold() == product.strip().casefold()
        ]

    return filtered


# ---------------------------------------------------------
# ANALYTICS
# ---------------------------------------------------------

def build_analytics(df: pd.DataFrame):
    revenue, revenue_method = get_revenue_data(df)
    profit, profit_column = get_profit_data(df)

    order_column = find_column(df, ORDER_CANDIDATES)

    total_orders = (
        int(df[order_column].nunique())
        if order_column is not None
        else int(len(df))
    )

    total_revenue = (
        float(revenue.sum(min_count=1))
        if revenue is not None and revenue.notna().any()
        else None
    )

    average_order_value = (
        total_revenue / total_orders
        if total_revenue is not None and total_orders > 0
        else (0.0 if total_revenue is not None else None)
    )

    total_profit = (
        float(profit.sum(min_count=1))
        if profit is not None and profit.notna().any()
        else None
    )

    revenue_by_region = []
    profit_by_region = []
    top_products = []
    revenue_trend = []
    profit_trend = []

    region_column = find_column(df, REGION_CANDIDATES)
    product_column = find_column(df, PRODUCT_CANDIDATES)
    date_column = find_column(df, DATE_CANDIDATES)

    # Revenue and profit by region.
    if region_column is not None:
        group_data = pd.DataFrame(
            {
                "region": (
                    df[region_column]
                    .fillna("Unknown")
                    .astype(str)
                    .str.strip()
                    .replace("", "Unknown")
                    .to_numpy()
                )
            },
            index=df.index,
        )

        if revenue is not None:
            group_data["revenue"] = revenue

            grouped = (
                group_data.groupby("region", as_index=False)["revenue"]
                .sum(min_count=1)
                .dropna(subset=["revenue"])
                .sort_values("revenue", ascending=False)
            )

            revenue_by_region = [
                {
                    "region": str(row["region"]),
                    "revenue": round(float(row["revenue"]), 2),
                }
                for _, row in grouped.iterrows()
            ]

        if profit is not None:
            group_data["profit"] = profit

            grouped = (
                group_data.groupby("region", as_index=False)["profit"]
                .sum(min_count=1)
                .dropna(subset=["profit"])
                .sort_values("profit", ascending=False)
            )

            profit_by_region = [
                {
                    "region": str(row["region"]),
                    "profit": round(float(row["profit"]), 2),
                }
                for _, row in grouped.iterrows()
            ]

    # Top products by revenue.
    if product_column is not None and revenue is not None:
        product_data = pd.DataFrame(
            {
                "product": (
                    df[product_column]
                    .fillna("Unknown")
                    .astype(str)
                    .str.strip()
                    .replace("", "Unknown")
                    .to_numpy()
                ),
                "revenue": revenue.to_numpy(),
            }
        )

        grouped = (
            product_data.groupby("product", as_index=False)["revenue"]
            .sum(min_count=1)
            .dropna(subset=["revenue"])
            .sort_values("revenue", ascending=False)
            .head(10)
        )

        top_products = [
            {
                "product": str(row["product"]),
                "revenue": round(float(row["revenue"]), 2),
            }
            for _, row in grouped.iterrows()
        ]

    # Monthly revenue and profit trends.
    if date_column is not None:
        parsed_dates = pd.to_datetime(
            df[date_column],
            errors="coerce",
            utc=True,
        )

        trend_data = pd.DataFrame(index=df.index)

        trend_data["date"] = parsed_dates.dt.tz_localize(None)
        trend_data["month"] = (
            trend_data["date"].dt.to_period("M").astype("string")
        )

        if revenue is not None:
            trend_data["revenue"] = revenue

            grouped = (
                trend_data.dropna(subset=["date", "revenue"])
                .groupby("month", as_index=False)["revenue"]
                .sum(min_count=1)
                .dropna(subset=["revenue"])
                .sort_values("month")
            )

            revenue_trend = [
                {
                    "date": str(row["month"]),
                    "revenue": round(float(row["revenue"]), 2),
                }
                for _, row in grouped.iterrows()
            ]

        if profit is not None:
            trend_data["profit"] = profit

            grouped = (
                trend_data.dropna(subset=["date", "profit"])
                .groupby("month", as_index=False)["profit"]
                .sum(min_count=1)
                .dropna(subset=["profit"])
                .sort_values("month")
            )

            profit_trend = [
                {
                    "date": str(row["month"]),
                    "profit": round(float(row["profit"]), 2),
                }
                for _, row in grouped.iterrows()
            ]

    return {
        "filename": current_filename,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "total_revenue": (
            round(total_revenue, 2)
            if total_revenue is not None else None
        ),
        "total_profit": (
            round(total_profit, 2)
            if total_profit is not None else None
        ),
        "profit_available": bool(
            profit is not None and profit.notna().any()
        ),
        "profit_column": profit_column,
        "total_orders": total_orders,
        "average_order_value": (
            round(average_order_value, 2)
            if average_order_value is not None else None
        ),
        "revenue_available": bool(
            revenue is not None and revenue.notna().any()
        ),
        "revenue_method": revenue_method,
        "revenue_by_region": revenue_by_region,
        "profit_by_region": profit_by_region,
        "top_products": top_products,
        "revenue_trend": revenue_trend,
        "profit_trend": profit_trend,
    }


# ---------------------------------------------------------
# DATASET UPLOAD
# ---------------------------------------------------------

@router.post("/upload")
async def upload_dataset(file: UploadFile = File(...)):
    global current_dataset, current_filename

    filename = file.filename or ""

    extension = (
        "." + filename.rsplit(".", 1)[-1].lower()
        if "." in filename else ""
    )

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Upload a CSV or Excel file.",
        )

    content = await file.read(MAX_FILE_SIZE + 1)

    if not content:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty.",
        )

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File too large. Maximum upload size is 25 MB.",
        )

    try:
        if extension == ".csv":
            df = pd.read_csv(BytesIO(content))
        else:
            df = pd.read_excel(BytesIO(content))

    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=(
                "Could not read the file. Check that it is a valid "
                "CSV or Excel file."
            ),
        ) from exc

    if len(df.columns) == 0:
        raise HTTPException(
            status_code=400,
            detail="The file does not contain any columns.",
        )

    if df.empty:
        raise HTTPException(
            status_code=400,
            detail="The uploaded dataset contains no data rows.",
        )

    # Reject duplicate or equivalent column names.
    column_names = [str(column).strip() for column in df.columns]

    normalized_names = [
        normalize_column(name) for name in column_names
    ]

    if any(not name for name in normalized_names):
        raise HTTPException(
            status_code=400,
            detail="Column names cannot be empty.",
        )

    if len(normalized_names) != len(set(normalized_names)):
        raise HTTPException(
            status_code=400,
            detail=(
                "Duplicate or equivalent column names were found. "
                "Rename them and upload the file again."
            ),
        )

    df.columns = column_names

    # Activate the dataset only after validation succeeds.
    current_dataset = df.copy()
    current_filename = filename

    safe_summary = (
        df.describe(include="all")
        .replace([np.inf, -np.inf], np.nan)
        .fillna("")
        .astype(str)
        .to_dict()
    )

    return {
        "filename": filename,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": [str(column) for column in df.columns],
        "data_types": {
            str(column): str(dtype)
            for column, dtype in df.dtypes.items()
        },
        "missing_values": {
            str(column): int(count)
            for column, count in df.isna().sum().items()
        },
        "duplicate_rows": int(df.duplicated().sum()),
        "preview": (
            df.head(10)
            .replace([np.inf, -np.inf], np.nan)
            .fillna("")
            .astype(str)
            .to_dict(orient="records")
        ),
        "summary": safe_summary,
    }


# ---------------------------------------------------------
# FILTER OPTIONS
# ---------------------------------------------------------

@router.get("/filters")
def get_dataset_filter_options():
    if current_dataset is None:
        raise HTTPException(
            status_code=404,
            detail=(
                "No dataset uploaded yet. Upload a CSV or Excel file first."
            ),
        )

    df = current_dataset
    columns = detect_filter_columns(df)

    def unique_values(column):
        if column is None:
            return []

        values = df[column].dropna().astype(str).str.strip()
        values = values[values != ""].drop_duplicates().tolist()

        return sorted(values, key=str.casefold)

    date_min = None
    date_max = None
    date_column = columns["date_column"]

    if date_column is not None:
        parsed_dates = pd.to_datetime(
            df[date_column],
            errors="coerce",
            utc=True,
        ).dropna()

        if not parsed_dates.empty:
            date_min = parsed_dates.min().date().isoformat()
            date_max = parsed_dates.max().date().isoformat()

    return {
        "filename": current_filename,
        **{
            key: str(value) if value is not None else None
            for key, value in columns.items()
        },
        "regions": unique_values(columns["region_column"]),
        "products": unique_values(columns["product_column"]),
        "date_min": date_min,
        "date_max": date_max,
    }


# ---------------------------------------------------------
# ANALYTICS ENDPOINT
# ---------------------------------------------------------

@router.get("/analytics")
def get_dataset_analytics(
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
    region: str | None = Query(default=None),
    product: str | None = Query(default=None),
):
    if current_dataset is None:
        raise HTTPException(
            status_code=404,
            detail=(
                "No dataset uploaded yet. Upload a CSV or Excel file first."
            ),
        )

    if (
        start_date is not None
        and end_date is not None
        and start_date > end_date
    ):
        raise HTTPException(
            status_code=400,
            detail="start_date must be on or before end_date.",
        )

    filtered_df = apply_dataset_filters(
        current_dataset,
        start_date=start_date,
        end_date=end_date,
        region=region,
        product=product,
    )

    result = build_analytics(filtered_df)

    result["applied_filters"] = {
        "start_date": (
            start_date.isoformat() if start_date else None
        ),
        "end_date": (
            end_date.isoformat() if end_date else None
        ),
        "region": region,
        "product": product,
    }

    return result

