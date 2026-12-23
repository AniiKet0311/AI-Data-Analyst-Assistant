
from __future__ import annotations

import logging
import re
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from app.services.ai_service import (
    AIServiceError,
    generate_business_response,
)

import app.api.datasets as datasets


router = APIRouter(prefix="/api/assistant", tags=["AI Assistant"])
logger = logging.getLogger(__name__)


# =========================================================
# REQUEST MODELS
# =========================================================

class HistoryMessage(BaseModel):
    role: str
    text: str


class QuestionRequest(BaseModel):
    question: str
    history: list[HistoryMessage] = Field(default_factory=list)


# =========================================================
# DATASET ACCESS
# =========================================================

def get_current_dataset() -> pd.DataFrame | None:
    for name in (
        "current_dataset", "current_df", "dataset", "df",
        "dataframe", "uploaded_df",
    ):
        value = getattr(datasets, name, None)
        if isinstance(value, pd.DataFrame) and not value.empty:
            return value

    for name in ("datasets", "uploaded_datasets"):
        stored = getattr(datasets, name, None)
        if isinstance(stored, dict):
            for value in reversed(list(stored.values())):
                if isinstance(value, pd.DataFrame) and not value.empty:
                    return value

    return None


# =========================================================
# COLUMN DETECTION AND FORMATTING
# =========================================================

def normalize_name(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def find_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    normalized = {normalize_name(c): str(c) for c in df.columns}

    for candidate in candidates:
        if normalize_name(candidate) in normalized:
            return normalized[normalize_name(candidate)]

    return None


def get_column_map(df: pd.DataFrame) -> dict[str, str | None]:
    return {
        "date": find_column(df, [
            "Order Date", "OrderDate", "Date", "Transaction Date",
            "Sales Date", "Invoice Date",
        ]),
        "product": find_column(df, [
            "Product Name", "Product", "Item Name", "Item", "Product ID",
        ]),
        "category": find_column(df, [
            "Category", "Product Category", "Item Category",
        ]),
        "subcategory": find_column(df, [
            "Sub-Category", "Sub Category", "SubCategory",
            "Product Sub-Category", "Product Subcategory",
            "Product Sub Category",
        ]),
        "revenue": find_column(df, [
            "Total Revenue", "Revenue", "Sales", "Sales Amount",
            "Total Sales", "Amount", "Net Sales",
        ]),
        "profit": find_column(df, [
            "Profit", "Net Profit", "Total Profit",
            "Profit Amount", "Gross Profit",
        ]),
        "quantity": find_column(df, [
            "Quantity", "Units Sold", "Units", "Qty",
        ]),
        "discount": find_column(df, [
            "Discount %", "Discount", "Discount Rate", "Discount Percent",
            "Promotion Discount",
        ]),
        "customer": find_column(df, [
            "Customer Name", "Customer", "Customer ID", "Client",
        ]),
        "region": find_column(df, [
            "Region", "Market", "Territory", "State", "Country",
        ]),
    }



def numeric_series(series: pd.Series) -> pd.Series:
    """Convert formatted numeric values into numeric data."""

    cleaned = (
        series.astype("string")
        .str.replace(",", "", regex=False)
        .str.replace("$", "", regex=False)
        .str.replace("₹", "", regex=False)
        .str.replace("%", "", regex=False)
        .str.strip()
    )

    # Convert accounting-style negatives: (250.50) -> -250.50
    is_negative = cleaned.str.match(r"^\(.*\)$", na=False)

    cleaned = cleaned.str.replace(
        r"^\((.*)\)$",
        r"\1",
        regex=True,
    )

    numeric = pd.to_numeric(cleaned, errors="coerce")

    return numeric.where(
        ~is_negative,
        -numeric.abs(),
    )


def prepare_date_series(
    df: pd.DataFrame,
    date_column: str | None,
) -> pd.Series | None:
    if not date_column or date_column not in df.columns:
        return None

    dates = pd.to_datetime(df[date_column], errors="coerce")

    if dates.notna().sum() == 0:
        return None

    return dates


def prepare_date_series(
    df: pd.DataFrame,
    date_column: str | None,
) -> pd.Series | None:
    if not date_column or date_column not in df.columns:
        return None

    dates = pd.to_datetime(df[date_column], errors="coerce")

    if dates.notna().sum() == 0:
        return None

    return dates


def format_number(value: Any) -> str:
    try:
        number = float(value)
        return f"{number:,.2f}" if np.isfinite(number) else "N/A"
    except (TypeError, ValueError):
        return str(value)


# =========================================================
# METRIC DETECTION
# =========================================================

def detect_unsupported_metric(question: str) -> str | None:
    patterns = {
        # Specific shipping costs must be checked before general costs.
        "shipping cost": r"\b(shipping costs?|delivery costs?)\b",
        "salary": r"\b(salary|salaries)\b",
        "wages": r"\b(wages?|payroll)\b",
        "cost": r"\b(cost|costs|cost price|cost of goods sold|cogs)\b",
        "tax": r"\b(tax|taxes)\b",
        "inventory": r"\b(inventory|stock levels?)\b",
    }

    for name, pattern in patterns.items():
        if re.search(pattern, question, re.I):
            return name

    # Discount can be analyzed if a matching column exists.
    if re.search(r"\bdiscounts?\b", question, re.I):
        return None

    return None



def find_requested_metric(
    question: str,
    columns: dict[str, str | None],
) -> tuple[str | None, str | None]:
    q = question.lower()

    # Check discount first so it is not mistaken for revenue.
    if re.search(r"\b(discount|discounts|discount percentage|discount rate)\b", q):
        return "discount percentage", columns.get("discount")

    if re.search(r"\b(profit|profits|profitable)\b", q):
        return "profit", columns.get("profit")

    if re.search(r"\b(quantity|units sold|units)\b", q):
        return "quantity", columns.get("quantity")

    if re.search(
        r"\b(revenue|sales|turnover|selling amount|sales amount)\b", q
    ):
        return "revenue", columns.get("revenue")

    if columns.get("revenue"):
        return "revenue", columns["revenue"]
    if columns.get("profit"):
        return "profit", columns["profit"]
    if columns.get("quantity"):
        return "quantity", columns["quantity"]

    return None, None


def requested_metrics(
    question: str,
    columns: dict[str, str | None],
) -> list[tuple[str, str | None]]:
    q = question.lower()
    metrics = []

    if re.search(r"\b(revenue|sales|turnover)\b", q):
        metrics.append(("revenue", columns.get("revenue")))
    if re.search(r"\b(profit|profits|profitable)\b", q):
        metrics.append(("profit", columns.get("profit")))
    if re.search(r"\b(quantity|units sold|units)\b", q):
        metrics.append(("quantity", columns.get("quantity")))

    return metrics


def missing_metric_column_response(metric: str) -> dict[str, Any]:
    return {
        "answer": (
            f"I can't calculate {metric} because the uploaded dataset "
            "does not contain a recognized column for it. Check the "
            "available columns or upload a dataset with the required metric."
        ),
        "data": [],
        "insight": None,
    }


def missing_group_column_response(group: str) -> dict[str, Any]:
    if group == "sub-category":
        message = (
            "I can't answer this sub-category question because the dataset "
            "does not contain a separate Sub-Category column. I won't "
            "substitute Category or Product Name. Try asking for results "
            "by Category or Product Name instead."
        )
    else:
        message = (
            f"I couldn't find a recognized {group} column in the dataset. "
            "Ask which columns are available to see supported groupings."
        )

    return {"answer": message, "data": [], "insight": None}


def unsupported_metric_response(metric: str) -> dict[str, Any]:
    return {
        "answer": (
            f"Analysis of {metric} is not currently supported by this "
            "assistant. Available core metrics include revenue, profit, "
            "and quantity."
        ),
        "data": [],
        "insight": None,
    }


# =========================================================
# FOLLOW-UP RESOLUTION
# =========================================================

MONTH_PATTERN = (
    r"\b(january|february|march|april|may|june|july|august|"
    r"september|october|november|december)\b"
)

MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4,
    "may": 5, "june": 6, "july": 7, "august": 8,
    "september": 9, "october": 10, "november": 11, "december": 12,
}

def normalize_month_names(question: str) -> str:
    """Convert common month abbreviations and typos to full month names."""

    aliases = {
        "jan": "January",
        "feb": "February",
        "mar": "March",
        "apr": "April",
        "jun": "June",
        "jul": "July",
        "aug": "August",
        "sep": "September",
        "sept": "September",
        "oct": "October",
        "nov": "November",
        "dec": "December",
        "des": "December",
    }

    pattern = re.compile(
        r"\b(" + "|".join(aliases.keys()) + r")\b\.?",
        re.IGNORECASE,
    )

    return pattern.sub(
        lambda match: aliases[match.group(1).lower()],
        question,
    )

EXTREME_PATTERN = (
    r"\b(highest|lowest|maximum|minimum|largest|smallest|"
    r"most|least|top|bottom)\b"
)


def user_history(history: list[HistoryMessage]) -> list[str]:
    return [
        item.text.strip()
        for item in history
        if item.role.lower() in ("user", "human") and item.text.strip()
    ]


def get_extreme(question: str) -> str:
    if re.search(r"\b(lowest|least|minimum|smallest|bottom)\b", question, re.I):
        return "lowest"
    return "highest"


def get_group_intent(question: str) -> str:
    q = question.lower()

    if re.search(r"\bsub[- ]?categor(?:y|ies)\b", q):
        return "sub-category"
    if re.search(r"\b(categories|category)\b", q):
        return "category"
    if re.search(r"\b(regions?|territories)\b", q):
        return "region"
    if re.search(r"\b(customers?|clients?)\b", q):
        return "customer"
    if re.search(r"\b(products?|items?)\b", q):
        return "product"

    return "product"


def get_metric_intent(question: str) -> str:
    metric, _ = find_requested_metric(question, {
        "revenue": "revenue",
        "profit": "profit",
        "quantity": "quantity",
    })
    return metric or "revenue"


def build_ranking_question(
    history: list[HistoryMessage],
    metric: str | None = None,
    period: str | None = None,
    extreme: str | None = None,
) -> str:
    combined = " ".join(user_history(history))
    group = get_group_intent(combined)
    metric = metric or get_metric_intent(combined)
    extreme = extreme or get_extreme(combined)

    question = f"Which {group} has the {extreme} {metric}"
    if period:
        question += f" for {period}"
    return question + "?"



def resolve_question(
    question: str,
    history: list[HistoryMessage],
) -> str:
    """Resolve short follow-ups while preserving the previous question's intent."""
    current = normalize_month_names(question.strip())
    messages = user_history(history)

    if not messages:
        return current

    lower = current.lower()
    previous = messages[-1]
    previous_lower = previous.lower()

    asks_about = bool(
        re.search(r"\b(what about|how about)\b", lower)
    )
    
    # Handle comparison follow-ups such as:
    # "Compare it with November."
    comparison_month = re.search(
        r"\b(?:compare|comparison)\b.*?\b"
        + MONTH_PATTERN
        + r"\s*(\d{4})?\b",
        current,
        re.I,
    )

    if comparison_month and re.search(
        r"\b(compare|comparison)\b", lower, re.I
    ):
        metric = get_metric_intent(previous)

        # Find the latest previous user question mentioning a month.
        previous_period_question = next(
            (
                message
                for message in reversed(messages)
                if re.search(MONTH_PATTERN, message, re.I)
            ),
            None,
        )

        if previous_period_question:
            previous_period_match = re.search(
                MONTH_PATTERN + r"\s*(\d{4})?",
                previous_period_question,
                re.I,
            )

            if previous_period_match:
                first_month = previous_period_match.group(1).capitalize()
                first_year = previous_period_match.group(2)

                second_month = comparison_month.group(1).capitalize()
                second_year = comparison_month.group(2)

                if first_month.lower() != second_month.lower():
                    first_period = (
                        f"{first_month} {first_year}"
                        if first_year else first_month
                    )
                    second_period = (
                        f"{second_month} {second_year}"
                        if second_year else second_month
                    )

                    return (
                        f"Compare {metric} in {first_period} "
                        f"with {metric} in {second_period}."
                    )


    # Identify the month mentioned in a short follow-up.
    month_match = re.search(
        MONTH_PATTERN + r"\s*(\d{4})?",
        current,
        re.I,
    )

    
    # Preserve month-level questions instead of defaulting to product ranking.
    if month_match and (
        asks_about or len(current.split()) <= 4
    ):
        month = month_match.group(1).capitalize()
        year = month_match.group(2)

        # Carry forward the metric from the previous question.
        metric = get_metric_intent(previous)

        if re.search(r"\b(profit|profits)\b", lower):
            metric = "profit"
        elif re.search(r"\b(revenue|sales|turnover)\b", lower):
            metric = "revenue"
        elif re.search(r"\b(quantity|units sold)\b", lower):
            metric = "quantity"

        period = f"{month} {year}" if year else month

        # If the previous question was about which month performed best,
        # keep the analysis at month level.
        if re.search(
            r"\b(which|what)\s+months?\b|\b(best|worst|highest|lowest) "
            r"months?\b|\bmonth\b.*\b(highest|lowest|best|worst)\b",
            previous_lower,
            re.I,
        ):
            return (
                f"What was the {metric} in {period}?"
            )

        # For a previous ranking question, retain its group only when
        # the previous question explicitly ranked a business group.
        if re.search(EXTREME_PATTERN, previous_lower, re.I):
            group, _ = find_requested_group(previous, {
                "product": "product",
                "subcategory": "subcategory",
                "category": "category",
                "region": "region",
                "customer": "customer",
                "date": None,
                "revenue": None,
                "profit": None,
                "quantity": None,
            })

            if group:
                return (
                    f"Which {group} has the "
                    f"{get_extreme(previous)} {metric} for {period}?"
                )

        return f"What was the {metric} in {period}?"

        # Metric-only follow-up: retain the most recent relevant context.
    if asks_about and re.search(
        r"\b(profit|profits|revenue|sales|turnover|quantity|units sold)\b",
        lower,
    ):
        metric = get_metric_intent(current)

        # Use the latest question that mentions a month, if available.
        period_question = next(
            (
                message
                for message in reversed(messages)
                if re.search(MONTH_PATTERN, message, re.I)
            ),
            None,
        )

        if period_question:
            period_match = re.search(
                MONTH_PATTERN + r"\s*(\d{4})?",
                period_question,
                re.I,
            )
            if period_match:
                month = period_match.group(1).capitalize()
                year = period_match.group(2)
                period = f"{month} {year}" if year else month
                return f"What was the {metric} in {period}?"

        # If no period exists, preserve the previous ranking intent.
        if re.search(EXTREME_PATTERN, previous_lower, re.I):
            group, _ = find_requested_group(previous, {
                "product": "product",
                "subcategory": "subcategory",
                "category": "category",
                "region": "region",
                "customer": "customer",
                "date": None,
                "revenue": None,
                "profit": None,
                "quantity": None,
            })

            if group:
                return (
                    f"Which {group} has the "
                    f"{get_extreme(previous)} {metric}?"
                )

        return f"{previous.rstrip('?')} by {metric}?"
    
    # Extreme-only follow-up, such as "What about the lowest?"
    if asks_about and re.search(EXTREME_PATTERN, lower, re.I):
        if re.search(r"\bmonth\b", previous_lower, re.I):
            metric = get_metric_intent(previous)
            return (
                f"Which month has the "
                f"{get_extreme(current)} {metric}?"
            )

        group, _ = find_requested_group(previous, {
            "product": "product",
            "subcategory": "subcategory",
            "category": "category",
            "region": "region",
            "customer": "customer",
            "date": None,
            "revenue": None,
            "profit": None,
            "quantity": None,
        })

        if group:
            return (
                f"Which {group} has the "
                f"{get_extreme(current)} "
                f"{get_metric_intent(previous)}?"
            )

    return current

def is_ambiguous_extreme_followup(question: str) -> bool:
    """True for context-dependent prompts such as 'What about the lowest?'."""
    q = question.strip().lower()
    asks_about = bool(re.search(r"\b(what about|how about)\b", q))
    asks_extreme = bool(re.search(EXTREME_PATTERN, q, re.I))
    names_metric_or_group = bool(re.search(
        r"\b(revenue|sales|turnover|profit|profits|quantity|units|"
        r"product|products|item|items|category|categories|region|regions|"
        r"customer|customers|month|months)\b",
        q,
        re.I,
    ))
    return asks_about and asks_extreme and not names_metric_or_group


# =========================================================
# GROUPING AND RANKING HELPERS
# =========================================================

def find_requested_group(
    question: str,
    columns: dict[str, str | None],
) -> tuple[str | None, str | None]:
    q = question.lower()

    candidates = [
        ("sub-category", columns.get("subcategory"),
         r"\bsub[- ]?categor(?:y|ies)\b"),
        ("category", columns.get("category"), r"\b(categories|category)\b"),
        ("region", columns.get("region"), r"\b(regions?|territories)\b"),
        ("customer", columns.get("customer"), r"\b(customers?|clients?)\b"),
        ("product", columns.get("product"), r"\b(products?|items?|sku)\b"),
    ]

    for name, column, pattern in candidates:
        if re.search(pattern, q, re.I):
            # Explicit grouping intent must not fall back to another column.
            return name, column

    for name in ("product", "subcategory", "category", "region", "customer"):
        column = columns.get(name)
        if column:
            return name.replace("subcategory", "sub-category"), column

    return None, None


def asks_for_top_n(question: str) -> int | None:
    """Return an explicit top/bottom count, accepting digits and number words."""
    match = re.search(
        r"\b(?:top|bottom)\s+"
        r"(\d{1,3}|one|two|three|four|five|six|seven|eight|nine|ten)\b",
        question,
        re.I,
    )
    if not match:
        return None

    token = match.group(1).lower()
    number_words = {
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    }
    count = int(token) if token.isdigit() else number_words[token]
    return max(1, min(count, 100))


def wants_bottom(question: str) -> bool:
    return bool(re.search(
        r"\b(bottom|lowest|least|minimum|smallest)\b", question, re.I
    ))


def grouped_metric_records(
    df: pd.DataFrame,
    group_column: str,
    metric_column: str,
    aggregation: str = "sum",
    ascending: bool = False,
    limit: int | None = None,
) -> pd.DataFrame:
    working = df[[group_column, metric_column]].copy()
    working[metric_column] = numeric_series(working[metric_column])
    working = working.dropna(subset=[group_column, metric_column])

    if working.empty:
        return pd.DataFrame(columns=[group_column, metric_column])

    grouped = working.groupby(group_column, dropna=True)[metric_column]
    summary = grouped.mean() if aggregation == "mean" else grouped.sum()
    summary = summary.sort_values(ascending=ascending)

    if limit is not None:
        summary = summary.head(limit)

    return summary.rename_axis(group_column).reset_index(name=metric_column)


# =========================================================
# MULTI-METRIC GROUPED ANALYSIS
# =========================================================

def answer_multi_metric_grouped(
    df: pd.DataFrame,
    question: str,
    columns: dict[str, str | None],
) -> dict[str, Any] | None:
    metrics = requested_metrics(question, columns)
    if len(metrics) < 2:
        return None

    if not re.search(
        r"\b(by|per|each|every|breakdown|grouped|across)\b", question, re.I
    ):
        return None

    group_name, group_column = find_requested_group(question, columns)
    if not group_column:
        return missing_group_column_response(group_name or "requested grouping")

    missing = [name for name, column in metrics if not column]
    if missing:
        return missing_metric_column_response(", ".join(missing))

    limit = asks_for_top_n(question)
    ascending = wants_bottom(question)
    summaries: dict[str, pd.DataFrame] = {}

    for name, column in metrics:
        assert column is not None
        summary = grouped_metric_records(
            df, group_column, column, ascending=ascending, limit=limit
        )
        if summary.empty:
            return {
                "answer": f"No valid data was found to calculate {name} by {group_name}.",
                "data": [],
                "insight": None,
            }
        summaries[name] = summary

    # For top-N comparisons, choose groups based on the first requested metric.
    first_summary = next(iter(summaries.values()))
    group_values = first_summary[group_column].tolist()

    # An unrestricted breakdown includes every group represented by any metric.
    if limit is None:
        all_groups = set()
        for summary in summaries.values():
            all_groups.update(summary[group_column].tolist())
        group_values = sorted(all_groups, key=str)

    lookup: dict[str, dict[Any, float]] = {}
    for name, summary in summaries.items():
        lookup[name] = dict(zip(summary[group_column], summary.iloc[:, -1]))

    records = []
    for group_value in group_values:
        row: dict[str, Any] = {str(group_column): str(group_value)}
        for name, _ in metrics:
            row[name.title()] = lookup.get(name, {}).get(group_value)
        records.append(row)

    # Find leaders independently for every requested metric.
    leaders = []
    for name, summary in summaries.items():
        leader = summary.iloc[0]
        leaders.append(
            f"Highest {name} is **{leader[group_column]}** "
            f"({format_number(leader.iloc[-1])})."
        )

    return {
        "answer": (
            f"Here is the total breakdown of {', '.join(n for n, _ in metrics)} "
            f"by {group_name}. {' '.join(leaders)} "
            f"The table contains {len(records)} groups."
        ),
        "data": records,
        "insight": (
            "Revenue, profit, and quantity are aggregated independently. "
            "Each metric can have a different leading group."
        ),
    }


# =========================================================
# MULTI-REGION RANKING
# =========================================================

def answer_multi_region_ranking(
    df: pd.DataFrame,
    question: str,
    columns: dict[str, str | None],
) -> dict[str, Any] | None:
    metrics = requested_metrics(question, columns)
    q = question.lower()

    if not (
        re.search(r"\bwhich\b", q)
        and re.search(r"\bregions?\b", q)
        and re.search(r"\b(highest|lowest|most|least|top|bottom)\b", q)
        and len(metrics) >= 2
    ):
        return None

    region_column = columns.get("region")
    if not region_column:
        return missing_group_column_response("region")

    records, lines, insights = [], [], []
    ascending = wants_bottom(question)
    direction = "lowest" if ascending else "highest"

    for metric_name, metric_column in metrics:
        if not metric_column:
            return missing_metric_column_response(metric_name)

        summary = grouped_metric_records(
            df, region_column, metric_column, ascending=ascending
        )

        if summary.empty:
            lines.append(f"No valid regional {metric_name} values were found.")
            continue

        first = summary.iloc[0]
        region = str(first[region_column])
        value = float(first[metric_column])

        lines.append(
            f"The region with the {direction} total {metric_name} is "
            f"**{region}**, with {metric_name} of **{format_number(value)}**."
        )
        insights.append(f"{region} has the {direction} regional {metric_name}.")
        records.append({
            "metric": f"{direction.title()} regional {metric_name}",
            "Region": region,
            metric_name.title(): value,
        })

    return {
        "answer": " ".join(lines),
        "data": records,
        "insight": " ".join(insights),
    }


# =========================================================
# MONTH/YEAR COMPARISONS
# =========================================================

def comparison_result(
    first_label: str,
    second_label: str,
    metric_name: str,
    first_value: float,
    second_value: float,
    first_count: int,
    second_count: int,
) -> dict[str, Any]:
    records = [
        {
            "period": first_label, "metric": metric_name,
            "total": first_value if first_count else None,
            "valid_records": first_count,
        },
        {
            "period": second_label, "metric": metric_name,
            "total": second_value if second_count else None,
            "valid_records": second_count,
        },
    ]

    if not first_count or not second_count:
        missing = []
        if not first_count:
            missing.append(first_label)
        if not second_count:
            missing.append(second_label)
        return {
            "answer": (
                f"No valid {metric_name} values were found for "
                f"{', '.join(missing)}."
            ),
            "data": records,
            "insight": None,
        }

    difference = second_value - first_value
    records.append({
        "metric": f"Difference in {metric_name}",
        "value": difference,
    })

    if difference > 0:
        insight = (
            f"{metric_name.capitalize()} increased by "
            f"{format_number(difference)} from {first_label} to {second_label}."
        )
    elif difference < 0:
        insight = (
            f"{metric_name.capitalize()} decreased by "
            f"{format_number(abs(difference))} from {first_label} to {second_label}."
        )
    else:
        insight = f"{metric_name.capitalize()} was unchanged between the two periods."

    if first_value != 0:
        percentage = difference / abs(first_value) * 100
        percentage_text = f" Percentage change: {percentage:+.2f}%."
    else:
        percentage_text = (
            f" Percentage change cannot be calculated because "
            f"{first_label} has a value of zero."
        )

    return {
        "answer": (
            f"Total {metric_name} in {first_label} was "
            f"**{format_number(first_value)}**. Total {metric_name} in "
            f"{second_label} was **{format_number(second_value)}**. "
            f"The difference ({second_label} minus {first_label}) was "
            f"**{format_number(difference)}**. {insight}{percentage_text}"
        ),
        "data": records,
        "insight": insight,
    }




def answer_month_by_month_year_comparison(
    df: pd.DataFrame,
    question: str,
    columns: dict[str, str | None],
) -> dict[str, Any] | None:
    """Compare requested metrics for each calendar month across two years."""
    asks_monthly = bool(re.search(
        r"\b(every month|each month|month by month|monthly comparison|for all months)\b",
        question, re.I,
    ))
    years = re.findall(r"\b(19\d{2}|20\d{2})\b", question)
    if not asks_monthly or len(years) < 2:
        return None

    first_year, second_year = int(years[0]), int(years[1])
    metrics = requested_metrics(question, columns)
    if not metrics:
        metrics = [(name, columns.get(name)) for name in ("revenue", "profit") if columns.get(name)]
    if not metrics:
        return None

    dates = prepare_date_series(df, columns.get("date"))
    if dates is None:
        return {"answer": "I can't compare the months because a usable date column was not found.", "data": [], "insight": None}

    month_names = list(MONTHS.keys())
    records: list[dict[str, Any]] = []
    lines: list[str] = []
    for metric_name, metric_column in metrics:
        if not metric_column or metric_column not in df.columns:
            return missing_metric_column_response(metric_name)
        values = numeric_series(df[metric_column])
        for month_number, month_name in enumerate(month_names, start=1):
            first_values = values.loc[(dates.dt.year == first_year) & (dates.dt.month == month_number)].dropna()
            second_values = values.loc[(dates.dt.year == second_year) & (dates.dt.month == month_number)].dropna()
            first_total = float(first_values.sum()) if not first_values.empty else None
            second_total = float(second_values.sum()) if not second_values.empty else None
            difference = (second_total - first_total) if first_total is not None and second_total is not None else None
            percentage = (difference / abs(first_total) * 100) if difference is not None and first_total not in (None, 0) else None
            records.append({"month": month_name, "metric": metric_name, f"{first_year}": first_total, f"{second_year}": second_total, "difference": difference, "percentage_change": percentage, f"{first_year}_valid_records": int(first_values.count()), f"{second_year}_valid_records": int(second_values.count())})
            if difference is None:
                lines.append(f"{month_name.capitalize()} {metric_name}: insufficient valid data to compare {first_year} and {second_year}.")
            else:
                direction = "increased" if difference > 0 else "decreased" if difference < 0 else "was unchanged"
                pct = f" ({percentage:+.2f}%)" if percentage is not None else " (percentage change unavailable because the earlier value is zero)"
                lines.append(f"{month_name.capitalize()} {metric_name}: {first_year} **{format_number(first_total)}**; {second_year} **{format_number(second_total)}**; {direction} by **{format_number(abs(difference))}**{pct}.")

    return {"answer": "Month-by-month comparison:\n\n" + "\n\n".join(lines), "data": records, "insight": f"Compared {', '.join(name for name, _ in metrics)} for each month of {first_year} and {second_year}.", "rows_analyzed": len(df), "periods_returned": 12}


def answer_revenue_decline_diagnosis(
    df: pd.DataFrame,
    question: str,
    columns: dict[str, str | None],
) -> dict[str, Any] | None:
    """Explain observed revenue declines and identify contributing groups."""
    asks_why = bool(re.search(
        r"\b(why|explain|reason|cause|driver|drivers)\b",
        question,
        re.I,
    ))
    asks_revenue = bool(re.search(
        r"\b(revenue|sales|turnover)\b",
        question,
        re.I,
    ))
    asks_decline = bool(re.search(
        r"\b(decrease|decreased|decreasing|decline|declined|"
        r"dropping|dropped|drop|fall|fell|falling|down|reduce|reduced)\b",
        question,
        re.I,
    ))

    if not (asks_why and asks_revenue and asks_decline):
        return None

    date_col = columns.get("date")
    revenue_col = columns.get("revenue")

    if not date_col or not revenue_col:
        return {
            "answer": (
                "I can't investigate the revenue decline because the dataset "
                "needs a usable date column and revenue column."
            ),
            "data": [],
            "insight": None,
            "rows_analyzed": len(df),
        }

    dates = prepare_date_series(df, date_col)
    if dates is None:
        return {
            "answer": "I couldn't interpret the dataset's date column.",
            "data": [],
            "insight": None,
            "rows_analyzed": len(df),
        }

    work = pd.DataFrame({
        "_date": dates,
        "_revenue": numeric_series(df[revenue_col]),
    }).dropna()

    if work.empty:
        return {
            "answer": "There are no valid dated revenue values to analyze.",
            "data": [],
            "insight": None,
            "rows_analyzed": len(df),
        }

    # Aggregate revenue by calendar month.
    work["_month"] = work["_date"].dt.to_period("M")
    monthly = work.groupby("_month")["_revenue"].sum().sort_index()

    if len(monthly) < 2:
        return {
            "answer": (
                "At least two months of dated revenue data are needed "
                "to investigate a monthly decline."
            ),
            "data": [],
            "insight": None,
            "rows_analyzed": len(df),
        }

    # Compare consecutive months and find the largest observed decline.
    changes = monthly.diff().dropna()
    declines = changes[changes < 0]

    if declines.empty:
        previous_period = str(monthly.index[-2])
        latest_period = str(monthly.index[-1])
        return {
            "answer": (
                f"Revenue did not decrease between any consecutive months "
                f"in the available data. The latest comparison was "
                f"{previous_period} ({format_number(monthly.iloc[-2])}) "
                f"versus {latest_period} ({format_number(monthly.iloc[-1])}). "
                "If you meant a particular period, specify the months to compare."
            ),
            "data": [
                {"month": str(period), "revenue": float(value)}
                for period, value in monthly.items()
            ],
            "insight": "No consecutive-month revenue decline was detected.",
            "rows_analyzed": len(df),
        }

    decline_period = declines.idxmin()
    period_position = monthly.index.get_loc(decline_period)
    previous_period = monthly.index[period_position - 1]

    previous_revenue = float(monthly.loc[previous_period])
    current_revenue = float(monthly.loc[decline_period])
    difference = current_revenue - previous_revenue
    percentage = (
        difference / abs(previous_revenue) * 100
        if previous_revenue != 0 else None
    )

    records: list[dict[str, Any]] = [
        {
            "month": str(previous_period),
            "revenue": previous_revenue,
        },
        {
            "month": str(decline_period),
            "revenue": current_revenue,
        },
        {
            "metric": "Revenue change",
            "difference": difference,
            "percentage_change": percentage,
        },
    ]

    lines = [
        f"The largest consecutive-month revenue decline was from "
        f"{previous_period} to {decline_period}.",
        f"Revenue changed from {format_number(previous_revenue)} to "
        f"{format_number(current_revenue)}, a decrease of "
        f"{format_number(abs(difference))}"
        + (
            f" ({abs(percentage):.2f}%)."
            if percentage is not None else "."
        ),
    ]

    # Find the largest negative contributors by region, product, or category.
    for group_key in ("region", "product", "category"):
        group_col = columns.get(group_key)
        if not group_col:
            continue

        subset = work.copy()
        subset["_group"] = df.loc[subset.index, group_col].astype("string")

        first_values = (
            subset.loc[subset["_date"].dt.to_period("M") == previous_period]
            .dropna(subset=["_group"])
            .groupby("_group")["_revenue"]
            .sum()
        )
        second_values = (
            subset.loc[subset["_date"].dt.to_period("M") == decline_period]
            .dropna(subset=["_group"])
            .groupby("_group")["_revenue"]
            .sum()
        )

        comparison = pd.concat(
            [
                first_values.rename("previous"),
                second_values.rename("current"),
            ],
            axis=1,
        ).fillna(0)

        if comparison.empty:
            continue

        comparison["change"] = comparison["current"] - comparison["previous"]
        negative = comparison[comparison["change"] < 0].sort_values("change")

        for group, row in negative.head(3).iterrows():
            records.append({
                "analysis": "revenue_decline_contributor",
                "group_type": group_key,
                "group": str(group),
                "previous_revenue": float(row["previous"]),
                "current_revenue": float(row["current"]),
                "revenue_change": float(row["change"]),
            })

        if not negative.empty:
            details = ", ".join(
                f"{name} ({format_number(row['change'])})"
                for name, row in negative.head(3).iterrows()
            )
            lines.append(
                f"Largest negative contributors by {group_key}: {details}."
            )
            break

    lines.append(
        "These figures show where revenue fell, not the proven business "
        "cause. Pricing, demand, promotions, stock availability, and other "
        "operational data may be needed to explain why."
    )

    return {
        "answer": "\n\n".join(lines),
        "data": records,
        "insight": (
            "The identified groups are contributors to the observed revenue "
            "change; the analysis does not establish causation."
        ),
        "rows_analyzed": len(df),
    }


def answer_profit_decline_diagnosis(
    df: pd.DataFrame,
    question: str,
    columns: dict[str, str | None],
) -> dict[str, Any] | None:
    """Analyze profit changes across two months and available business groups."""

    asks_why = bool(
        re.search(
            r"\b(why|explain|reason|cause|driver|drivers)\b",
            question,
            re.I,
        )
    )
    asks_profit = bool(
        re.search(r"\b(profit|profitability|margin)\b", question, re.I)
    )

    if not (asks_why and asks_profit):
        return None

    dates = prepare_date_series(df, columns.get("date"))
    profit_col = columns.get("profit")

    if dates is None or not profit_col:
        return {
            "answer": (
                "I can't analyze the profit change because a usable date "
                "or profit column was not found."
            ),
            "data": [],
            "insight": None,
            "rows_analyzed": len(df),
        }

    # Detect explicitly requested months.
    pattern = (
        r"\b(january|february|march|april|may|june|july|august|"
        r"september|october|november|december)\s+(\d{4})\b"
    )
    matches = list(re.finditer(pattern, question, re.I))
    explicit_periods = len(matches) >= 2

    if explicit_periods:
        first, second = matches[:2]

        first, second = sorted(
            (first, second),
            key=lambda match: (
                int(match.group(2)),
                MONTHS[match.group(1).lower()],
            ),
        )

        first_month = MONTHS[first.group(1).lower()]
        first_year = int(first.group(2))
        second_month = MONTHS[second.group(1).lower()]
        second_year = int(second.group(2))

        first_label = f"{first.group(1).capitalize()} {first_year}"
        second_label = f"{second.group(1).capitalize()} {second_year}"

    else:
        valid_dates = dates.dropna()

        if valid_dates.empty:
            return {
                "answer": "I couldn't find valid dates to compare profit by month.",
                "data": [],
                "insight": None,
                "rows_analyzed": len(df),
            }

        available_months = sorted(
            valid_dates.dt.to_period("M").unique()
        )

        if len(available_months) < 2:
            return {
                "answer": (
                    "There aren't at least two distinct months in the dataset "
                    "to compare profit changes."
                ),
                "data": [],
                "insight": None,
                "rows_analyzed": len(df),
            }

        first_period, second_period = available_months[-2:]

        first_year, first_month = first_period.year, first_period.month
        second_year, second_month = second_period.year, second_period.month

        first_label = str(first_period)
        second_label = str(second_period)

    first_mask = (
        (dates.dt.year == first_year)
        & (dates.dt.month == first_month)
    )
    second_mask = (
        (dates.dt.year == second_year)
        & (dates.dt.month == second_month)
    )

    records: list[dict[str, Any]] = []
    lines: list[str] = []
    metric_changes: dict[str, dict[str, float | None]] = {}

    # Compare overall business metrics.
    for metric in ("revenue", "profit", "quantity"):
        col = columns.get(metric)

        if not col:
            continue

        values = numeric_series(df[col])
        a = values.loc[first_mask].dropna()
        b = values.loc[second_mask].dropna()

        if a.empty or b.empty:
            continue

        av = float(a.sum())
        bv = float(b.sum())
        diff = bv - av
        pct = diff / abs(av) * 100 if av != 0 else None

        metric_changes[metric] = {
            "first": av,
            "second": bv,
            "difference": diff,
            "percentage_change": pct,
        }

        records.extend([
            {
                "analysis": "period_metric",
                "metric": metric,
                "period": first_label,
                "total": av,
                "valid_records": int(a.count()),
            },
            {
                "analysis": "period_metric",
                "metric": metric,
                "period": second_label,
                "total": bv,
                "valid_records": int(b.count()),
            },
            {
                "analysis": "metric_change",
                "metric": metric,
                "difference": diff,
                "percentage_change": pct,
            },
        ])

        if diff < 0:
            direction = "decreased"
        elif diff > 0:
            direction = "increased"
        else:
            direction = "remained unchanged"

        if diff == 0:
            lines.append(
                f"{metric.capitalize()} {direction} at "
                f"**{format_number(bv)}**."
            )
        else:
            pct_text = (
                f" ({abs(pct):.2f}%)"
                if pct is not None
                else ""
            )
            lines.append(
                f"{metric.capitalize()} {direction} from "
                f"**{format_number(av)}** to **{format_number(bv)}**, "
                f"a change of **{format_number(abs(diff))}**"
                f"{pct_text}."
            )
    
    # Compare profit margins across the two selected months.
    revenue_change = metric_changes.get("revenue")
    profit_change = metric_changes.get("profit")

    if revenue_change and profit_change:
        first_revenue = revenue_change["first"]
        second_revenue = revenue_change["second"]
        first_profit = profit_change["first"]
        second_profit = profit_change["second"]

        # Margin is undefined when revenue is zero.
        if first_revenue != 0 and second_revenue != 0:
            first_margin = first_profit / first_revenue * 100
            second_margin = second_profit / second_revenue * 100
            margin_change = second_margin - first_margin

            records.append({
                "analysis": "profit_margin_comparison",
                "first_period": first_label,
                "second_period": second_label,
                "first_profit_margin_pct": first_margin,
                "second_profit_margin_pct": second_margin,
                "change_percentage_points": margin_change,
            })

            if margin_change < 0:
                margin_direction = "decreased"
            elif margin_change > 0:
                margin_direction = "increased"
            else:
                margin_direction = "remained unchanged"

            lines.append(
                f"Profit margin {margin_direction} from "
                f"**{first_margin:.2f}%** in {first_label} to "
                f"**{second_margin:.2f}%** in {second_label}, "
                f"a change of **{abs(margin_change):.2f} percentage points**."
            )
        else:
            lines.append(
                "Profit margin comparison was unavailable because revenue "
                "was zero in at least one of the selected months."
            )

    # Compare group profit while distinguishing missing activity.
    for group_key in ("category", "region", "product"):
        group_col = columns.get(group_key)

        if not group_col:
            continue

        first_group_values = df.loc[first_mask, group_col].astype("string")
        second_group_values = df.loc[second_mask, group_col].astype("string")

        first_present = set(first_group_values.dropna().unique())
        second_present = set(second_group_values.dropna().unique())

        first_work = pd.DataFrame({
            "group": first_group_values,
            "profit": numeric_series(df.loc[first_mask, profit_col]),
        })
        second_work = pd.DataFrame({
            "group": second_group_values,
            "profit": numeric_series(df.loc[second_mask, profit_col]),
        })

        first_groups = (
            first_work.dropna(subset=["group", "profit"])
            .groupby("group")["profit"]
            .sum()
        )
        second_groups = (
            second_work.dropna(subset=["group", "profit"])
            .groupby("group")["profit"]
            .sum()
        )

        # Report product activity counts separately from profit changes.
        if group_key == "product":
            common_products = first_present & second_present
            first_only_products = first_present - second_present
            second_only_products = second_present - first_present

            activity_summary = {
                "analysis": "product_activity_summary",
                "first_period": first_label,
                "second_period": second_label,
                "products_in_both_periods": len(common_products),
                "products_only_in_first_period": len(first_only_products),
                "products_only_in_second_period": len(second_only_products),
                "first_period_unique_products": len(first_present),
                "second_period_unique_products": len(second_present),
            }
            records.append(activity_summary)

            lines.append(
                f"Product activity: **{len(common_products)}** products "
                f"were recorded in both months, "
                f"**{len(first_only_products)}** only in {first_label}, "
                f"and **{len(second_only_products)}** only in {second_label}."
            )

        # Groups absent from the second month are not assigned zero profit.
        missing_later = sorted(
            first_present - second_present,
            key=lambda name: str(name),
        )

        if missing_later:
            examples = ", ".join(
                str(name) for name in missing_later[:3]
            )
            extra_count = len(missing_later) - 3

            message = (
                f"No {group_key} records were found in {second_label} "
                f"for: {examples}"
            )
            if extra_count > 0:
                message += f", and {extra_count} more"

            lines.append(
                message
                + ". This indicates missing recorded activity, not proof "
                "of zero profit or a business loss."
            )

        # Compare only groups with numeric profit totals in both months.
        joined = pd.concat(
            [
                first_groups.rename("first_profit"),
                second_groups.rename("second_profit"),
            ],
            axis=1,
        ).dropna(subset=["first_profit", "second_profit"])

        if joined.empty:
            if not missing_later:
                lines.append(
                    f"Insufficient profit data was available to compare "
                    f"{group_key} values across both months."
                )
            continue

        joined["difference"] = (
            joined["second_profit"] - joined["first_profit"]
        )

        declines = joined[
            joined["difference"] < 0
        ].sort_values("difference")

        if declines.empty:
            lines.append(
                f"No comparable {group_key} with numeric profit totals "
                f"showed a decline between {first_label} and {second_label}."
            )
            continue

        top_declines = declines.head(3)

        for group_name, row in top_declines.iterrows():
            records.append({
                "analysis": "group_profit_change",
                "group_type": group_key,
                "group": str(group_name),
                "first_period_profit": float(row["first_profit"]),
                "second_period_profit": float(row["second_profit"]),
                "difference": float(row["difference"]),
            })

        details = ", ".join(
            f"{name} (-{format_number(abs(row['difference']))})"
            for name, row in top_declines.iterrows()
        )

        lines.append(
            f"Largest {group_key} profit declines among comparable groups: "
            f"{details}."
        )

    if not lines:
        return {
            "answer": (
                "There are not enough valid numeric values in the selected "
                "periods to analyze the profit change."
            ),
            "data": [],
            "insight": None,
            "rows_analyzed": len(df),
        }

    if explicit_periods:
        heading = (
            f"Profit analysis for {first_label} "
            f"versus {second_label}:"
        )
    else:
        heading = (
            "Profit analysis for the two latest available months: "
            f"{first_label} versus {second_label}."
        )

    # Add a concise summary of the overall profit direction.
    profit_change = metric_changes.get("profit")

    if profit_change:
        profit_diff = profit_change["difference"]
        profit_pct = profit_change["percentage_change"]

        if profit_diff < 0:
            summary = (
                f"Overall profit decreased by "
                f"{format_number(abs(profit_diff))}"
            )
        elif profit_diff > 0:
            summary = (
                f"Overall profit increased by "
                f"{format_number(abs(profit_diff))}"
            )
        else:
            summary = "Overall profit remained unchanged"

        if profit_pct is not None and profit_diff != 0:
            summary += f" ({abs(profit_pct):.2f}%)"

        lines.insert(0, summary + ".")

    answer = (
        heading
        + "\n\n"
        + "\n\n".join(lines)
        + "\n\nThese figures show observed changes, not proven business causes. "
        "They help identify when profit changed and which comparable groups "
        "had lower profit. Missing group records do not establish that profit "
        "was zero or that a loss occurred. Additional information about "
        "pricing, costs, demand, discounts, and operations may be needed "
        "to explain the underlying reasons."
    )

    return {
        "answer": answer,
        "data": records,
        "insight": (
            "Use the period metrics, product activity counts, and comparable "
            "group-level profit changes as diagnostic clues. Missing group "
            "records are reported separately; the analysis does not establish "
            "causation."
        ),
        "rows_analyzed": len(df),
    }



def generate_business_recommendations(
    analysis_result: dict[str, Any],
) -> dict[str, Any]:
    """Generate evidence-based recommendations from business analysis."""

    records = analysis_result.get("data", [])
    recommendations: list[dict[str, Any]] = []

    metrics: dict[str, dict[str, Any]] = {}
    margin_analysis = None
    group_changes: list[dict[str, Any]] = []

    total_revenue = None
    total_profit = None
    profit_margin = None
    highest_profit_category = None
    lowest_profit_category = None
    lowest_profit_product = None
    lowest_revenue_region = None

    # Collect evidence from the available analysis records.
    for record in records:
        if not isinstance(record, dict):
            continue

        analysis_type = record.get("analysis")
        metric_name = str(record.get("metric", "")).lower()

        if analysis_type == "metric_change":
            metrics[metric_name] = record

        elif analysis_type == "profit_margin_comparison":
            margin_analysis = record

        elif analysis_type == "group_profit_change":
            group_changes.append(record)

        # Overall metrics
        if metric_name == "total revenue":
            total_revenue = record.get("value")

        elif metric_name == "total profit":
            total_profit = record.get("value")

        elif metric_name == "profit margin":
            profit_margin = record.get("value")

        # Grouped results
        if analysis_type == "Highest-profit category":
            highest_profit_category = record

        elif analysis_type == "Lowest-profit category":
            lowest_profit_category = record

        elif analysis_type == "Lowest-profit product":
            lowest_profit_product = record

        elif analysis_type == "Lowest-revenue region":
            lowest_revenue_region = record

        # Also support differently capitalized analysis labels.
        label = str(analysis_type or "").lower()

        if label == "highest-profit category":
            highest_profit_category = record
        elif label == "lowest-profit category":
            lowest_profit_category = record
        elif label == "lowest-profit product":
            lowest_profit_product = record
        elif label == "lowest-revenue region":
            lowest_revenue_region = record

    def add_recommendation(
        title: str,
        action: str,
        evidence: str,
        priority: str = "Medium",
    ) -> None:
        recommendations.append({
            "title": title,
            "action": action,
            "evidence": evidence,
            "priority": priority,
        })

    # 1. Investigate declining profit margins.
    if margin_analysis:
        margin_change = margin_analysis.get(
            "change_percentage_points"
        )

        if margin_change is not None and margin_change < 0:
            add_recommendation(
                title="Investigate the declining profit margin",
                action=(
                    "Compare product-level margins, discounts, selling "
                    "prices, and costs across both periods. Prioritize "
                    "products with the largest margin declines."
                ),
                evidence=(
                    f"Profit margin declined by "
                    f"{abs(margin_change):.2f} percentage points."
                ),
                priority="High",
            )

    # 2. Check when revenue grows but profit falls.
    revenue_change = metrics.get("revenue")
    profit_change = metrics.get("profit")

    if revenue_change and profit_change:
        revenue_difference = revenue_change.get("difference")
        profit_difference = profit_change.get("difference")

        if (
            revenue_difference is not None
            and profit_difference is not None
            and revenue_difference > 0
            and profit_difference < 0
        ):
            add_recommendation(
                title="Investigate profit despite revenue growth",
                action=(
                    "Break down revenue and profit by product and category. "
                    "Check for lower-margin sales, increased discounts, "
                    "and rising costs."
                ),
                evidence=(
                    "Revenue increased while overall profit decreased."
                ),
                priority="High",
            )

    # 3. Review groups with the largest profit declines.
    if group_changes:
        largest_decline = min(
            group_changes,
            key=lambda item: item.get("difference", 0),
        )

        group_type = largest_decline.get("group_type", "group")
        group_name = largest_decline.get("group", "Unknown")
        difference = largest_decline.get("difference", 0)

        if difference < 0:
            add_recommendation(
                title=f"Review the {group_type} profit decline",
                action=(
                    f"Investigate sales volume, pricing, discounts, costs, "
                    f"and product mix for {group_name}. Compare transactions "
                    f"across both periods before deciding on corrective action."
                ),
                evidence=(
                    f"{str(group_type).capitalize()} '{group_name}' had "
                    f"a profit change of {difference:,.2f}."
                ),
                priority="High",
            )

    # 4. General recommendations based on overall business metrics.
    if total_revenue is not None and total_profit is not None:
        if profit_margin is None and float(total_revenue) != 0:
            profit_margin = (
                float(total_profit) / float(total_revenue)
            ) * 100

        margin_text = (
            f"{float(profit_margin):.2f}%"
            if profit_margin is not None
            else "unavailable"
        )

        add_recommendation(
            title="Monitor and protect profit margins",
            action=(
                "Track revenue, profit, margin, discounts, and operating "
                "costs regularly. Compare results over time to identify "
                "where profitability is improving or declining."
            ),
            evidence=(
                f"Total revenue is {float(total_revenue):,.2f} and "
                f"total profit is {float(total_profit):,.2f}. "
                f"Profit margin is {margin_text}."
            ),
            priority="Medium",
        )

    if lowest_profit_category:
        category = lowest_profit_category.get("Category", "Unknown")
        profit = lowest_profit_category.get("Profit")

        add_recommendation(
            title=f"Investigate the {category} category",
            action=(
                "Review its product mix, sales volume, pricing, discounts, "
                "and costs. Compare individual products before deciding "
                "whether to change prices or promotions."
            ),
            evidence=(
                f"{category} has the lowest category profit"
                + (
                    f" at {float(profit):,.2f}."
                    if profit is not None
                    else "."
                )
            ),
            priority="High",
        )

    if lowest_profit_product:
        product = lowest_profit_product.get("Product", "Unknown")
        profit = lowest_profit_product.get("Profit")

        add_recommendation(
            title=f"Review profitability of {product}",
            action=(
                "Examine unit costs, selling prices, discount levels, "
                "and sales volume. Determine whether the product's "
                "margin can be improved before changing its promotion."
            ),
            evidence=(
                f"{product} has the lowest product profit"
                + (
                    f" at {float(profit):,.2f}."
                    if profit is not None
                    else "."
                )
            ),
            priority="Medium",
        )

    if lowest_revenue_region:
        region = lowest_revenue_region.get("Region", "Unknown")
        revenue = lowest_revenue_region.get("Revenue")

        add_recommendation(
            title=f"Review sales performance in {region}",
            action=(
                "Compare demand, product mix, order volume, and sales "
                "trends with stronger regions before deciding whether "
                "marketing or other investment is justified."
            ),
            evidence=(
                f"{region} has the lowest regional revenue"
                + (
                    f" at {float(revenue):,.2f}."
                    if revenue is not None
                    else "."
                )
            ),
            priority="Medium",
        )

    # Remove duplicate recommendation titles while preserving order.
    unique_recommendations = []
    seen_titles = set()

    for item in recommendations:
        title_key = item["title"].strip().lower()

        if title_key not in seen_titles:
            seen_titles.add(title_key)
            unique_recommendations.append(item)

    recommendations = unique_recommendations

    if not recommendations:
        return {
            "answer": (
                "I couldn't generate a specific recommendation from the "
                "available analysis. More detailed profit, pricing, cost, "
                "or product-level information may be needed."
            ),
            "recommendations": [],
            "insight": (
                "Recommendations require measurable findings that support "
                "a practical next step."
            ),
        }

    answer_lines = [
        "**Recommended actions to improve profitability**"
    ]

    for index, item in enumerate(recommendations, start=1):
        answer_lines.append(
            f"{index}. **{item['title']}** "
            f"(Priority: {item['priority']})\n"
            f"   Action: {item['action']}\n"
            f"   Evidence: {item['evidence']}"
        )

    return {
        "answer": "\n\n".join(answer_lines),
        "recommendations": recommendations,
        "insight": (
            "Recommendations are based on the available business metrics. "
            "Validate the underlying causes before taking action."
        ),
    }


def answer_multi_metric_period_comparison(
    df: pd.DataFrame,
    question: str,
    columns: dict[str, str | None],
) -> dict[str, Any] | None:
    """Compare every explicitly requested metric across two months or years."""
    comparison_requested = bool(re.search(
        r"\b(compare|comparison|difference|differ|versus|vs\.?|between|change|higher|lower)\b",
        question, re.I,
    ))
    if not comparison_requested:
        return None

    metrics = requested_metrics(question, columns)
    if len(metrics) < 2:
        return None

    month_pattern = (
        r"\b(january|february|march|april|may|june|july|august|"
        r"september|october|november|december)\s+(\d{4})\b"
    )
    month_matches = list(re.finditer(month_pattern, question, re.I))
    years = re.findall(r"\b(19\d{2}|20\d{2})\b", question)

    if len(month_matches) >= 2:
        first, second = month_matches[:2]
        first_month, first_year = MONTHS[first.group(1).lower()], int(first.group(2))
        second_month, second_year = MONTHS[second.group(1).lower()], int(second.group(2))
        first_label = f"{first.group(1).capitalize()} {first_year}"
        second_label = f"{second.group(1).capitalize()} {second_year}"
        dates = prepare_date_series(df, columns.get("date"))
        if dates is None:
            return {
                "answer": "I can't compare these periods because a usable date column was not found.",
                "data": [], "insight": None,
            }

        def select_period(month: int, year: int) -> pd.Series:
            return (dates.dt.month == month) & (dates.dt.year == year)

        first_mask = select_period(first_month, first_year)
        second_mask = select_period(second_month, second_year)
    elif len(years) >= 2:
        first_year, second_year = int(years[0]), int(years[1])
        first_label, second_label = str(first_year), str(second_year)
        dates = prepare_date_series(df, columns.get("date"))
        if dates is None:
            return {
                "answer": "I can't compare these years because a usable date column was not found.",
                "data": [], "insight": None,
            }
        first_mask = dates.dt.year == first_year
        second_mask = dates.dt.year == second_year
    else:
        return None

    records: list[dict[str, Any]] = []
    lines: list[str] = []
    insights: list[str] = []

    for metric_name, metric_column in metrics:
        if not metric_column:
            return missing_metric_column_response(metric_name)

        values = numeric_series(df[metric_column])
        first_values = values.loc[first_mask].dropna()
        second_values = values.loc[second_mask].dropna()
        first_value = float(first_values.sum()) if not first_values.empty else 0.0
        second_value = float(second_values.sum()) if not second_values.empty else 0.0

        records.extend([
            {"period": first_label, "metric": metric_name, "total": first_value if len(first_values) else None, "valid_records": int(first_values.count())},
            {"period": second_label, "metric": metric_name, "total": second_value if len(second_values) else None, "valid_records": int(second_values.count())},
        ])

        if first_values.empty or second_values.empty:
            missing = []
            if first_values.empty:
                missing.append(first_label)
            if second_values.empty:
                missing.append(second_label)
            lines.append(f"No valid {metric_name} values were found for {', '.join(missing)}.")
            continue

        difference = second_value - first_value
        records.append({"metric": f"Difference in {metric_name}", "value": difference})
        if first_value != 0:
            percentage = difference / abs(first_value) * 100
            pct_text = f" Percentage change: {percentage:+.2f}%."
        else:
            pct_text = f" Percentage change cannot be calculated because {first_label} has a value of zero."

        if difference > 0:
            direction = "increased"
        elif difference < 0:
            direction = "decreased"
        else:
            direction = "was unchanged"

        lines.append(
            f"Total {metric_name} in {first_label} was **{format_number(first_value)}**; "
            f"in {second_label}, it was **{format_number(second_value)}**. "
            f"Difference ({second_label} minus {first_label}): **{format_number(difference)}**; "
            f"{metric_name.capitalize()} {direction}.{pct_text}"
        )
        insights.append(f"{metric_name.capitalize()} {direction} by {format_number(abs(difference))}.")

    return {
        "answer": "\n\n".join(lines),
        "data": records,
        "insight": " ".join(insights) if insights else None,
        "rows_analyzed": len(df),
    }


def answer_month_comparison(
    df: pd.DataFrame,
    question: str,
    columns: dict[str, str | None],
) -> dict[str, Any] | None:
    month_pattern = (
        r"\b(january|february|march|april|may|june|july|august|"
        r"september|october|november|december)\b"
    )

    comparison_pattern = (
        r"\b(compare|comparison|difference|differ|versus|vs|between|"
        r"change|higher|lower)\b"
    )

    if not re.search(comparison_pattern, question, re.I):
        return None

    # Find month names, optionally followed by a year.
    month_year_pattern = month_pattern + r"(?:\s+(\d{4}))?"
    matches = list(re.finditer(month_year_pattern, question, re.I))

    if len(matches) < 2:
        return None

    first, second = matches[:2]

    first_month_name = first.group(1).lower()
    second_month_name = second.group(1).lower()

    first_month = MONTHS[first_month_name]
    second_month = MONTHS[second_month_name]

    first_year = int(first.group(2)) if first.group(2) else None
    second_year = int(second.group(2)) if second.group(2) else None

    metric_name, metric_column = find_requested_metric(question, columns)

    if not metric_column:
        return missing_metric_column_response(
            metric_name or "requested metric"
        )

    dates = prepare_date_series(df, columns.get("date"))

    if dates is None:
        return {
            "answer": (
                "I can't compare these periods because a usable date "
                "column was not found."
            ),
            "data": [],
            "insight": None,
        }

    values = numeric_series(df[metric_column])

    # Infer a common year from the dataset when years are omitted.
    available_years = sorted(
        int(year)
        for year in dates.dropna().dt.year.unique()
    )

    if first_year is None and second_year is None:
        common_years = [
            year
            for year in available_years
            if (
                ((dates.dt.month == first_month) & (dates.dt.year == year))
                .any()
                and
                ((dates.dt.month == second_month) & (dates.dt.year == year))
                .any()
            )
        ]

        if not common_years:
            return {
                "answer": (
                    f"I couldn't find both {first.group(1).capitalize()} "
                    f"and {second.group(1).capitalize()} in the same year "
                    "in the available data."
                ),
                "data": [],
                "insight": None,
            }

        first_year = second_year = common_years[-1]

    elif first_year is None:
        first_year = second_year

    elif second_year is None:
        second_year = first_year

    def calculate(month: int, year: int) -> tuple[float, int]:
        selected = values.loc[
            (dates.dt.month == month) & (dates.dt.year == year)
        ].dropna()

        return float(selected.sum()), int(selected.count())

    first_value, first_count = calculate(first_month, first_year)
    second_value, second_count = calculate(second_month, second_year)

    # Avoid claiming a comparison when one of the periods has no data.
    if first_count == 0 or second_count == 0:
        return {
            "answer": (
                f"I couldn't compare {first.group(1).capitalize()} "
                f"{first_year} with {second.group(1).capitalize()} "
                f"{second_year} because one or both periods have no "
                "valid numeric observations."
            ),
            "data": [],
            "insight": None,
        }

    first_label = f"{first.group(1).capitalize()} {first_year}"
    second_label = f"{second.group(1).capitalize()} {second_year}"

    return comparison_result(
        first_label,
        second_label,
        metric_name or "metric",
        first_value,
        second_value,
        first_count,
        second_count,
    )



def answer_year_comparison(
    df: pd.DataFrame,
    question: str,
    columns: dict[str, str | None],
) -> dict[str, Any] | None:
    years = re.findall(r"\b(19\d{2}|20\d{2})\b", question)

    if len(years) < 2 or not re.search(
        r"\b(compare|comparison|difference|differ|versus|vs\.?|between|change|higher|lower)\b",
        question, re.I,
    ):
        return None

    first_year, second_year = int(years[0]), int(years[1])
    metric_name, metric_column = find_requested_metric(question, columns)

    if not metric_column:
        return missing_metric_column_response(metric_name or "requested metric")

    dates = prepare_date_series(df, columns.get("date"))
    if dates is None:
        return {
            "answer": "I can't compare annual results because a usable date column was not found.",
            "data": [], "insight": None,
        }

    values = numeric_series(df[metric_column])

    def calculate(year: int) -> tuple[float, int]:
        selected = values.loc[dates.dt.year == year].dropna()
        return float(selected.sum()), int(selected.count())

    first_value, first_count = calculate(first_year)
    second_value, second_count = calculate(second_year)

    return comparison_result(
        str(first_year), str(second_year), metric_name or "metric",
        first_value, second_value, first_count, second_count,
    )


# =========================================================
# PERIOD FILTERING
# =========================================================

def filter_by_month(
    df: pd.DataFrame,
    date_column: str | None,
    question: str,
) -> tuple[pd.DataFrame, str | None]:
    # Comparisons must use the full dataset.
    if len(re.findall(MONTH_PATTERN + r"\s+\d{4}", question, re.I)) >= 2:
        return df, None

    match = re.search(MONTH_PATTERN + r"\s*(\d{4})?", question, re.I)
    if not match:
        return df, None

    if not date_column:
        return df, "The question mentions a month, but no recognized date column was found."

    dates = prepare_date_series(df, date_column)
    if dates is None:
        return df, "I couldn't interpret the dataset's date column."

    month = MONTHS[match.group(1).lower()]
    year_text = match.group(2)
    mask = dates.dt.month == month
    label = match.group(1).capitalize()

    if year_text:
        mask &= dates.dt.year == int(year_text)
        label += f" {year_text}"

    filtered = df.loc[mask].copy()
    if filtered.empty:
        return filtered, f"No records were found for {label}."

    return filtered, f"Filtered results for {label}."


def filter_by_year(
    df: pd.DataFrame,
    date_column: str | None,
    question: str,
) -> tuple[pd.DataFrame, str | None]:
    years = re.findall(r"\b(19\d{2}|20\d{2})\b", question)
    if len(set(years)) != 1:
        return df, None

    if not re.search(
        r"\b(in|for|during|year|annual|yearly|trend|month|monthly)\b",
        question, re.I,
    ):
        return df, None

    if not date_column:
        return df, "The question mentions a year, but no recognized date column was found."

    dates = prepare_date_series(df, date_column)
    if dates is None:
        return df, "I couldn't interpret the dataset's date column."

    year = int(years[0])
    filtered = df.loc[dates.dt.year == year].copy()
    if filtered.empty:
        return filtered, f"No records were found for {year}."

    return filtered, f"Filtered results for {year}."


# =========================================================
# MONTH EXTREMES
# =========================================================

def answer_period_extreme(
    df: pd.DataFrame,
    question: str,
    columns: dict[str, str | None],
) -> dict[str, Any] | None:
    if not (
        re.search(r"\bmonth\b", question, re.I)
        and re.search(r"\b(highest|lowest|most|least|top|bottom)\b", question, re.I)
        and re.search(r"\b(profit|revenue|sales|quantity|units)\b", question, re.I)
    ):
        return None

    dates = prepare_date_series(df, columns.get("date"))
    metric_name, metric_column = find_requested_metric(question, columns)

    if not metric_column:
        return missing_metric_column_response(metric_name or "requested metric")
    if dates is None:
        return {
            "answer": "I can't rank months because a usable date column was not found.",
            "data": [], "insight": None,
        }

    working = pd.DataFrame({
        "_date": dates,
        "_metric": numeric_series(df[metric_column]),
    }).dropna()

    years = re.findall(r"\b(19\d{2}|20\d{2})\b", question)
    if len(set(years)) == 1:
        working = working.loc[working["_date"].dt.year == int(years[0])]

    if working.empty:
        return {
            "answer": "No valid metric values were found for the requested period.",
            "data": [], "insight": None,
        }

    working["_month"] = working["_date"].dt.to_period("M").astype(str)
    summary = working.groupby("_month")["_metric"].sum()
    summary = summary.sort_values(ascending=wants_bottom(question))

    period = str(summary.index[0])
    value = float(summary.iloc[0])
    direction = "lowest" if wants_bottom(question) else "highest"

    return {
        "answer": (
            f"The month with the {direction} total {metric_name} "
            f"{'in ' + years[0] if len(set(years)) == 1 else ''} was "
            f"**{period}**, with {metric_name} of **{format_number(value)}**."
        ),
        "data": [{"Month": period, metric_name.title(): value}],
        "insight": f"{period} had the {direction} total {metric_name} among the months analyzed.",
    }


# =========================================================
# EXTREME VALUE ANALYSIS
# =========================================================

def answer_extreme_question(
    df: pd.DataFrame,
    question: str,
    columns: dict[str, str | None],
) -> dict[str, Any] | None:
    low = bool(re.search(
    r"\b(lowest|least|minimum|smallest|bottom|worst|poorest)\b",
    question,
    re.I,
))
    high = bool(re.search(
    r"\b(highest|most|maximum | max |largest|top|best)\b"
    r"|\bperforms?\s+best\b"
    r"|\bperforms?\s+worst\b",
    question,
    re.I,
))

    if not low and not high:
        return None

    if re.search(r"\bmonth\b", question, re.I):
        return None

    metric_name, metric_column = find_requested_metric(question, columns)
    group_name, group_column = find_requested_group(question, columns)

    if not metric_column:
        return missing_metric_column_response(metric_name or "requested metric")
    if not group_column:
        return missing_group_column_response(group_name or "requested grouping")

    limit = asks_for_top_n(question)
    # If the user asks for a single highest/lowest item, return only that item.
    # Return multiple rows only when a top-N/bottom-N count is explicit.
    summary = grouped_metric_records(
        df, group_column, metric_column,
        ascending=low, limit=limit if limit is not None else 1,
    )

    if summary.empty:
        return {
            "answer": f"No valid numeric values were found for {metric_name}.",
            "data": [], "insight": None,
        }

    records = [
        {
            str(group_column): str(row[group_column]),
            metric_name.title(): float(row[metric_column]),
        }
        for _, row in summary.iterrows()
    ]

    first = summary.iloc[0]
    item, value = str(first[group_column]), float(first[metric_column])
    direction = "lowest" if low else "highest"

    if limit and limit > 1:
        answer = (
            f"Here are the {len(records)} {group_name} values ranked by total "
            f"{metric_name}, from {'lowest' if low else 'highest'} to "
            f"{'highest' if low else 'lowest'}."
        )
        insight = (
            f"{item} is the {'lowest' if low else 'highest'} result in this ranking."
        )
    else:
        answer = (
            f"The {direction} total {metric_name} is for **{item}**, "
            f"with {metric_name} of **{format_number(value)}**."
        )
        insight = (
            f"{item} has the {direction} total {metric_name} among the "
            f"available {group_name} values."
        )

    return {"answer": answer, "data": records, "insight": insight}




def answer_average_profit_margin_per_order(
    df: pd.DataFrame,
    question: str,
    columns: dict[str, str | None],
) -> dict[str, Any] | None:
    """Calculate the arithmetic average of individual order profit margins."""

    q = question.lower().strip()

    # Detect average profit margin per order questions.
    asks_average = bool(
        re.search(r"\b(average|avg|mean)\b", q)
    )

    asks_profit_margin = bool(
        re.search(r"\b(profit margin|profitability margin)\b", q)
    )

    asks_per_order = bool(
        re.search(
            r"\b(per order|per each order|for each order|"
            r"for every order|by order|order[- ]wise)\b",
            q,
        )
    )

    if not (asks_average and asks_profit_margin and asks_per_order):
        return None

    total_rows = len(df)

    # Identify required columns.
    revenue_col = columns.get("revenue")
    profit_col = columns.get("profit")

    if not revenue_col or not profit_col:
        missing = []

        if not revenue_col:
            missing.append("revenue")

        if not profit_col:
            missing.append("profit")

        return {
            "answer": (
                "I can't calculate average profit margin per order "
                "because the dataset is missing a recognized "
                + " and ".join(missing)
                + " column."
            ),
            "data": [],
            "insight": None,
            "rows_analyzed": total_rows,
        }

    # Find the Order ID column.
    order_column = next(
        (
            col for col in df.columns
            if str(col).strip().lower().replace("_", " ")
            in {"order id", "order number", "order no", "order"}
        ),
        None,
    )

    if not order_column:
        return {
            "answer": (
                "I can't calculate average profit margin per order "
                "because no recognized Order ID column was found."
            ),
            "data": [],
            "insight": None,
            "rows_analyzed": total_rows,
        }

    # Convert revenue and profit to numeric values.
    revenue = numeric_series(df[revenue_col])
    profit = numeric_series(df[profit_col])

    # Identify valid Order IDs.
    order_ids = df[order_column]

    has_order_id = (
        order_ids.notna()
        & order_ids.astype("string").str.strip().ne("").fillna(False)
    )

    # Identify valid revenue and profit values separately.
    has_valid_revenue = revenue.notna()
    has_valid_profit = profit.notna()

    # A record is valid only when all three fields are valid.
    valid = (
        has_order_id
        & has_valid_revenue
        & has_valid_profit
    )

    # Data-quality counts.
    valid_records = int(valid.sum())

    missing_order_id_records = int((~has_order_id).sum())

    invalid_revenue_records = int(
        (has_order_id & ~has_valid_revenue).sum()
    )

    invalid_profit_records = int(
        (has_order_id & ~has_valid_profit).sum()
    )

    excluded_records = total_rows - valid_records

    working = pd.DataFrame({
        "order_id": order_ids.loc[valid],
        "revenue": revenue.loc[valid],
        "profit": profit.loc[valid],
    })

    if working.empty:
        return {
            "answer": (
                "No valid paired revenue and profit records "
                "were found for order-level margin analysis. "
                f"All **{total_rows:,} records** were excluded."
            ),
            "data": [
                {
                    "metric": "Average profit margin per order",
                    "total_rows": total_rows,
                    "valid_records": 0,
                    "excluded_records": excluded_records,
                    "missing_order_id_records": missing_order_id_records,
                    "invalid_revenue_records": invalid_revenue_records,
                    "invalid_profit_records": invalid_profit_records,
                    "order_count": 0,
                    "orders_excluded_zero_revenue": 0,
                }
            ],
            "insight": (
                "Valid records require a nonblank Order ID "
                "and valid numeric revenue and profit values."
            ),
            "rows_analyzed": total_rows,
        }

    # Aggregate revenue and profit for each individual order.
    order_summary = (
        working.groupby("order_id", dropna=True)
        .agg(
            order_revenue=("revenue", "sum"),
            order_profit=("profit", "sum"),
        )
    )

    # Exclude orders with zero revenue.
    zero_revenue_orders = int(
        order_summary["order_revenue"].eq(0).sum()
    )

    valid_orders = order_summary[
        order_summary["order_revenue"] != 0
    ].copy()

    if valid_orders.empty:
        return {
            "answer": (
                "Average profit margin per order cannot be calculated "
                "because all valid orders have zero total revenue."
            ),
            "data": [
                {
                    "metric": "Average profit margin per order",
                    "total_rows": total_rows,
                    "valid_records": valid_records,
                    "excluded_records": excluded_records,
                    "missing_order_id_records": missing_order_id_records,
                    "invalid_revenue_records": invalid_revenue_records,
                    "invalid_profit_records": invalid_profit_records,
                    "order_count": 0,
                    "orders_excluded_zero_revenue": zero_revenue_orders,
                }
            ],
            "insight": None,
            "rows_analyzed": total_rows,
        }

    # Calculate each order's profit margin.
    order_margins = (
        valid_orders["order_profit"]
        / valid_orders["order_revenue"]
    ) * 100

    # Calculate the unweighted arithmetic average.
    average_margin = float(order_margins.mean())

    order_count = int(order_margins.count())

    return {
        "answer": (
            f"Average profit margin per order is "
            f"**{average_margin:.2f}%** across "
            f"**{order_count:,} orders**. "
            f"Included **{valid_records:,} valid records** "
            f"out of **{total_rows:,} total records**."
        ),
        "data": [
            {
                "metric": "Average profit margin per order",
                "value": round(average_margin, 2),
                "unit": "%",
                "order_count": order_count,
                "total_rows": total_rows,
                "valid_records": valid_records,
                "excluded_records": excluded_records,
                "missing_order_id_records": missing_order_id_records,
                "invalid_revenue_records": invalid_revenue_records,
                "invalid_profit_records": invalid_profit_records,
                "orders_excluded_zero_revenue": zero_revenue_orders,
                "revenue_column": str(revenue_col),
                "profit_column": str(profit_col),
            }
        ],
        "insight": (
            "Each order's profit margin is calculated using its "
            "aggregated profit divided by its aggregated revenue. "
            "The final result is the arithmetic average of individual "
            "order margins, giving each valid order equal weight. "
            "This differs from overall profit margin. "
            "Records with missing Order IDs or invalid revenue "
            "or profit values are excluded."
        ),
        "rows_analyzed": total_rows,
    }



# =========================================================
# PROFIT MARGIN AND OVERALL BUSINESS PERFORMANCE
# =========================================================


def answer_profit_margin(
    df: pd.DataFrame,
    question: str,
    columns: dict[str, str | None],
) -> dict[str, Any] | None:
    """Calculate overall profit margin only when requested."""

    q = question.lower().strip()

    # Identify genuine profit-margin questions.
    asks_margin = bool(
        re.search(
            r"\b("
            r"profit margin|"
            r"profitability margin|"
            r"overall margin|"
            r"margin percentage|"
            r"margin %|"
            r"percentage of total revenue is profit|"
            r"what percentage of total revenue is profit|"
            r"what percent of revenue is profit"
            r")\b",
            q,
        )
    )

    if not asks_margin:
        return None

    total_rows = len(df)

    # Identify required columns.
    revenue_col = columns.get("revenue")
    profit_col = columns.get("profit")

    if not revenue_col or not profit_col:
        missing = []

        if not revenue_col:
            missing.append("revenue")

        if not profit_col:
            missing.append("profit")

        return {
            "answer": (
                "I can't calculate profit margin because the dataset "
                "is missing a recognized "
                + " and ".join(missing)
                + " column."
            ),
            "data": [],
            "insight": None,
            "rows_analyzed": total_rows,
        }

    # Convert revenue and profit values to numeric.
    revenue = numeric_series(df[revenue_col])
    profit = numeric_series(df[profit_col])

    # Identify valid values separately.
    has_valid_revenue = revenue.notna()
    has_valid_profit = profit.notna()

    # A valid paired record must contain both values.
    valid_pairs = has_valid_revenue & has_valid_profit

    valid_revenue_records = int(has_valid_revenue.sum())
    valid_profit_records = int(has_valid_profit.sum())
    valid_paired_records = int(valid_pairs.sum())

    invalid_revenue_records = int((~has_valid_revenue).sum())
    invalid_profit_records = int((~has_valid_profit).sum())

    excluded_records = int((~valid_pairs).sum())

    if valid_paired_records == 0:
        return {
            "answer": (
                "I can't calculate profit margin because there are "
                "no valid paired revenue and profit values."
            ),
            "data": [
                {
                    "metric": "Profit margin data quality",
                    "total_rows": total_rows,
                    "valid_revenue_records": valid_revenue_records,
                    "valid_profit_records": valid_profit_records,
                    "valid_paired_records": 0,
                    "excluded_records": excluded_records,
                    "invalid_revenue_records": invalid_revenue_records,
                    "invalid_profit_records": invalid_profit_records,
                }
            ],
            "insight": (
                "A record is included in the calculation only when "
                "both revenue and profit contain valid numeric values."
            ),
            "rows_analyzed": total_rows,
        }

    # Retain records with both valid revenue and profit.
    paired = pd.DataFrame(
        {
            "revenue": revenue.loc[valid_pairs],
            "profit": profit.loc[valid_pairs],
        }
    )

    # Calculate totals using valid paired records only.
    total_revenue = float(paired["revenue"].sum())
    total_profit = float(paired["profit"].sum())

    if total_revenue == 0:
        return {
            "answer": (
                "I can't calculate profit margin because total revenue "
                "from valid paired records is zero."
            ),
            "data": [
                {
                    "metric": "Profit margin data quality",
                    "total_rows": total_rows,
                    "valid_revenue_records": valid_revenue_records,
                    "valid_profit_records": valid_profit_records,
                    "valid_paired_records": valid_paired_records,
                    "excluded_records": excluded_records,
                    "invalid_revenue_records": invalid_revenue_records,
                    "invalid_profit_records": invalid_profit_records,
                    "total_revenue": round(total_revenue, 2),
                    "total_profit": round(total_profit, 2),
                }
            ],
            "insight": None,
            "rows_analyzed": total_rows,
        }

    # Calculate overall profit margin.
    margin = (total_profit / total_revenue) * 100

    return {
        "answer": (
            f"Overall profit margin is **{margin:.2f}%** "
            f"(total profit {format_number(total_profit)} divided "
            f"by total revenue {format_number(total_revenue)}). "
            f"Included **{valid_paired_records:,} valid records** "
            f"out of **{total_rows:,} total records**."
        ),
        "data": [
            {
                "metric": "Total revenue",
                "value": round(total_revenue, 2),
                "column": str(revenue_col),
            },
            {
                "metric": "Total profit",
                "value": round(total_profit, 2),
                "column": str(profit_col),
            },
            {
                "metric": "Profit margin",
                "value": round(margin, 2),
                "unit": "%",
            },
            {
                "metric": "Data quality",
                "total_rows": total_rows,
                "valid_revenue_records": valid_revenue_records,
                "valid_profit_records": valid_profit_records,
                "valid_paired_records": valid_paired_records,
                "excluded_records": excluded_records,
                "invalid_revenue_records": invalid_revenue_records,
                "invalid_profit_records": invalid_profit_records,
            },
        ],
        "insight": (
            "Profit margin is calculated as total profit divided by "
            "total revenue, multiplied by 100. Only records containing "
            "both valid revenue and profit values are included. "
            "This is a revenue-weighted overall margin, not the "
            "arithmetic average of individual order margins."
        ),
        "rows_analyzed": total_rows,
    }



# =========================================================
# OVERALL BUSINESS PERFORMANCE SUMMARY ANALYSIS
# =========================================================

def answer_business_performance_summary(
    df: pd.DataFrame,
    columns: dict[str, str | None],
) -> dict[str, Any]:
    """Summarize business performance with evidence-based interpretations."""

    records: list[dict[str, Any]] = []
    lines: list[str] = []
    interpretations: list[str] = []

    revenue_col = columns.get("revenue")
    profit_col = columns.get("profit")

    # =========================================================
    # TOTAL REVENUE AND PROFIT ANALYSIS
    # =========================================================

    revenue = numeric_series(df[revenue_col]) if revenue_col else None
    profit = numeric_series(df[profit_col]) if profit_col else None

    total_revenue = None
    total_profit = None

    if revenue is not None and revenue.notna().any():
        total_revenue = float(revenue.sum())

        records.append({
            "metric": "Total revenue",
            "value": round(total_revenue, 2),
        })

        lines.append(
            f"Total revenue is **{format_number(total_revenue)}**."
        )

    if profit is not None and profit.notna().any():
        total_profit = float(profit.sum())

        records.append({
            "metric": "Total profit",
            "value": round(total_profit, 2),
        })

        lines.append(
            f"Total profit is **{format_number(total_profit)}**."
        )

    # =========================================================
    # OVERALL PROFIT MARGIN ANALYSIS
    # =========================================================

    if (
        total_revenue is not None
        and total_profit is not None
    ):
        if total_revenue > 0:
            margin = total_profit / total_revenue * 100

            records.append({
                "metric": "Profit margin",
                "value": round(margin, 2),
                "unit": "%",
            })

            lines.append(
                f"Overall profit margin is **{margin:.2f}%**."
            )

            if margin > 0:
                interpretations.append(
                    f"The calculated profit margin is {margin:.2f}%, "
                    "meaning recorded profit represents this share of "
                    "recorded revenue."
                )
            elif margin < 0:
                interpretations.append(
                    f"The calculated profit margin is {margin:.2f}%, "
                    "indicating that recorded profit is negative "
                    "relative to revenue."
                )
            else:
                interpretations.append(
                    "The calculated profit margin is 0%, meaning "
                    "recorded profit is zero relative to revenue."
                )

        elif total_revenue == 0:
            interpretations.append(
                "Profit margin was not calculated because total "
                "recorded revenue is zero."
            )
        else:
            interpretations.append(
                "Profit margin was not calculated because total "
                "recorded revenue is negative. Check the dataset "
                "before interpreting this financial metric."
            )

    # =========================================================
    # CATEGORY, REGION, AND PRODUCT PERFORMANCE ANALYSIS
    # =========================================================

    group_configs = (
        ("category", "profit", "profit"),
        ("region", "revenue", "revenue"),
        ("product", "profit", "profit"),
    )

    for group_key, metric_key, metric_label in group_configs:
        group_col = columns.get(group_key)
        metric_col = columns.get(metric_key)

        if not group_col or not metric_col:
            continue

        if group_col not in df.columns or metric_col not in df.columns:
            continue

        # -----------------------------------------------------
        # PREPARE VALID GROUP AND METRIC VALUES
        # -----------------------------------------------------

        values = numeric_series(df[metric_col])

        grouped_frame = pd.DataFrame({
            "group": df[group_col].astype("string").str.strip(),
            "value": values,
        })

        grouped_frame = grouped_frame.dropna(
            subset=["group", "value"]
        )

        grouped_frame = grouped_frame[
            grouped_frame["group"] != ""
        ]

        if grouped_frame.empty:
            continue

        # -----------------------------------------------------
        # AGGREGATE AND RANK GROUP PERFORMANCE
        # -----------------------------------------------------

        grouped = (
            grouped_frame
            .groupby("group")["value"]
            .sum()
            .sort_values(ascending=False)
        )

        if grouped.empty:
            continue

        group_label = group_key
        best_name = str(grouped.index[0])
        best_value = float(grouped.iloc[0])

        # -----------------------------------------------------
        # RECORD HIGHEST RECORDED GROUP VALUE
        # -----------------------------------------------------

        lines.append(
            f"Highest recorded {metric_label} by {group_label}: "
            f"**{best_name}** ({format_number(best_value)})."
        )

        records.append({
            "analysis": f"Highest {metric_label} by {group_label}",
            group_label.title(): best_name,
            metric_label.title(): round(best_value, 2),
        })

        # -----------------------------------------------------
        # RECORD LOWEST RECORDED GROUP VALUE
        # -----------------------------------------------------

        if len(grouped) > 1:
            worst_name = str(grouped.index[-1])
            worst_value = float(grouped.iloc[-1])

            lines.append(
                f"Lowest recorded {metric_label} by {group_label}: "
                f"**{worst_name}** ({format_number(worst_value)})."
            )

            records.append({
                "analysis": f"Lowest {metric_label} by {group_label}",
                group_label.title(): worst_name,
                metric_label.title(): round(worst_value, 2),
            })

            # -------------------------------------------------
            # INTERPRET THE OBSERVED DIFFERENCE
            # -------------------------------------------------

            difference = best_value - worst_value

            interpretations.append(
                f"For {group_label + 's' if group_label in ('region', 'product') else 'categories'}, "
                f"**{best_name}** has the "
                f"highest recorded {metric_label}, while "
                f"**{worst_name}** has the lowest. The difference "
                f"between their recorded totals is "
                f"{format_number(difference)}."
            )

    # =========================================================
    # HANDLE DATASETS WITHOUT RECOGNIZED METRICS
    # =========================================================

    if not lines:
        return {
            "answer": (
                "I couldn't summarize business performance because "
                "the dataset has no recognized revenue or profit metrics."
            ),
            "data": [],
            "insight": None,
            "rows_analyzed": len(df),
        }

    # =========================================================
    # BUILD BUSINESS INTERPRETATION
    # =========================================================

    if not interpretations:
        interpretations.append(
            "The available data supports a summary of recorded "
            "financial metrics, but there are not enough valid "
            "results to provide further business interpretations."
        )

    business_insight = " ".join(interpretations)

    # =========================================================
    # BUILD FINAL ANSWER
    # =========================================================

    answer = (
        "**Overall business performance**\n\n"
        + "\n".join(f"- {line}" for line in lines)
        + "\n\n**Business interpretation**\n\n"
        + business_insight
    )

    # =========================================================
    # RETURN BUSINESS PERFORMANCE SUMMARY
    # =========================================================

    return {
        "answer": answer,
        "data": records,
        "insight": business_insight,
        "rows_analyzed": len(df),
    }

# =========================================================
# TOTALS AND AVERAGES
# =========================================================

def answer_total_question(
    df: pd.DataFrame,
    question: str,
    columns: dict[str, str | None],
) -> dict[str, Any] | None:
    q = question.lower()
    average = bool(re.search(r"\b(average|mean)\b", q))
    total = bool(
    re.search(r"\b(total|overall|sum|how much|how many)\b", q)
    or re.search(
        r"\b(what was|what is|show me|tell me)\b.*"
        r"\b(revenue|sales|turnover|profit|profits|quantity|units sold)\b",
        q,
    )
)

    if not average and not total:
        return None

    if re.search(
        r"\b(by|per|each|every|breakdown|grouped|trend|monthly|daily|weekly)\b",
        q,
    ):
        return None

    metric_name, metric_column = find_requested_metric(question, columns)
    if not metric_column:
        return missing_metric_column_response(metric_name or "requested metric")

    values = numeric_series(df[metric_column]).dropna()
    if values.empty:
        return {
            "answer": f"No valid numeric values were found for {metric_name}.",
            "data": [], "insight": None,
        }

    value = float(values.mean() if average else values.sum())
    label = "Average" if average else "Total"

    is_percentage = metric_name == "discount percentage"

    display_value = (
        f"{format_number(value)}%"
        if is_percentage
        else format_number(value)
    )

    return {
        "answer": f"{label} {metric_name} is **{display_value}**.",
        "data": [
            { 
                "metric": label,
                "value": round(value, 2),
                "column": str(metric_column),
                **({"unit": "%"} if is_percentage else {}),
            }
        ],
        "insight": None,
    }


def answer_month_over_month_change(
    df: pd.DataFrame,
    question: str,
    columns: dict[str, str | None],
) -> dict[str, Any] | None:
    """Find months where a metric increased or decreased versus an adjacent month."""

    q = question.lower()

    asks_comparison = bool(re.search(
        r"\b(increase|increased|increasing|decrease|decreased|decreasing|"
        r"rose|risen|grew|growth|fell|dropped|declined|change|changes)\b",
        q,
    ))
    asks_months = bool(re.search(
        r"\b(month|months|monthly|month-wise|monthwise)\b",
        q,
    ))
    asks_adjacent = bool(re.search(
        r"\b(previous|preceding|prior|next|following)\s+month\b",
        q,
    ))

    if not (asks_comparison and asks_months and asks_adjacent):
        return None

    metric_name, metric_column = find_requested_metric(question, columns)

    if not metric_column:
        return missing_metric_column_response(
            metric_name or "requested metric"
        )

    date_column = columns.get("date")
    dates = prepare_date_series(df, date_column)

    if dates is None:
        return {
            "answer": "Month-over-month analysis requires a usable date column.",
            "data": [],
            "insight": None,
        }

    work = pd.DataFrame({
        "_date": dates,
        "_value": numeric_series(df[metric_column]),
    }).dropna(subset=["_date", "_value"])

    if work.empty:
        return {
            "answer": f"No valid dated values were found for {metric_name}.",
            "data": [],
            "insight": None,
        }

    work["_month"] = work["_date"].dt.to_period("M")

    monthly = work.groupby("_month")["_value"].sum().sort_index()

    if len(monthly) < 2:
        return {
            "answer": "At least two months of valid data are required.",
            "data": [],
            "insight": None,
        }

    compare_next = bool(re.search(r"\b(next|following)\s+month\b", q))

    records = []
    matches = []

    for i, (period, value) in enumerate(monthly.items()):
        if compare_next:
            if i + 1 >= len(monthly):
                continue
            comparison_period = monthly.index[i + 1]
            comparison_value = float(monthly.iloc[i + 1])
            difference = comparison_value - float(value)
            # "Increased compared with next month" means the next month's
            # value is greater than the current month's value.
            increased = difference < 0
        else:
            if i == 0:
                continue
            comparison_period = monthly.index[i - 1]
            comparison_value = float(monthly.iloc[i - 1])
            difference = float(value) - comparison_value
            increased = difference > 0

        current_value = float(value)
        percentage = (
            difference / abs(comparison_value) * 100
            if comparison_value != 0
            else None
        )

        records.append({
            "month": str(period),
            "profit": current_value if metric_name == "profit" else None,
            metric_name.title(): current_value,
            "comparison_month": str(comparison_period),
            "comparison_value": comparison_value,
            "difference": difference,
            "percentage_change": percentage,
            "increased": increased,
        })

        if increased:
            matches.append({
                "month": str(period),
                "value": current_value,
                "comparison_month": str(comparison_period),
                "comparison_value": comparison_value,
                "difference": difference,
                "percentage": percentage,
            })

    if matches:
        lines = []
        for item in matches:
            pct = (
                f" ({item['percentage']:+.2f}%)"
                if item["percentage"] is not None
                else ""
            )
            lines.append(
                f"**{item['month']}**: {metric_name} was "
                f"{format_number(item['value'])}, compared with "
                f"{format_number(item['comparison_value'])} in "
                f"{item['comparison_month']}; change "
                f"{format_number(item['difference'])}{pct}."
            )
        answer = (
            f"Months where {metric_name} increased "
            f"{'relative to the next month' if compare_next else 'compared with the previous month'}:\n\n"
            + "\n".join(lines)
        )
        insight = f"{len(matches)} month(s) met the increase condition."
    else:
        answer = (
            f"No months showed an increase in {metric_name} "
            f"{'relative to the next month' if compare_next else 'compared with the previous month'}."
        )
        insight = "No increase was found in the available adjacent-month comparisons."

    return {
        "answer": answer,
        "data": records,
        "insight": insight,
        "rows_analyzed": len(work),
        "source_rows_analyzed": len(work),
        "periods_returned": len(records),
    }



# =========================================================
# TREND ANALYSIS
# =========================================================

def answer_monthly_trend(
    df: pd.DataFrame,
    question: str,
    columns: dict[str, str | None],
) -> dict[str, Any] | None:
    q = question.lower().strip()

    trend_requested = bool(
        re.search(
            r"\b(monthly|month by month|month-wise|monthwise|"
            r"over time|trend|trends|time series|daily|day by day|"
            r"weekly|week by week|yearly|year by year|annual)\b",
            q,
        )
    )

    # Also recognize requests for month-wise totals.
    if re.search(
        r"\b(month|months)\b.*\b(wise|by|each|every|total|totals)\b",
        q,
    ):
        trend_requested = True

    if not trend_requested:
        return None

    date_column = columns.get("date")
    dates = prepare_date_series(df, date_column)

    if dates is None:
        return {
            "answer": "I can't generate a trend because no usable date column was found.",
            "data": [],
            "insight": None,
        }

    metrics = requested_metrics(question, columns)

    if not metrics:
        metric_name, metric_column = find_requested_metric(
            question, columns
        )
        metrics = [(metric_name or "revenue", metric_column)]

    missing = [
        name for name, column in metrics if not column
    ]

    if missing:
        return missing_metric_column_response(", ".join(missing))

    if re.search(r"\b(daily|day by day)\b", q):
        label = "Date"
        periods = dates.dt.strftime("%Y-%m-%d")

    elif re.search(r"\b(weekly|week by week)\b", q):
        label = "Week"
        iso = dates.dt.isocalendar()
        periods = (
            iso["year"].astype(str)
            + "-W"
            + iso["week"].astype(str).str.zfill(2)
        )

    elif re.search(
        r"\b(yearly|annual|year by year)\b", q
    ):
        label = "Year"
        periods = dates.dt.strftime("%Y")

    else:
        label = "Month"
        periods = dates.dt.to_period("M").astype(str)

    frame = pd.DataFrame({
        "_date": dates,
        "_period": periods,
    })

    for metric_name, metric_column in metrics:
        if metric_column:
            frame[metric_name] = numeric_series(
                df[metric_column]
            )

    frame = frame.dropna(subset=["_date", "_period"])

    if frame.empty:
        return {
            "answer": "No valid dates were found for trend analysis.",
            "data": [],
            "insight": None,
        }

    records = []

    for period, group in frame.groupby("_period", sort=True):
        row: dict[str, Any] = {label: str(period)}

        for metric_name, _ in metrics:
            if metric_name in group.columns:
                values = group[metric_name].dropna()
                row[metric_name.title()] = (
                    round(float(values.sum()), 2)
                    if not values.empty
                    else None
                )

        records.append(row)

    insights = []

    for metric_name, _ in metrics:
        metric_key = metric_name.title()

        pairs = [
            (row[label], row.get(metric_key))
            for row in records
            if row.get(metric_key) is not None
        ]

        if pairs:
            highest = max(pairs, key=lambda pair: pair[1])
            lowest = min(pairs, key=lambda pair: pair[1])

            insights.append(
                f"Highest {metric_name}: {highest[0]} "
                f"({format_number(highest[1])}); "
                f"lowest: {lowest[0]} "
                f"({format_number(lowest[1])})."
            )

    first_period = records[0][label]
    last_period = records[-1][label]
    names = ", ".join(name for name, _ in metrics)

    return {
        "answer": (
            f"Here is the {label.lower()}-by-{label.lower()} "
            f"trend for {names}, from {first_period} to "
            f"{last_period}. {' '.join(insights)}"
        ),
        "data": records,
        "insight": " ".join(insights),
    }



# =========================================================
# GROUPED SINGLE-METRIC ANALYSIS
# =========================================================

def answer_group_summary(
    df: pd.DataFrame,
    question: str,
    columns: dict[str, str | None],
) -> dict[str, Any] | None:
    q = question.lower()
    group_pattern = (
        r"(?:sub[- ]?categor(?:y|ies)|categories|category|regions?|territories|"
        r"products?|items?|customers?|clients?)"
    )

    requested = bool(
        re.search(rf"\b(?:by|per|each|every|across|grouped by)\s+(?:(?:all|each)\s+)?{group_pattern}\b", q)
        or re.search(rf"\b{group_pattern}\s+breakdown\b", q)
        or re.search(rf"\b(top|bottom)\s+\d+\s+{group_pattern}\b", q)
        or re.search(r"\b(breakdown|distribution)\b", q)
    )
    if not requested:
        return None

    group_name, group_column = find_requested_group(question, columns)
    metric_name, metric_column = find_requested_metric(question, columns)

    if not metric_column:
        return missing_metric_column_response(metric_name or "requested metric")
    if not group_column:
        return missing_group_column_response(group_name or "requested grouping")

    average = bool(re.search(r"\b(average|mean)\b", q))
    limit = asks_for_top_n(question)
    summary = grouped_metric_records(
        df, group_column, metric_column,
        aggregation="mean" if average else "sum",
        ascending=wants_bottom(question),
        limit=limit,
    )

    if summary.empty:
        return {
            "answer": f"No valid records are available for {metric_name} by {group_name}.",
            "data": [], "insight": None,
        }

    records = [
        {str(group_column): str(row[group_column]), metric_name.title(): float(row[metric_column])}
        for _, row in summary.iterrows()
    ]

    first = summary.iloc[0]
    aggregation = "average" if average else "total"
    direction = "lowest" if wants_bottom(question) else "highest"

    if limit and limit > 1:
        answer = (
            f"Here are the {len(records)} {group_name} values ranked by "
            f"{aggregation} {metric_name}, from {direction} to "
            f"{'highest' if direction == 'lowest' else 'lowest'}."
        )
    else:
        answer = (
            f"Here is the {aggregation} {metric_name} breakdown by {group_name}. "
            f"The {direction} {group_name} is **{first[group_column]}**, with "
            f"{aggregation} {metric_name} of **{format_number(first[metric_column])}**."
        )

    return {
        "answer": answer,
        "data": records,
        "insight": f"Results are grouped by {group_name} and aggregated using {aggregation} {metric_name}.",
    }


# =========================================================
# BUSINESS RECOMMENDATIONS
# =========================================================


def answer_business_recommendations(
    df: pd.DataFrame,
    columns: dict[str, str | None],
    question: str = "",
) -> dict[str, Any]:
    revenue_col = columns.get("revenue")
    profit_col = columns.get("profit")
    category_col = columns.get("category")
    region_col = columns.get("region")
    product_col = columns.get("product")

    findings: list[str] = []
    recommendations: list[dict[str, str]] = []
    records: list[dict[str, Any]] = []

    def add_recommendation(
        title: str,
        action: str,
        priority: str,
        evidence: str,
    ) -> None:
        recommendations.append({
            "title": title,
            "action": action,
            "priority": priority,
            "evidence": evidence,
        })

    revenue = numeric_series(df[revenue_col]) if revenue_col else None
    profit = numeric_series(df[profit_col]) if profit_col else None

    if revenue is not None and revenue.notna().any():
        total_revenue = float(revenue.sum())
        findings.append(
            f"Total revenue is {format_number(total_revenue)}."
        )
        records.append({
            "metric": "Total revenue",
            "value": total_revenue,
        })

    if profit is not None and profit.notna().any():
        total_profit = float(profit.sum())
        findings.append(
            f"Total profit is {format_number(total_profit)}."
        )
        records.append({
            "metric": "Total profit",
            "value": total_profit,
        })

    if revenue is not None and profit is not None:
        paired = pd.DataFrame({
            "revenue": revenue,
            "profit": profit,
        }).dropna()

        total_paired_revenue = paired["revenue"].sum()

        if not paired.empty and total_paired_revenue != 0:
            margin = (
                paired["profit"].sum()
                / total_paired_revenue
                * 100
            )

            findings.append(
                f"Overall profit margin is approximately {margin:.2f}%."
            )
            records.append({
                "metric": "Profit margin",
                "value": round(float(margin), 2),
                "unit": "%",
            })

            if margin < 0:
                add_recommendation(
                    "Address overall losses",
                    "Investigate loss-making transactions, pricing, and operating costs before expanding sales.",
                    "High",
                    f"Overall profit margin is {margin:.2f}%.",
                )
            elif margin < 10:
                add_recommendation(
                    "Improve profit margin",
                    "Review pricing, discounts, and expenses to identify opportunities to improve profitability.",
                    "High",
                    f"Overall profit margin is {margin:.2f}%.",
                )
            else:
                add_recommendation(
                    "Protect profitability",
                    "Monitor profit margins, discount levels, and expenses as revenue grows.",
                    "Medium",
                    f"Overall profit margin is {margin:.2f}%.",
                )

    if category_col and profit is not None:
        category_data = pd.DataFrame({
            "group": df[category_col],
            "profit": profit,
        }).dropna()

        if not category_data.empty:
            summary = (
                category_data.groupby("group")["profit"]
                .sum()
                .sort_values(ascending=False)
            )

            best_name = str(summary.index[0])
            best_value = float(summary.iloc[0])

            worst_name = str(summary.index[-1])
            worst_value = float(summary.iloc[-1])

            findings.append(
                f"The most profitable category is {best_name}, "
                f"with profit of {format_number(best_value)}."
            )
            records.append({
                "analysis": "Highest-profit category",
                "Category": best_name,
                "Profit": best_value,
            })

            if len(summary) > 1:
                findings.append(
                    f"The lowest-profit category is {worst_name}, "
                    f"with profit of {format_number(worst_value)}."
                )
                records.append({
                    "analysis": "Lowest-profit category",
                    "Category": worst_name,
                    "Profit": worst_value,
                })

                add_recommendation(
                    f"Investigate {worst_name} category",
                    "Review its product mix, pricing, demand, discounts, and margins before reallocating resources.",
                    "High",
                    f"{worst_name} generated {format_number(worst_value)} in profit, the lowest among the categories.",
                )

                add_recommendation(
                    f"Maintain {best_name} category performance",
                    "Monitor demand, margins, and stock availability to help sustain the category's performance.",
                    "Medium",
                    f"{best_name} generated {format_number(best_value)} in profit, the highest among the categories.",
                )

    if region_col and revenue is not None:
        region_data = pd.DataFrame({
            "group": df[region_col],
            "revenue": revenue,
        }).dropna()

        if not region_data.empty:
            summary = (
                region_data.groupby("group")["revenue"]
                .sum()
                .sort_values(ascending=False)
            )

            if len(summary) > 1:
                best_region = str(summary.index[0])
                worst_region = str(summary.index[-1])
                best_value = float(summary.iloc[0])
                worst_value = float(summary.iloc[-1])

                findings.append(
                    f"The highest-revenue region is {best_region} "
                    f"({format_number(best_value)}); {worst_region} "
                    f"has the lowest revenue ({format_number(worst_value)})."
                )

                records.extend([
                    {
                        "analysis": "Highest-revenue region",
                        "Region": best_region,
                        "Revenue": best_value,
                    },
                    {
                        "analysis": "Lowest-revenue region",
                        "Region": worst_region,
                        "Revenue": worst_value,
                    },
                ])

                add_recommendation(
                    f"Investigate {worst_region} region",
                    "Compare its demand, product mix, and sales trends with the leading region before deciding whether additional investment is justified.",
                    "Medium",
                    f"{worst_region} generated {format_number(worst_value)} in revenue, compared with {format_number(best_value)} in {best_region}.",
                )

    if product_col and profit is not None:
        product_data = pd.DataFrame({
            "group": df[product_col],
            "profit": profit,
        }).dropna()

        if not product_data.empty:
            summary = (
                product_data.groupby("group")["profit"]
                .sum()
                .sort_values(ascending=False)
            )

            best_product = str(summary.index[0])
            best_product_profit = float(summary.iloc[0])

            findings.append(
                f"The highest-profit product is {best_product}, "
                f"with profit of {format_number(best_product_profit)}."
            )
            records.append({
                "analysis": "Highest-profit product",
                "Product": best_product,
                "Profit": best_product_profit,
            })

            if len(summary) > 1:
                worst_product = str(summary.index[-1])
                worst_product_profit = float(summary.iloc[-1])

                findings.append(
                    f"The lowest-profit product is {worst_product}, "
                    f"with profit of {format_number(worst_product_profit)}."
                )
                records.append({
                    "analysis": "Lowest-profit product",
                    "Product": worst_product,
                    "Profit": worst_product_profit,
                })

                add_recommendation(
                    f"Review {worst_product} product",
                    "Check product-level costs, pricing, discounts, and sales volume to understand its low profitability.",
                    "Medium",
                    f"{worst_product} generated {format_number(worst_product_profit)} in profit, the lowest among the products.",
                )

    if not findings:
        return {
            "answer": (
                "I couldn't generate reliable recommendations because "
                "the dataset lacks recognized business metrics."
            ),
            "data": [],
            "insight": None,
            "recommendations": [],
            "recommendation_insight": (
                "Upload a dataset containing recognized revenue, profit, "
                "category, region, or product columns."
            ),
        }

    if not recommendations:
        add_recommendation(
            "Review available business metrics",
            "Collect additional business context and investigate the available metrics before making strategic decisions.",
            "Medium",
            "The dataset provides limited evidence for specific recommendations.",
        )

    # Remove duplicate recommendations while preserving their order.
    unique_recommendations: list[dict[str, str]] = []
    seen_titles: set[str] = set()

    for item in recommendations:
        if item["title"] not in seen_titles:
            unique_recommendations.append(item)
            seen_titles.add(item["title"])

    recommendation_lines = [
        f"{i}. [{item['priority']}] **{item['title']}**: "
        f"{item['action']}"
        for i, item in enumerate(unique_recommendations, 1)
    ]

    # Detect recommendation-focused questions.
    lower_question = question.lower()

    recommendation_keywords = (
        "recommend",
        "recommendation",
        "suggest",
        "suggestion",
        "how can i improve",
        "how can we improve",
        "how to improve",
        "increase profit",
        "increase profits",
        "improve profitability",
        "business advice",
        "action plan",
        "what should i do",
        "what should we do",
        "ways to improve",
    )

    asks_for_recommendations = any(
        keyword in lower_question
        for keyword in recommendation_keywords
    )

    if asks_for_recommendations:
        summary_lines = []

        for item in records:
            metric = item.get("metric")

            if metric == "Total profit":
                summary_lines.append(
                    f"Total profit is "
                    f"{format_number(item['value'])}."
                )

            elif metric == "Profit margin":
                summary_lines.append(
                    f"Overall profit margin is "
                    f"{format_number(item['value'])}%."
                )

        answer_parts = [
            "**Recommendations to improve profitability**"
        ]

        if summary_lines:
            answer_parts.append(" ".join(summary_lines))

        answer_parts.append(
            "**Recommended actions**\n\n"
            + "\n".join(recommendation_lines)
        )

        answer = "\n\n".join(answer_parts)

    else:
        # Keep the detailed report for general business questions.
        answer = (
            "**Business performance findings**\n\n"
            + "\n".join(f"- {item}" for item in findings)
            + "\n\n**Recommended actions**\n\n"
            + "\n".join(recommendation_lines)
        )

    return {
        "answer": answer,
        "data": records,
        "insight": (
            "Recommendations are based on patterns in the uploaded dataset. "
            "Validate business context before acting."
        ),
        "recommendations": unique_recommendations,
        "recommendation_insight": (
            f"Generated {len(unique_recommendations)} actionable "
            "recommendations from the available business metrics."
        ),
    }


# =========================================================
# DATASET OVERVIEW AND QUALITY
# =========================================================

def answer_dataset_overview(df: pd.DataFrame) -> dict[str, Any]:
    rows, cols = df.shape
    missing = int(df.isna().sum().sum())
    duplicates = int(df.duplicated().sum())
    date_column = get_column_map(df).get("date")
    date_message = ""

    if date_column:
        dates = pd.to_datetime(df[date_column], errors="coerce").dropna()
        if not dates.empty:
            date_message = f" The date range is {dates.min().date()} to {dates.max().date()}."

    return {
        "answer": (
            f"The dataset contains **{rows:,} rows** and **{cols} columns**. "
            f"It has {missing:,} missing values and {duplicates:,} duplicate rows.{date_message}"
        ),
        "data": [
            {"metric": "Rows", "value": rows},
            {"metric": "Columns", "value": cols},
            {"metric": "Missing values", "value": missing},
            {"metric": "Duplicate rows", "value": duplicates},
        ],
        "rows_analyzed": rows,
    }


def answer_available_columns(df: pd.DataFrame) -> dict[str, Any]:
    return {
        "answer": "The uploaded dataset contains these columns: "
        + ", ".join(f"`{column}`" for column in df.columns) + ".",
        "data": [{"column": str(column)} for column in df.columns],
        "rows_analyzed": len(df),
    }


def answer_data_quality(df: pd.DataFrame) -> dict[str, Any]:
    rows, cols = df.shape
    missing_by_column = df.isna().sum()
    total_missing = int(missing_by_column.sum())
    duplicate_count = int(df.duplicated().sum())
    details = []

    for column, count in missing_by_column[missing_by_column > 0].items():
        details.append({
            "issue": "Missing values",
            "column": str(column),
            "count": int(count),
            "percentage": round(float(count / rows * 100), 2) if rows else 0,
        })

    if duplicate_count:
        details.append({"issue": "Duplicate rows", "column": None, "count": duplicate_count})

    columns = get_column_map(df)
    date_col = columns.get("date")
    if date_col:
        raw = df[date_col]
        parsed = pd.to_datetime(raw, errors="coerce")
        invalid = int((raw.notna() & parsed.isna()).sum())
        if invalid:
            details.append({"issue": "Invalid dates", "column": str(date_col), "count": invalid})

    for metric in ("revenue", "profit", "quantity"):
        col = columns.get(metric)
        if col:
            raw = df[col]
            parsed = numeric_series(raw)
            invalid = int((raw.notna() & parsed.isna()).sum())
            if invalid:
                details.append({"issue": "Non-numeric metric values", "column": str(col), "count": invalid})

    if not details:
        answer = "No missing values, duplicate rows, invalid dates, or non-numeric values were detected by the checks performed."
        insight = "No issues were detected by these checks; this does not guarantee that every value is accurate."
    else:
        summary = "; ".join(
            f"{item['count']:,} {item['issue'].lower()}"
            + (f" in {item['column']}" if item.get("column") else "")
            for item in details
        )
        answer = f"Detected data-quality issues: {summary}. Review them before relying on the analysis."
        insight = "Review missing values and duplicates, then validate date and numeric fields."

    return {
        "answer": answer,
        "data": details,
        "insight": insight,
        "rows_analyzed": rows,
        "quality_summary": {
            "rows": rows,
            "columns": cols,
            "missing_values": total_missing,
            "missing_percentage_of_cells": round(total_missing / (rows * cols) * 100, 2) if rows * cols else 0,
            "duplicate_rows": duplicate_count,
            "duplicate_percentage_of_rows": round(duplicate_count / rows * 100, 2) if rows else 0,
            "issues_detected": len(details),
        },
    }


def answer_missing_values_by_column(df: pd.DataFrame) -> dict[str, Any]:
    records = [
        {
            "column": str(col),
            "missing_values": int(count),
            "missing_percentage": round(float(count / len(df) * 100), 2) if len(df) else 0,
        }
        for col, count in df.isna().sum().items()
    ]
    missing = [r for r in records if r["missing_values"]]

    answer = (
        "No missing values were found in any column."
        if not missing
        else "Missing values by column: " + "; ".join(
            f"{r['column']}: {r['missing_values']} ({r['missing_percentage']:.2f}%)"
            for r in missing
        ) + "."
    )
    return {
        "answer": answer,
        "data": records,
        "insight": f"{len(missing)} columns contain missing values." if missing else "All columns are complete according to the missing-value check.",
        "rows_analyzed": len(df),
    }


def answer_duplicate_rows(df: pd.DataFrame) -> dict[str, Any]:
    count = int(df.duplicated().sum())
    pct = count / len(df) * 100 if len(df) else 0
    return {
        "answer": f"The dataset contains **{count:,} duplicate rows** ({pct:.2f}% of all rows).",
        "data": [{"metric": "Duplicate rows", "value": count, "percentage": round(pct, 2)}],
        "insight": "No duplicate rows were detected." if count == 0 else "Review duplicate records before further analysis.",
        "rows_analyzed": len(df),
    }


def answer_invalid_dates(df: pd.DataFrame) -> dict[str, Any]:
    col = get_column_map(df).get("date")
    if not col:
        return {"answer": "No recognized date column was found.", "data": [], "insight": None, "rows_analyzed": len(df)}

    raw = df[col]
    parsed = pd.to_datetime(raw, errors="coerce")
    mask = raw.notna() & parsed.isna()
    count = int(mask.sum())
    missing = int(raw.isna().sum())

    return {
        "answer": (
            f"Found {count:,} invalid date values in `{col}`. Missing values: {missing:,}."
            if count else
            f"No invalid non-empty date values were detected in `{col}`. Missing values: {missing:,}."
        ),
        "data": [{
            "column": str(col), "invalid_dates": count, "missing_dates": missing,
            "invalid_examples": [str(v) for v in raw[mask].head(10).tolist()],
        }],
        "insight": "Review the invalid date examples and standardize their format." if count else "Non-empty dates could be parsed.",
        "rows_analyzed": len(df),
    }


def answer_non_numeric_values(df: pd.DataFrame) -> dict[str, Any]:
    columns = get_column_map(df)
    details = []

    for metric in ("revenue", "profit", "quantity"):
        col = columns.get(metric)
        if not col:
            continue

        raw = df[col]
        parsed = numeric_series(raw)
        mask = raw.notna() & parsed.isna()
        details.append({
            "metric": metric,
            "column": str(col),
            "non_numeric_values": int(mask.sum()),
            "examples": [str(v) for v in raw[mask].head(10).tolist()],
        })

    total_invalid = sum(item["non_numeric_values"] for item in details)
    if not details:
        answer = "No recognized revenue, profit, or quantity columns were found."
    elif total_invalid:
        answer = f"Found {total_invalid:,} non-numeric values across the recognized business metric columns."
    else:
        answer = "No non-numeric values were detected in the recognized revenue, profit, and quantity columns."

    return {
        "answer": answer,
        "data": details,
        "insight": "Check the examples and standardize values." if total_invalid else "No invalid non-empty numeric values were detected.",
        "rows_analyzed": len(df),
    }


# =========================================================
# MULTI-METRIC TOTALS
# =========================================================

def answer_multi_metric_question(
    df: pd.DataFrame,
    question: str,
    columns: dict[str, str | None],
) -> dict[str, Any] | None:
    metrics = requested_metrics(question, columns)
    if len(metrics) < 2:
        return None

    if re.search(
        r"\b(by|per|each|every|breakdown|grouped|trend|monthly|daily|weekly)\b",
        question, re.I,
    ):
        return None

    records, lines = [], []
    for name, column in metrics:
        if not column:
            return missing_metric_column_response(name)
        values = numeric_series(df[column]).dropna()
        if values.empty:
            lines.append(f"No valid numeric values were found for {name}.")
            continue

        value = float(values.sum())
        lines.append(f"Total {name} is **{format_number(value)}**.")
        records.append({"metric": f"Total {name}", "value": value, "column": str(column)})

    return {
        "answer": " ".join(lines),
        "data": records,
        "insight": "Each requested overall metric is calculated independently.",
    }


# =========================================================
# MAIN QUESTION ROUTING
# =========================================================





# =========================================================
# CATEGORY AND PRODUCT PROFITABILITY ANALYSIS
# =========================================================

def answer_category_profit_margin(
    df: pd.DataFrame,
    question: str,
    columns: dict[str, str | None],
) -> dict[str, Any] | None:
    """Rank categories by aggregate profit margin, not overall margin."""

    q = question.lower()

    asks_category = bool(
        re.search(r"\b(categories|category)\b", q)
    )

    asks_margin = bool(
        re.search(r"\b(profit margin|profitability|margin)\b", q)
    )

    asks_rank = bool(
        re.search(
            r"\b(rank|ranking|ranked|sort|sorted|order|ordered)\b",
            q,
        )
    )

    asks_extreme = bool(
        re.search(
            r"\b(highest|lowest|best|worst|maximum|minimum|"
            r"most|least|top|bottom)\b",
            q,
        )
    )

    if not (asks_category and asks_margin and (asks_extreme or asks_rank)):
        return None

    category_col = columns.get("category")
    revenue_col = columns.get("revenue")
    profit_col = columns.get("profit")

    if not category_col:
        return missing_group_column_response("category")

    if not revenue_col or not profit_col:
        missing = []

        if not revenue_col:
            missing.append("revenue")

        if not profit_col:
            missing.append("profit")

        return missing_metric_column_response(" and ".join(missing))

    work = pd.DataFrame({
        "group": df[category_col].astype("string"),
        "revenue": numeric_series(df[revenue_col]),
        "profit": numeric_series(df[profit_col]),
    }).dropna(subset=["group", "revenue", "profit"])

    if work.empty:
        return {
            "answer": (
                "There are no valid category, revenue, and profit "
                "records to calculate category profit margins."
            ),
            "data": [],
            "insight": None,
            "rows_analyzed": len(df),
        }

    summary = work.groupby("group", dropna=True).agg(
        Revenue=("revenue", "sum"),
        Profit=("profit", "sum"),
        Records=("profit", "count"),
    )

    # Exclude categories whose total revenue is zero.
    summary = summary[summary["Revenue"] != 0].copy()

    if summary.empty:
        return {
            "answer": (
                "Category profit margins cannot be calculated because "
                "all category revenue totals are zero."
            ),
            "data": [],
            "insight": None,
            "rows_analyzed": len(df),
        }

    # Calculate margin using aggregate category totals.
    summary["Profit Margin (%)"] = (
        summary["Profit"] / summary["Revenue"] * 100
    )

    # Detect explicit ordering direction.
    # Examples:
    # highest to lowest -> descending
    # lowest to highest -> ascending
    asks_high_to_low = bool(
        re.search(
            r"\b(highest|highest-margin|descending|desc)\b"
            r".{0,35}\b(lowest|lowest-margin|ascending|asc)\b",
            q,
        )
    )

    asks_low_to_high = bool(
        re.search(
            r"\b(lowest|lowest-margin|ascending|asc)\b"
            r".{0,35}\b(highest|highest-margin|descending|desc)\b",
            q,
        )
    )

    asks_ascending = bool(
        re.search(
            r"\b(ascending|asc|lowest first|lowest to highest|"
            r"low to high|bottom to top)\b",
            q,
        )
    )

    asks_descending = bool(
        re.search(
            r"\b(descending|desc|highest first|highest to lowest|"
            r"high to low|top to bottom)\b",
            q,
        )
    )

    if asks_high_to_low or asks_descending:
        ascending = False
    elif asks_low_to_high or asks_ascending:
        ascending = True
    else:
        # Preserve expected behavior for highest/lowest and top/bottom.
        ascending = bool(
            re.search(r"\b(lowest|worst|minimum|least|bottom)\b", q)
        )

    summary = summary.sort_values(
        "Profit Margin (%)",
        ascending=ascending,
    )

    # Detect requests to rank every category.
    asks_all_categories = bool(
        re.search(
            r"\b(all|every|each)\s+categories\b|\b(all|every|each)\s+category\b",
            q,
        )
        or re.search(
            r"\brank\s+all\b|\brank\s+every\b|\ball\s+categories\b",
            q,
        )
    )

    # Get the requested top-N limit, if any.
    requested_limit = asks_for_top_n(question)

    if asks_all_categories:
        limit = len(summary)
    elif requested_limit is not None:
        limit = max(1, min(requested_limit, len(summary)))
    else:
        limit = 1

    selected = summary.head(limit)
    best = selected.iloc[0]

    direction = "lowest" if ascending else "highest"

    records = []

    for category, row in selected.iterrows():
        records.append({
            "Category": str(category),
            "Revenue": round(float(row["Revenue"]), 2),
            "Profit": round(float(row["Profit"]), 2),
            "Profit Margin (%)": round(
                float(row["Profit Margin (%)"]), 2
            ),
            "Records": int(row["Records"]),
        })

    if asks_all_categories:
        order_text = (
            "lowest to highest"
            if ascending
            else "highest to lowest"
        )

        answer = (
            f"Ranked all {len(records)} categories by profit margin "
            f"from {order_text}. "
            f"**{selected.index[0]}** has the "
            f"{direction} margin at "
            f"**{best['Profit Margin (%)']:.2f}%**."
        )

    elif limit > 1:
        answer = (
            f"The {direction} category profit margin is "
            f"**{best['Profit Margin (%)']:.2f}%** for "
            f"**{selected.index[0]}** "
            f"(profit {format_number(best['Profit'])} "
            f"on revenue {format_number(best['Revenue'])}). "
            f"The response lists {len(records)} categories in "
            f"{direction}-margin order."
        )

    else:
        answer = (
            f"The {direction} category profit margin is "
            f"**{best['Profit Margin (%)']:.2f}%** for "
            f"**{selected.index[0]}** "
            f"(profit {format_number(best['Profit'])} "
            f"on revenue {format_number(best['Revenue'])})."
        )

    return {
        "answer": answer,
        "data": records,
        "insight": (
            "Each category margin is calculated as that category's "
            "total profit divided by its total revenue, multiplied "
            "by 100. This is not an average of row-level margins."
        ),
        "rows_analyzed": len(df),
    }



def answer_product_profit_margin(
    df: pd.DataFrame,
    question: str,
    columns: dict[str, str | None],
) -> dict[str, Any] | None:
    """Rank products by aggregate profit margin."""

    q = question.lower()

    asks_product = bool(
        re.search(r"\b(products?|items?|skus?)\b", q)
    )

    asks_margin = bool(
        re.search(
            r"\b(profit\s*margin|profitability|margin)\b",
            q,
        )
    )

    asks_extreme = bool(
        re.search(
            r"\b(highest|lowest|best|worst|maximum|minimum|"
            r"most|least|top|bottom)\b",
            q,
        )
    )

    asks_rank = bool(
        re.search(
            r"\b(rank|ranking|ranked|sort|sorted|order|ordered)\b",
            q,
        )
    )

    if not (
        asks_product
        and asks_margin
        and (asks_extreme or asks_rank)
    ):
        return None

    product_col = columns.get("product")
    revenue_col = columns.get("revenue")
    profit_col = columns.get("profit")

    if not product_col:
        return missing_group_column_response("product")

    if not revenue_col or not profit_col:
        missing = []

        if not revenue_col:
            missing.append("revenue")

        if not profit_col:
            missing.append("profit")

        return missing_metric_column_response(" and ".join(missing))

    work = pd.DataFrame({
        "Product": df[product_col].astype("string").str.strip(),
        "Revenue": numeric_series(df[revenue_col]),
        "Profit": numeric_series(df[profit_col]),
    })

    work = work.dropna(subset=["Product", "Revenue", "Profit"])
    work = work[work["Product"] != ""]

    if work.empty:
        return {
            "answer": (
                "There are no valid product, revenue, and profit "
                "records to calculate product profit margins."
            ),
            "data": [],
            "insight": None,
            "rows_analyzed": len(df),
        }

    summary = work.groupby("Product", dropna=True).agg(
        Revenue=("Revenue", "sum"),
        Profit=("Profit", "sum"),
        Records=("Profit", "count"),
    )

    # Margin is undefined when aggregate revenue is zero.
    summary = summary[summary["Revenue"] != 0].copy()

    if summary.empty:
        return {
            "answer": (
                "Product profit margins cannot be calculated because "
                "all product revenue totals are zero."
            ),
            "data": [],
            "insight": None,
            "rows_analyzed": len(df),
        }

    summary["Profit Margin (%)"] = (
        summary["Profit"] / summary["Revenue"] * 100
    )

    # Detect explicit ranking direction.
    asks_high_to_low = bool(
        re.search(
            r"\b(highest|highest-margin|descending|desc)\b"
            r".{0,35}\b(lowest|lowest-margin|ascending|asc)\b",
            q,
        )
    )

    asks_low_to_high = bool(
        re.search(
            r"\b(lowest|lowest-margin|ascending|asc)\b"
            r".{0,35}\b(highest|highest-margin|descending|desc)\b",
            q,
        )
    )

    asks_ascending = bool(
        re.search(
            r"\b(ascending|asc|lowest first|lowest to highest|"
            r"low to high|bottom to top)\b",
            q,
        )
    )

    asks_descending = bool(
        re.search(
            r"\b(descending|desc|highest first|highest to lowest|"
            r"high to low|top to bottom)\b",
            q,
        )
    )

    if asks_high_to_low or asks_descending:
        ascending = False
    elif asks_low_to_high or asks_ascending:
        ascending = True
    else:
        # Preserve normal highest/lowest query behavior.
        ascending = bool(
            re.search(
                r"\b(lowest|worst|minimum|least|bottom)\b",
                q,
            )
        )

    summary = summary.sort_values(
        ["Profit Margin (%)", "Revenue"],
        ascending=[ascending, False],
    )

    # Detect requests for every product.
    asks_all_products = bool(
        re.search(
            r"\b(all|every|each)\s+products?\b|"
            r"\b(all|every|each)\s+(items?|skus?)\b|"
            r"\brank\s+all\b|\brank\s+every\b",
            q,
        )
    )

    requested_limit = asks_for_top_n(question)

    if asks_all_products:
        limit = len(summary)
    elif requested_limit is not None:
        limit = max(1, min(requested_limit, len(summary)))
    else:
        limit = 1

    selected = summary.head(limit)

    first_product = str(selected.index[0])
    first_row = selected.iloc[0]
    direction = "lowest" if ascending else "highest"

    records = []

    for product, row in selected.iterrows():
        records.append({
            "Product": str(product),
            "Revenue": round(float(row["Revenue"]), 2),
            "Profit": round(float(row["Profit"]), 2),
            "Profit Margin (%)": round(
                float(row["Profit Margin (%)"]), 2
            ),
            "Records": int(row["Records"]),
        })

    if asks_all_products:
        order_text = (
            "lowest to highest"
            if ascending
            else "highest to lowest"
        )

        answer = (
            f"Ranked all {len(records)} products by profit margin "
            f"from {order_text}. "
            f"**{first_product}** has the {direction} margin at "
            f"**{first_row['Profit Margin (%)']:.2f}%**."
        )

    else:
        answer = (
            f"The {direction} product profit margin is "
            f"**{first_row['Profit Margin (%)']:.2f}%** for "
            f"**{first_product}** (profit "
            f"{format_number(first_row['Profit'])} on revenue "
            f"{format_number(first_row['Revenue'])})."
        )

        if len(records) > 1:
            answer += (
                f" The results show the {len(records)} "
                f"{direction}-margin products."
            )

    return {
        "answer": answer,
        "data": records,
        "insight": (
            "Product profit margin is calculated as aggregate product "
            "profit divided by aggregate product revenue, multiplied "
            "by 100. Products are ranked by this margin, not by "
            "total profit."
        ),
        "rows_analyzed": len(df),
    }



def answer_high_revenue_low_profit_products(
    df: pd.DataFrame,
    question: str,
    columns: dict[str, str | None],
) -> dict[str, Any] | None:
    """
    Identify high-revenue products with relatively low profit margins.

    Strict criteria:
      1. Product revenue >= 75th percentile of product revenue.
      2. Product profit margin <= median product profit margin.

    Business prioritization:
      - Estimate the illustrative profit gap against the median margin.
      - Rank qualifying products by this estimated gap.
      - Clearly distinguish a scenario estimate from recoverable profit.
      - Return separately labelled fallback candidates when no strict
        matches are available.
    """

    q = question.lower()

    # ---------------------------------------------------------
    # 1. DETECT THE QUESTION
    # ---------------------------------------------------------
    asks_pattern = bool(
        re.search(r"\b(high|higher|large|larger)\b", q)
        and re.search(r"\b(revenue|sales)\b", q)
        and re.search(r"\b(low|lower|small|poor)\b", q)
        and re.search(r"\b(profit|profitability|margin)\b", q)
        and re.search(r"\b(products?|items?)\b", q)
    )

    if not asks_pattern:
        return None

    # ---------------------------------------------------------
    # 2. VALIDATE REQUIRED COLUMNS
    # ---------------------------------------------------------
    product_col = columns.get("product")
    revenue_col = columns.get("revenue")
    profit_col = columns.get("profit")

    if not product_col:
        return missing_group_column_response("product")

    if not revenue_col or not profit_col:
        missing = []

        if not revenue_col:
            missing.append("revenue")

        if not profit_col:
            missing.append("profit")

        return missing_metric_column_response(" and ".join(missing))

    # ---------------------------------------------------------
    # 3. PREPARE AND CLEAN DATA
    # ---------------------------------------------------------
    work = pd.DataFrame({
        "Product": df[product_col].astype("string").str.strip(),
        "Revenue": numeric_series(df[revenue_col]),
        "Profit": numeric_series(df[profit_col]),
    })

    work = work.dropna(subset=["Product", "Revenue", "Profit"])
    work = work[work["Product"] != ""]

    if work.empty:
        return {
            "answer": (
                "There are no valid product, revenue, and profit records "
                "available for comparison."
            ),
            "data": [],
            "insight": None,
            "rows_analyzed": len(df),
        }

    # ---------------------------------------------------------
    # 4. AGGREGATE METRICS BY PRODUCT
    # ---------------------------------------------------------
    summary = (
        work.groupby("Product", dropna=True)
        .agg(
            Revenue=("Revenue", "sum"),
            Profit=("Profit", "sum"),
            Records=("Profit", "count"),
        )
    )

    # Product margin analysis requires positive aggregate revenue.
    summary = summary[summary["Revenue"] > 0].copy()

    if len(summary) < 2:
        return {
            "answer": (
                "At least two products with positive revenue are required "
                "to compare revenue and profitability."
            ),
            "data": [],
            "insight": None,
            "rows_analyzed": len(df),
        }

    # ---------------------------------------------------------
    # 5. CALCULATE PROFITABILITY AND REVENUE EXPOSURE
    # ---------------------------------------------------------
    total_revenue = float(summary["Revenue"].sum())
    total_profit = float(summary["Profit"].sum())

    summary["Profit Margin (%)"] = (
        summary["Profit"] / summary["Revenue"]
    ) * 100

    revenue_threshold = float(summary["Revenue"].quantile(0.75))
    margin_threshold = float(summary["Profit Margin (%)"].median())

    summary["Margin Gap vs Median (pp)"] = (
        margin_threshold - summary["Profit Margin (%)"]
    )

    summary["Revenue Share (%)"] = (
        summary["Revenue"] / total_revenue * 100
    )

    # Profit share is meaningful only when aggregate portfolio profit
    # is positive. Otherwise, return null rather than misleading shares.
    if total_profit > 0:
        summary["Profit Share (%)"] = (
            summary["Profit"] / total_profit * 100
        )
    else:
        summary["Profit Share (%)"] = np.nan

    # ---------------------------------------------------------
    # 6. ESTIMATE ILLUSTRATIVE PROFIT GAP
    # ---------------------------------------------------------
    # Scenario: what would product profit be if its margin equalled
    # the median product margin, holding revenue constant?
    #
    # This is a benchmark scenario, NOT guaranteed recoverable profit.
    summary["Estimated Profit Gap"] = (
        summary["Revenue"]
        * summary["Margin Gap vs Median (pp)"]
        / 100
    ).clip(lower=0)

    # ---------------------------------------------------------
    # 7. FIND STRICT MATCHES
    # ---------------------------------------------------------
    strict_matches = summary[
        (summary["Revenue"] >= revenue_threshold)
        & (summary["Profit Margin (%)"] <= margin_threshold)
    ].copy()

    is_strict_match = not strict_matches.empty

    if is_strict_match:
        selected = strict_matches.sort_values(
            ["Estimated Profit Gap", "Revenue"],
            ascending=[False, False],
        ).head(10)

        classification = "Meets both criteria"

    else:
        # Fallback candidates are not described as strict matches.
        fallback_threshold = float(summary["Revenue"].median())

        selected = summary[
            summary["Revenue"] >= fallback_threshold
        ].copy()

        selected = selected.sort_values(
            ["Estimated Profit Gap", "Revenue"],
            ascending=[False, False],
        ).head(5)

        classification = "Fallback candidate — not a strict match"

    # ---------------------------------------------------------
    # 8. BUILD STRUCTURED PRODUCT RESULTS
    # ---------------------------------------------------------
    records: list[dict[str, Any]] = []

    for product, row in selected.iterrows():
        profit_share = row["Profit Share (%)"]

        records.append({
            "Product": str(product),
            "Revenue": round(float(row["Revenue"]), 2),
            "Profit": round(float(row["Profit"]), 2),
            "Profit Margin (%)": round(
                float(row["Profit Margin (%)"]), 2
            ),
            "Margin Gap vs Median (pp)": round(
                float(row["Margin Gap vs Median (pp)"]), 2
            ),
            "Revenue Share (%)": round(
                float(row["Revenue Share (%)"]), 2
            ),
            "Profit Share (%)": (
                round(float(profit_share), 2)
                if pd.notna(profit_share)
                else None
            ),
            "Estimated Profit Gap at Median Margin": round(
                float(row["Estimated Profit Gap"]), 2
            ),
            "Records": int(row["Records"]),
            "Classification": classification,
        })

    # ---------------------------------------------------------
    # 9. GENERATE BUSINESS PRIORITY INSIGHTS
    # ---------------------------------------------------------
    if not records:
        answer = (
            "No products met both strict criteria, and no fallback "
            "candidates could be calculated from the available data."
        )

        insight = (
            "Check the available product, revenue, and profit data "
            "before drawing business conclusions."
        )

    else:
        priority = records[0]

        product_name = priority["Product"]
        product_revenue = priority["Revenue"]
        product_profit = priority["Profit"]
        product_margin = priority["Profit Margin (%)"]
        revenue_share = priority["Revenue Share (%)"]
        margin_gap = priority["Margin Gap vs Median (pp)"]
        estimated_gap = priority["Estimated Profit Gap at Median Margin"]

        product_names = ", ".join(
            f"**{row['Product']}**"
            for row in records[:5]
        )

        if is_strict_match:
            answer = (
                f"Found {len(records)} product(s) meeting both strict "
                "criteria for relatively high revenue and low profit "
                f"margin. Priority review candidates include {product_names}. "
                f"**Highest estimated benchmark gap: {product_name}**. "
                f"It generates {format_number(product_revenue)} in revenue "
                f"and {format_number(product_profit)} in profit, with a "
                f"margin of {product_margin:.2f}%. Its illustrative profit "
                f"gap against the median product margin is "
                f"{format_number(estimated_gap)}. This is a scenario "
                "estimate, not guaranteed additional profit."
            )

            insight = (
                f"**Priority:** {product_name}. Its margin is "
                f"{margin_gap:.2f} percentage points below the median "
                f"product margin of {margin_threshold:.2f}%, and it "
                f"contributes {revenue_share:.2f}% of analyzed product "
                f"revenue. If its margin matched the median while revenue "
                f"stayed constant, its illustrative profit gap would be "
                f"{format_number(estimated_gap)}. Strict criteria: product "
                f"revenue at or above the 75th percentile "
                f"({format_number(revenue_threshold)}) and profit margin "
                f"at or below the median. Ranking prioritizes the largest "
                "estimated benchmark gap, then revenue. Investigate unit "
                "costs, pricing, and discounts; the scenario does not prove "
                "that this amount can be recovered."
            )

        else:
            answer = (
                "No products met both strict criteria. The following "
                "fallback candidates are ranked by illustrative profit "
                f"gap against the median product margin: {product_names}. "
                f"First candidate to investigate: {product_name}, with a "
                f"margin of {product_margin:.2f}% and an illustrative "
                f"benchmark gap of {format_number(estimated_gap)}. "
                "These candidates are not strict matches, and the gap "
                "is not guaranteed recoverable profit."
            )

            insight = (
                "No strict matches were found using the 75th-percentile "
                f"revenue threshold ({format_number(revenue_threshold)}) "
                f"and median margin ({margin_threshold:.2f}%). Fallback "
                "candidates use median product revenue "
                f"({format_number(fallback_threshold)}). They are ranked "
                "by illustrative profit gap at the median margin, then "
                "revenue. Treat these amounts as scenario estimates and "
                "investigate costs, pricing, and discounts before "
                "making business decisions."
            )

    # ---------------------------------------------------------
    # 10. RETURN API RESPONSE
    # ---------------------------------------------------------
    return {
        "answer": answer,
        "data": records,
        "insight": insight,
        "rows_analyzed": len(df),
    }


def answer_pricing_discount_review(
    df: pd.DataFrame,
    question: str,
    columns: dict[str, str | None],
) -> dict[str, Any] | None:
    """Flag products for review using available margin and discount evidence."""
    q = question.lower()
    asks_review = bool(
        re.search(r"\b(products?|items?)\b", q)
        and re.search(r"\b(investigat|review|improv|optimi[sz]|pricing|price|discount)\w*\b", q)
        and re.search(r"\b(pricing|price|discount|profit|margin|improv)\w*\b", q)
    )
    if not asks_review:
        return None

    product_col = columns.get("product")
    revenue_col = columns.get("revenue")
    profit_col = columns.get("profit")
    discount_col = columns.get("discount")

    if not product_col:
        return missing_group_column_response("product")
    if not revenue_col or not profit_col:
        missing = []
        if not revenue_col:
            missing.append("revenue")
        if not profit_col:
            missing.append("profit")
        return missing_metric_column_response(" and ".join(missing))

    base = {
        "Product": df[product_col].astype("string"),
        "Revenue": numeric_series(df[revenue_col]),
        "Profit": numeric_series(df[profit_col]),
    }
    if discount_col:
        base["Discount"] = numeric_series(df[discount_col])
    work = pd.DataFrame(base).dropna(subset=["Product", "Revenue", "Profit"])

    if work.empty:
        return {
            "answer": "There are no valid product revenue and profit records to review.",
            "data": [],
            "insight": None,
            "rows_analyzed": len(df),
        }

    aggregations = {
        "Revenue": ("Revenue", "sum"),
        "Profit": ("Profit", "sum"),
        "Records": ("Profit", "count"),
    }
    if discount_col:
        aggregations["Average Discount"] = ("Discount", "mean")

    summary = work.groupby("Product", dropna=True).agg(**aggregations)
    summary = summary[summary["Revenue"] != 0].copy()
    if summary.empty:
        return {
            "answer": "Product profitability cannot be compared because all product revenue totals are zero.",
            "data": [],
            "insight": None,
            "rows_analyzed": len(df),
        }

    summary["Profit Margin (%)"] = summary["Profit"] / summary["Revenue"] * 100
    summary = summary.sort_values(["Profit Margin (%)", "Revenue"], ascending=[True, False]).head(10)

    records = []
    for product, row in summary.iterrows():
        record = {
            "Product": str(product),
            "Revenue": round(float(row["Revenue"]), 2),
            "Profit": round(float(row["Profit"]), 2),
            "Profit Margin (%)": round(float(row["Profit Margin (%)"]), 2),
            "Records": int(row["Records"]),
        }
        if discount_col and pd.notna(row.get("Average Discount")):
            record["Average Discount"] = round(float(row["Average Discount"]), 2)
        records.append(record)

    has_discount = bool(discount_col and "Average Discount" in summary.columns)
    discount_note = (
        " Average discount is included where a discount column was available."
        if has_discount
        else " No recognized discount column was found, so discount effects cannot be compared."
    )
    return {
        "answer": (
            "Products are listed from lowest to higher aggregate profit margin for review: "
            + ", ".join(f"**{record['Product']}** ({record['Profit Margin (%)']:.2f}%)" for record in records[:5])
            + ". Review unit costs, selling prices, discounts, and sales volume before changing pricing or promotions."
        ),
        "data": records,
        "insight": (
            "This is a screening list based on observed product-level revenue and profit, not proof that a particular price or discount caused low profitability."
            + discount_note
        ),
        "rows_analyzed": len(df),
    }

# =========================================================
# SHIPPING MODE REVENUE ANALYSIS
# =========================================================

def answer_shipping_mode_revenue(
    df: pd.DataFrame,
    question: str,
    columns: dict[str, str | None],
) -> dict | None:
    """Find the shipping mode with the highest total revenue."""

    q = question.lower()

    # Only handle questions about the highest revenue by shipping mode.
    asks_shipping_mode = bool(
        re.search(r"\b(shipping|ship)\s+mode\b", q)
        or re.search(r"\b(ship mode|shipping method|delivery method)\b", q)
    )

    asks_highest_revenue = bool(
        re.search(r"\b(highest|maximum|max|most|top|greatest)\b", q)
        and re.search(r"\b(revenue|sales)\b", q)
    )

    if not (asks_shipping_mode and asks_highest_revenue):
        return None

    # Identify the shipping-mode column.
    shipping_column = next(
        (
            col for col in df.columns
            if str(col).strip().lower().replace("_", " ").replace("-", " ")
            in {
                "ship mode",
                "shipping mode",
                "shipping method",
                "delivery method",
            }
        ),
        None,
    )

    revenue_column = columns.get("revenue")

    if not shipping_column or not revenue_column:
        return {
            "answer": (
                "I couldn't compare revenue by shipping mode because "
                "the required shipping-mode or revenue column was not found."
            ),
            "data": [],
            "insight": None,
        }

    # Clean and aggregate revenue by shipping mode.
    working = df[[shipping_column, revenue_column]].copy()
    working[revenue_column] = pd.to_numeric(
        working[revenue_column], errors="coerce"
    )
    working = working.dropna(subset=[shipping_column, revenue_column])

    if working.empty:
        return {
            "answer": "No valid revenue values were found for shipping modes.",
            "data": [],
            "insight": None,
        }

    revenue_by_mode = (
        working.groupby(shipping_column, as_index=False)[revenue_column]
        .sum()
        .sort_values(revenue_column, ascending=False)
        .reset_index(drop=True)
    )

    top_mode = revenue_by_mode.iloc[0]
    mode_name = str(top_mode[shipping_column])
    top_revenue = float(top_mode[revenue_column])

    results = [
        {
            "shipping_mode": str(row[shipping_column]),
            "total_revenue": round(float(row[revenue_column]), 2),
        }
        for _, row in revenue_by_mode.iterrows()
    ]

    return {
        "answer": (
            f"**{mode_name}** generated the highest total revenue, "
            f"at **{top_revenue:,.2f}**, among the shipping modes "
            f"compared."
        ),
        "data": results,
        "insight": (
            f"Compared {len(results)} shipping modes using total revenue."
        ),
        "rows_analyzed": len(df),
    }

# =========================================================
# SHIPPING MODE ORDER COUNT ANALYSIS
# =========================================================

def answer_shipping_mode_order_count(
    df: pd.DataFrame,
    question: str,
    columns: dict[str, str | None],
) -> dict | None:

    # Normalize the question for matching.
    q = question.lower()

    # Identify questions asking for order counts by shipping mode.
    asks_shipping_mode = bool(
        re.search(
            r"\b(shipping|ship)\s+mode\b|\b(shipping method|delivery method)\b",
            q,
        )
    )

    asks_order_count = bool(
        re.search(
            r"\b(orders?|order count|number of orders|most orders|"
            r"fewest orders|least orders|how many)\b",
            q,
        )
    )

    # Let other handlers process unrelated questions.
    if not (asks_shipping_mode and asks_order_count):
        return None

    # Locate the shipping-mode column.
    shipping_column = next(
        (
            col for col in df.columns
            if str(col).strip().lower().replace("_", " ").replace("-", " ")
            in {
                "ship mode",
                "shipping mode",
                "shipping method",
                "delivery method",
            }
        ),
        None,
    )

    # Locate the order ID column.
    order_column = next(
        (
            col for col in df.columns
            if str(col).strip().lower().replace("_", " ").replace("-", " ")
            in {"order id", "order number", "order no", "order"}
        ),
        None,
    )

    # Check that both required columns exist.
    if not shipping_column or not order_column:
        return {
            "answer": (
                "I couldn't count orders by shipping mode because "
                "the shipping-mode or order ID column was not found."
            ),
            "data": [],
            "insight": None,
        }

    # Keep records with valid shipping modes and order IDs.
    working = df[[shipping_column, order_column]].copy()

    working[shipping_column] = (
        working[shipping_column].astype("string").str.strip()
    )
    working[order_column] = (
        working[order_column].astype("string").str.strip()
    )

    working = working.dropna(
        subset=[shipping_column, order_column]
    )

    working = working[
        (working[shipping_column] != "")
        & (working[order_column] != "")
    ]

    if working.empty:
        return {
            "answer": "No valid order records were found.",
            "data": [],
            "insight": None,
        }

    # Count distinct orders for each shipping mode.
    orders_by_mode = (
        working.groupby(shipping_column)[order_column]
        .nunique()
        .reset_index(name="order_count")
        .sort_values("order_count", ascending=False)
        .reset_index(drop=True)
    )

    # Prepare the results for the API response.
    results = [
        {
            "shipping_mode": str(row[shipping_column]),
            "order_count": int(row["order_count"]),
        }
        for _, row in orders_by_mode.iterrows()
    ]

    # Identify the shipping mode with the most orders.
    top_mode = results[0]

    return {
        "answer": (
            f"**{top_mode['shipping_mode']}** handled the most orders, "
            f"with **{top_mode['order_count']:,} distinct orders**."
        ),
        "data": results,
        "insight": (
            f"Compared distinct order counts across "
            f"{len(results)} shipping modes."
        ),
        "rows_analyzed": len(df),
    }

# =========================================================
# SPECIFIC SHIPPING MODE ORDER COUNT ANALYSIS
# =========================================================

def answer_specific_shipping_mode_order_count(
    df: pd.DataFrame,
    question: str,
    columns: dict[str, str | None],
) -> dict | None:

    q = question.lower()

    # Check whether the question asks for an order count.
    asks_order_count = bool(
        re.search(
            r"\b(how many|count|number of|orders?|order count)\b",
            q,
        )
    )

    # Find the shipping-mode column.
    shipping_column = next(
        (
            col for col in df.columns
            if str(col).strip().lower().replace("_", " ").replace("-", " ")
            in {
                "ship mode",
                "shipping mode",
                "shipping method",
                "delivery method",
            }
        ),
        None,
    )

    # Find the order ID column.
    order_column = next(
        (
            col for col in df.columns
            if str(col).strip().lower().replace("_", " ").replace("-", " ")
            in {"order id", "order number", "order no", "order"}
        ),
        None,
    )

    if not asks_order_count or not shipping_column or not order_column:
        return None

    # Match a shipping mode explicitly mentioned in the question.
    available_modes = (
        df[shipping_column]
        .dropna()
        .astype(str)
        .str.strip()
        .unique()
    )

    normalized_question = re.sub(r"[^a-z0-9]+", " ", q).strip()

    matched_mode = next(
        (
            mode for mode in sorted(
                available_modes,
                key=len,
                reverse=True,
            )
            if re.search(
                rf"\b{re.escape(mode.lower())}\b",
                normalized_question,
            )
        ),
        None,
    )

    # Leave questions about ranking all modes to the existing handler.
    if matched_mode is None:
        return None

    # Prepare the data for counting distinct orders.
    working = df[[shipping_column, order_column]].copy()

    working[shipping_column] = (
        working[shipping_column].astype("string").str.strip()
    )
    working[order_column] = (
        working[order_column].astype("string").str.strip()
    )

    working = working.dropna(
        subset=[shipping_column, order_column]
    )

    working = working[
        (working[shipping_column] != "")
        & (working[order_column] != "")
    ]

    # Filter records for the requested shipping mode.
    mode_data = working[
        working[shipping_column].str.lower() == matched_mode.lower()
    ]

    # Count unique order IDs for that mode.
    order_count = int(mode_data[order_column].nunique())

    return {
        "answer": (
            f"**{matched_mode}** shipping handled "
            f"**{order_count:,} distinct orders**."
        ),
        "data": [
            {
                "shipping_mode": matched_mode,
                "order_count": order_count,
            }
        ],
        "insight": (
            f"Counted distinct orders for {matched_mode} shipping."
        ),
        "rows_analyzed": len(mode_data),
    }


# =========================================================
# SPECIFIC SHIPPING MODE REVENUE ANALYSIS
# =========================================================

def answer_specific_shipping_mode_revenue(
    df: pd.DataFrame,
    question: str,
    columns: dict[str, str | None],
) -> dict | None:

    # Normalize the question.
    q = question.lower()

    # Check whether the question asks about shipping mode.
    asks_shipping_mode = bool(
    re.search(
        r"\bshipping\s+mode\b"
        r"|\bship\s+mode\b"
        r"|\bshipping\b"
        r"|\bship\b"
        r"|\bdelivery\s+method\b",
        q,
    )
)

    # Check whether the question asks about revenue or sales.
    asks_revenue = bool(
        re.search(r"\b(revenue|sales)\b", q)
    )

    # Leave unrelated questions to other handlers.
    if not (asks_shipping_mode and asks_revenue):
        return None

    # Identify the shipping-mode column.
    shipping_column = next(
        (
            col for col in df.columns
            if str(col).strip().lower().replace("_", " ").replace("-", " ")
            in {
                "ship mode",
                "shipping mode",
                "shipping method",
                "delivery method",
            }
        ),
        None,
    )

    # Get the revenue column detected by existing column mapping.
    revenue_column = columns.get("revenue")

    # Check that required columns are available.
    if not shipping_column or not revenue_column:
        return {
            "answer": (
                "I couldn't calculate shipping-mode revenue because "
                "the required columns were not found."
            ),
            "data": [],
            "insight": None,
        }

    # Match the shipping mode explicitly mentioned in the question.
    available_modes = (
        df[shipping_column]
        .dropna()
        .astype(str)
        .str.strip()
        .unique()
    )

    normalized_question = re.sub(
        r"[^a-z0-9]+",
        " ",
        q,
    ).strip()

    matched_mode = next(
        (
            mode for mode in sorted(
                available_modes,
                key=len,
                reverse=True,
            )
            if re.search(
                rf"\b{re.escape(mode.lower())}\b",
                normalized_question,
            )
        ),
        None,
    )

    # Leave questions about ranking all modes to the existing handler.
    if matched_mode is None:
        return None

    # Prepare the required columns for analysis.
    working = df[[shipping_column, revenue_column]].copy()

    working[shipping_column] = (
        working[shipping_column].astype("string").str.strip()
    )

    working[revenue_column] = pd.to_numeric(
        working[revenue_column],
        errors="coerce",
    )

    # Remove records with missing shipping modes or invalid revenue.
    working = working.dropna(
        subset=[shipping_column, revenue_column]
    )

    # Select the requested shipping mode.
    mode_data = working[
        working[shipping_column].str.lower() == matched_mode.lower()
    ]

    # Handle cases where no valid records remain.
    if mode_data.empty:
        return {
            "answer": (
                f"No valid revenue records were found for "
                f"{matched_mode} shipping."
            ),
            "data": [],
            "insight": None,
            "rows_analyzed": 0,
        }

    # Calculate the total revenue for the selected shipping mode.
    total_revenue = float(mode_data[revenue_column].sum())

    return {
        "answer": (
            f"Total revenue from **{matched_mode}** shipping was "
            f"**{total_revenue:,.2f}**."
        ),
        "data": [
            {
                "shipping_mode": matched_mode,
                "total_revenue": round(total_revenue, 2),
            }
        ],
        "insight": (
            f"Calculated total revenue for {matched_mode} shipping."
        ),
        "rows_analyzed": len(mode_data),
    }


# =========================================================
# SHIPPING MODE REVENUE CONTRIBUTION ANALYSIS
# =========================================================

def answer_shipping_mode_revenue_contribution(
    df: pd.DataFrame,
    question: str,
    columns: dict[str, str | None],
) -> dict | None:

    q = question.lower()

    asks_contribution = bool(
        re.search(
            r"\b(percentage|percent|share|contribution|proportion)\b",
            q,
        )
    )

    asks_revenue = bool(
        re.search(r"\b(revenue|sales)\b", q)
    )

    asks_shipping = bool(
        re.search(
            r"\b(shipping|ship)\b|\bdelivery method\b",
            q,
        )
    )

    if not (asks_contribution and asks_revenue and asks_shipping):
        return None

    shipping_column = next(
        (
            col for col in df.columns
            if str(col).strip().lower().replace("_", " ").replace("-", " ")
            in {
                "ship mode",
                "shipping mode",
                "shipping method",
                "delivery method",
            }
        ),
        None,
    )

    revenue_column = columns.get("revenue")

    if not shipping_column or not revenue_column:
        return {
            "answer": (
                "I couldn't calculate revenue contribution because "
                "the shipping-mode or revenue column was not found."
            ),
            "data": [],
            "insight": None,
            "rows_analyzed": 0,
        }

    working = df[[shipping_column, revenue_column]].copy()

    working[shipping_column] = (
        working[shipping_column].astype("string").str.strip()
    )

    working[revenue_column] = pd.to_numeric(
        working[revenue_column],
        errors="coerce",
    )

    working = working.dropna(
        subset=[shipping_column, revenue_column]
    )

    if working.empty:
        return {
            "answer": "No valid shipping-mode revenue data was found.",
            "data": [],
            "insight": None,
            "rows_analyzed": 0,
        }

    total_revenue = float(working[revenue_column].sum())

    if total_revenue == 0:
        return {
            "answer": (
                "Revenue contribution percentages cannot be calculated "
                "because total revenue is zero."
            ),
            "data": [],
            "insight": None,
            "rows_analyzed": len(working),
        }

    # Calculate revenue and contribution for each shipping mode.
    summary = (
        working.groupby(shipping_column, dropna=True)[revenue_column]
        .sum()
        .sort_values(ascending=False)
    )

    results = [
        {
            "shipping_mode": str(mode),
            "total_revenue": round(float(revenue), 2),
            "revenue_contribution_pct": round(
                float(revenue) / total_revenue * 100,
                2,
            ),
        }
        for mode, revenue in summary.items()
    ]

    # Identify whether the question asks about one specific mode.
    normalized_question = re.sub(r"[^a-z0-9]+", " ", q).strip()

    matched_mode = next(
        (
            item["shipping_mode"]
            for item in sorted(
                results,
                key=lambda item: len(item["shipping_mode"]),
                reverse=True,
            )
            if re.search(
                rf"\b{re.escape(item['shipping_mode'].lower())}\b",
                normalized_question,
            )
        ),
        None,
    )

    if matched_mode:
        selected = next(
            item for item in results
            if item["shipping_mode"].lower() == matched_mode.lower()
        )

        return {
            "answer": (
                f"**{selected['shipping_mode']}** shipping contributed "
                f"**{selected['revenue_contribution_pct']:.2f}%** of total "
                f"revenue, equivalent to "
                f"**{selected['total_revenue']:,.2f}**."
            ),
            "data": [selected],
            "insight": (
                f"{selected['shipping_mode']} shipping contributed "
                f"{selected['revenue_contribution_pct']:.2f}% "
                f"of total revenue."
            ),
            "rows_analyzed": len(working),
        }

    # Return all modes for comparison questions.
    highest = results[0]

    return {
        "answer": (
            f"**{highest['shipping_mode']}** shipping contributed the "
            f"largest share of revenue at "
            f"**{highest['revenue_contribution_pct']:.2f}%**."
        ),
        "data": results,
        "insight": (
            f"Compared revenue contribution across "
            f"{len(results)} shipping modes."
        ),
        "rows_analyzed": len(working),
    }



# =========================================================
# CATEGORY REVENUE CONTRIBUTION ANALYSIS
# =========================================================

def answer_category_revenue_contribution(
    df: pd.DataFrame,
    question: str,
    columns: dict[str, str | None],
) -> dict | None:

    q = question.lower()

    asks_contribution = bool(
        re.search(
            r"\b(percentage|percent|share|contribution|proportion)\b",
            q,
        )
    )

    asks_revenue = bool(
        re.search(r"\b(revenue|sales)\b", q)
    )

    asks_category = bool(
        re.search(r"\b(category|categories)\b", q)
    )

    asks_top_category = bool(
        re.search(
            r"\b(which|what)\b.*\b(category|categories)\b"
            r".*\b(most|highest|largest|top)\b"
            r"|\b(most|highest|largest|top)\b"
            r".*\b(revenue|sales)\b",
            q,
        )
    )

    if not asks_revenue:
        return None

    # Do not intercept questions explicitly asking for another grouping.
    asks_other_group = bool(
        re.search(
            r"\b(regions?|territories|products?|items?|customers?|clients?)\b",
            q,
         re.I,
        )
    )

    if asks_other_group:
        return None

    if not (asks_contribution or asks_top_category):
        return None

    category_column = columns.get("category")
    revenue_column = columns.get("revenue")

    if not category_column or not revenue_column:
        return None

    working = df[[category_column, revenue_column]].copy()

    working[category_column] = (
        working[category_column]
        .astype("string")
        .str.strip()
    )

    working[revenue_column] = pd.to_numeric(
        working[revenue_column],
        errors="coerce",
    )

    working = working.dropna(
        subset=[category_column, revenue_column]
    )

    working = working[
        working[category_column] != ""
    ]

    if working.empty:
        return {
            "answer": "No valid category revenue data was found.",
            "data": [],
            "insight": None,
            "rows_analyzed": 0,
        }

    total_revenue = float(working[revenue_column].sum())

    if total_revenue == 0:
        return {
            "answer": (
                "Revenue contribution percentages cannot be calculated "
                "because total revenue is zero."
            ),
            "data": [],
            "insight": None,
            "rows_analyzed": len(working),
        }

    summary = (
        working.groupby(category_column)[revenue_column]
        .sum()
        .sort_values(ascending=False)
    )

    results = [
        {
            "category": str(category),
            "total_revenue": round(float(revenue), 2),
            "revenue_contribution_pct": round(
                float(revenue) / total_revenue * 100,
                2,
            ),
        }
        for category, revenue in summary.items()
    ]

    normalized_question = re.sub(
        r"[^a-z0-9]+", " ", q
    ).strip()

    matched_category = next(
        (
            item["category"]
            for item in sorted(
                results,
                key=lambda item: len(item["category"]),
                reverse=True,
            )
            if re.search(
                rf"\b{re.escape(item['category'].lower())}\b",
                normalized_question,
            )
        ),
        None,
    )

    # Handle an explicitly requested category that is not available.
    if (
        asks_contribution
        and asks_revenue
        and not asks_top_category
        and not matched_category
    ):
        category_list = ", ".join(
            sorted(str(category) for category in summary.index)
        )

        return {
            "answer": (
                "I couldn't find the requested category in the dataset. "
                f"Available categories are: {category_list}."
            ),
            "data": [],
            "insight": (
                f"Available categories: {category_list}."
            ),
            "rows_analyzed": len(working),
        }

    if matched_category:
        selected = next(
            item for item in results
            if item["category"].lower()
            == matched_category.lower()
        )

        return {
            "answer": (
                f"**{selected['category']}** contributed "
                f"**{selected['revenue_contribution_pct']:.2f}%** "
                f"of total revenue, equivalent to "
                f"**{selected['total_revenue']:,.2f}**."
            ),
            "data": [selected],
            "insight": (
                f"{selected['category']} contributed "
                f"{selected['revenue_contribution_pct']:.2f}% "
                f"of total revenue."
            ),
            "rows_analyzed": len(working),
        }

    if asks_category or asks_top_category:
        highest = results[0]

        return {
            "answer": (
                f"**{highest['category']}** generated the highest revenue "
                f"contribution at "
                f"**{highest['revenue_contribution_pct']:.2f}%**."
            ),
            "data": results,
            "insight": (
                f"Compared revenue contribution across "
                f"{len(results)} product categories."
            ),
            "rows_analyzed": len(working),
        }

    return None



def answer_average_per_order(
    df: pd.DataFrame,
    question: str,
    columns: dict[str, str | None],
) -> dict | None:
    """Calculate average revenue or profit per distinct order."""

    q = question.lower().strip()

    # Identify the requested metric.
    if not re.search(r"\b(average|avg|mean)\b", q):
        return None

    if not re.search(
        r"\b(per order|per each order|for each order)\b", q
    ):
        return None

    if re.search(r"\bprofit margin\b", q):
        return None

    if re.search(r"\b(profit|profits|profitability)\b", q):
        metric_column = columns.get("profit")
        label = "Average profit per order"

    elif re.search(r"\b(revenue|sales)\b", q):
        metric_column = columns.get("revenue")
        label = "Average revenue per order"

    else:
        return None

    total_rows = len(df)

    # Find the order ID column.
    order_column = next(
        (
            col
            for col in df.columns
            if str(col).strip().lower().replace("_", " ")
            in {"order id", "order number", "order no", "order"}
        ),
        None,
    )

    if not metric_column or not order_column:
        return {
            "answer": (
                "I couldn't calculate the average per order because "
                "the required order ID or metric column was not found."
            ),
            "data": [],
            "insight": None,
            "rows_analyzed": total_rows,
        }

    # Convert metric values using the existing numeric helper.
    values = numeric_series(df[metric_column])

    # Identify valid order IDs.
    order_ids = df[order_column]

    has_order_id = (
        order_ids.notna()
        & order_ids.astype("string").str.strip().ne("").fillna(False)
    )

    # Identify valid numeric metric values.
    has_valid_metric = values.notna()

    # Only rows with both a valid order ID and metric are included.
    valid = has_order_id & has_valid_metric

    # Data-quality counts.
    valid_records = int(valid.sum())

    missing_order_id_records = int((~has_order_id).sum())

    invalid_metric_records = int(
        (has_order_id & ~has_valid_metric).sum()
    )

    excluded_records = total_rows - valid_records

    working = pd.DataFrame({
        "order_id": order_ids.loc[valid],
        "metric_value": values.loc[valid],
    })

    if working.empty:
        return {
            "answer": (
                "No valid order-level values were found. "
                f"All **{total_rows:,} records** were excluded."
            ),
            "data": [
                {
                    "metric": label,
                    "total_rows": total_rows,
                    "valid_records": 0,
                    "excluded_records": excluded_records,
                    "missing_order_id_records": missing_order_id_records,
                    "invalid_metric_records": invalid_metric_records,
                    "order_count": 0,
                }
            ],
            "insight": (
                "Valid records require both a nonblank Order ID "
                "and a valid numeric metric value."
            ),
            "rows_analyzed": total_rows,
        }

    # Aggregate metric values for each distinct order.
    order_totals = (
        working.groupby("order_id", dropna=True)["metric_value"].sum()
    )

    average_value = float(order_totals.mean())
    order_count = int(order_totals.count())

    return {
        "answer": (
            f"{label} is **{average_value:,.2f}** "
            f"across **{order_count:,} orders**. "
            f"Included **{valid_records:,} valid records** "
            f"out of **{total_rows:,} total records**."
        ),
        "data": [
            {
                "metric": label,
                "value": round(average_value, 2),
                "column": str(metric_column),
                "order_count": order_count,
                "total_rows": total_rows,
                "valid_records": valid_records,
                "excluded_records": excluded_records,
                "missing_order_id_records": missing_order_id_records,
                "invalid_metric_records": invalid_metric_records,
            }
        ],
        "insight": (
            "Metric values are first aggregated for each distinct order. "
            "The average is then calculated using those order totals. "
            "Records with missing or blank Order IDs, or invalid "
            "metric values, are excluded."
        ),
        "rows_analyzed": total_rows,
    }

# =========================================================
# MAIN QUESTION ANALYSIS AND ROUTING
# =========================================================

def analyze_question(df: pd.DataFrame, question: str) -> dict[str, Any]:
    q = normalize_month_names(question.strip())
    lower = q.lower()
    columns = get_column_map(df)

    # =========================================================
    # STANDARD RESPONSE HANDLER
    # =========================================================
    def safe_result(result: Any) -> dict[str, Any] | None:
        if isinstance(result, dict):
            result.setdefault("data", [])
            result.setdefault("insight", None)
            result.setdefault("rows_analyzed", len(df))
            return result
        return None

    # =========================================================
    # EMPTY DATASET CHECK
    # =========================================================
    if df.empty:
        return {
            "answer": "The uploaded dataset contains no records to analyze.",
            "data": [],
            "insight": None,
            "rows_analyzed": 0,
        }

    # =========================================================
    # SHIPPING MODE REVENUE RANKING ANALYSIS
    # =========================================================
    result = answer_shipping_mode_revenue(df, q, columns)
    if result is not None:
        return safe_result(result)

    # =========================================================
    # SHIPPING MODE ORDER COUNT ANALYSIS
    # =========================================================
    result = answer_shipping_mode_order_count(df, q, columns)
    if result is not None:
        return safe_result(result)

    # =========================================================
    # SPECIFIC SHIPPING MODE ORDER COUNT ANALYSIS
    # =========================================================
    result = answer_specific_shipping_mode_order_count(df, q, columns)
    if result is not None:
        return safe_result(result)

    # =========================================================
    # SHIPPING MODE REVENUE CONTRIBUTION ANALYSIS
    # =========================================================
    result = answer_shipping_mode_revenue_contribution(df, q, columns)
    if result is not None:
        return safe_result(result)

    # =========================================================
    # CATEGORY REVENUE CONTRIBUTION ANALYSIS
    # =========================================================
    result = answer_category_revenue_contribution(df, q, columns)
    if result is not None:
        return safe_result(result)

    # =========================================================
    # SPECIFIC SHIPPING MODE REVENUE ANALYSIS
    # =========================================================
    result = answer_specific_shipping_mode_revenue(df, q, columns)
    if result is not None:
        return safe_result(result)

   
    # =========================================================
    # AVERAGE PROFIT MARGIN PER ORDER
    # =========================================================
    result = answer_average_profit_margin_per_order(
        df, q, columns
    )
    if result is not None:
        return safe_result(result)


    # =========================================================
    # AVERAGE PER ORDER ANALYSIS
    # =========================================================
    result = answer_average_per_order(df, q, columns)
    if result is not None:
        return safe_result(result)


    # =========================================================
    # OVERALL PROFIT MARGIN ANALYSIS (before broad missing-value intent)
    # =========================================================
    margin_result = answer_profit_margin(df, q, columns)
    if margin_result is not None:
        return safe_result(margin_result)

    # =========================================================
    # DATA QUALITY ANALYSIS
    # =========================================================
    asks_missing = bool(
        re.search(r"\b(missing|nulls?|na|empty)\b", lower)
        and re.search(
            r"\b(values?|data|cells?|entries|records?|dataset)\b",
            lower,
        )
    )

    asks_duplicates = bool(
        re.search(r"\b(duplicates?|duplicated)\b", lower)
    )

    asks_invalid_dates = bool(
        (
            re.search(
                r"\b(invalid|bad|unparseable|incorrect)\b", lower
            )
            and re.search(r"\bdates?\b", lower)
        )
        or re.search(r"\bdate validation\b", lower)
    )

    asks_non_numeric = bool(
        re.search(r"\bnon[- ]?numeric\b", lower)
        or (
            re.search(r"\bnumeric\b", lower)
            and re.search(
                r"\b(invalid|incorrect|check|validate)\b", lower
            )
        )
    )

    quality_phrases = (
        "data quality",
        "data-quality",
        "quality issues",
        "data issues",
        "data problems",
        "data cleanliness",
        "cleanliness of the data",
        "clean the data",
        "data validation issues",
        "main data-quality issues",
        "main data quality issues",
    )

    if (
        sum([
            asks_missing,
            asks_duplicates,
            asks_invalid_dates,
            asks_non_numeric,
        ]) >= 2
        or any(phrase in lower for phrase in quality_phrases)
    ):
        return safe_result(answer_data_quality(df))

    if asks_missing:
        return safe_result(answer_missing_values_by_column(df))

    if asks_duplicates:
        return safe_result(answer_duplicate_rows(df))

    if asks_invalid_dates:
        return safe_result(answer_invalid_dates(df))

    if asks_non_numeric:
        return safe_result(answer_non_numeric_values(df))

    # =========================================================
    # DATASET OVERVIEW ANALYSIS
    # =========================================================
    if any(
        phrase in lower
        for phrase in (
            "dataset overview",
            "describe dataset",
            "about this dataset",
            "dataset information",
            "how many rows",
            "how many columns",
            "data overview",
            "tell me something about this dataset",
        )
    ):
        return safe_result(answer_dataset_overview(df))

    # =========================================================
    # AVAILABLE COLUMNS ANALYSIS
    # =========================================================
    if any(
        phrase in lower
        for phrase in (
            "what columns",
            "list columns",
            "column names",
            "available columns",
            "which columns",
        )
    ):
        return safe_result(answer_available_columns(df))

    # =========================================================
    # CATEGORY PROFIT MARGIN ANALYSIS
    # =========================================================
    result = answer_category_profit_margin(df, q, columns)
    if result is not None:
        return safe_result(result)

    # =========================================================
    # PRODUCT PROFIT MARGIN ANALYSIS
    # =========================================================
    result = answer_product_profit_margin(df, q, columns)
    if result is not None:
        return safe_result(result)

    # =========================================================
    # HIGH REVENUE, LOW PROFIT PRODUCT ANALYSIS
    # =========================================================
    result = answer_high_revenue_low_profit_products(df, q, columns)
    if result is not None:
        return safe_result(result)

    # =========================================================
    # PRICING AND DISCOUNT REVIEW
    # =========================================================
    result = answer_pricing_discount_review(df, q, columns)
    if result is not None:
        return safe_result(result)

    # =========================================================
    # BUSINESS PERFORMANCE SUMMARY
    # =========================================================
    if any(
        phrase in lower
        for phrase in (
            "analyze my overall business performance",
            "analyze overall business performance",
            "overall business performance",
            "business performance summary",
            "summarize business performance",
            "summarize my business",
            "analyze my business performance",
        )
    ):
        return safe_result(
            answer_business_performance_summary(df, columns)
        )

    # =========================================================
    # BUSINESS RECOMMENDATIONS
    # =========================================================
    recommendation_phrases = (
        "recommend",
        "recommendation",
        "suggest",
        "suggestion",
        "business advice",
        "business strategy",
        "actionable insights",
        "what should i do",
        "what should we do",
        "how can i improve",
        "how can we improve",
        "how do i improve",
        "how should i improve",
        "how to improve",
        "improve my business",
        "improve sales",
        "increase profit",
        "increase profits",
        "improve profitability",
        "business insights",
        "ways to improve",
        "action plan",
        "next steps",
    )

    asks_category_focus = bool(
        re.search(
            r"\b(which|what)\s+categor(?:y|ies)\b.*"
            r"\b(focus|improve|profit|prioriti[sz]e)\b",
            lower,
        )
    )

    asks_explicit_ranking = bool(
        re.search(
            r"\b(which|what)\b.*"
            r"\b(highest|lowest|most|least|top|bottom)\b",
            lower,
        )
        and re.search(
            r"\b(category|categories|region|regions|product|products)\b",
            lower,
        )
    )

    asks_for_advice = (
        any(phrase in lower for phrase in recommendation_phrases)
        or asks_category_focus
    )

    if asks_for_advice and (
        not asks_explicit_ranking
        or any(
            phrase in lower
            for phrase in (
                "recommend",
                "recommendation",
                "suggest",
                "suggestion",
                "what should i do",
                "what should we do",
                "action plan",
            )
        )
    ):
        return safe_result(
            answer_business_recommendations(df, columns, q)
        )

    # =========================================================
    # REVENUE DECLINE DIAGNOSIS
    # =========================================================
    result = answer_revenue_decline_diagnosis(df, q, columns)
    if result is not None:
        return safe_result(result)

    # =========================================================
    # PROFIT DECLINE DIAGNOSIS
    # =========================================================
    result = answer_profit_decline_diagnosis(df, q, columns)

    if result is not None:
        asks_for_recommendations = bool(
            re.search(
                r"\b(recommendations?|suggestions?|what should we do|"
                r"how can we improve|action plan|next steps)\b",
                q,
                re.I,
            )
        )

        if asks_for_recommendations:
            recommendation_result = generate_business_recommendations(
                result
            )

            if isinstance(recommendation_result, dict):
                result["recommendations"] = (
                    recommendation_result.get("recommendations", [])
                )
                result["recommendation_insight"] = (
                    recommendation_result.get("insight")
                )

                recommendation_answer = recommendation_result.get(
                    "answer", ""
                )

                if recommendation_answer:
                    existing_answer = result.get("answer", "")
                    result["answer"] = (
                        existing_answer + "\n\n" + recommendation_answer
                        if existing_answer
                        else recommendation_answer
                    )

        return safe_result(result)

    # =========================================================
    # MONTH-BY-MONTH YEAR COMPARISON
    # =========================================================
    result = answer_month_by_month_year_comparison(df, q, columns)
    if result is not None:
        return safe_result(result)

    # =========================================================
    # MULTI-METRIC PERIOD COMPARISON
    # =========================================================
    result = answer_multi_metric_period_comparison(df, q, columns)
    if result is not None:
        return safe_result(result)

    # =========================================================
    # MONTH COMPARISON ANALYSIS
    # =========================================================
    result = answer_month_comparison(df, q, columns)
    if result is not None:
        return safe_result(result)

    # =========================================================
    # YEAR COMPARISON ANALYSIS
    # =========================================================
    result = answer_year_comparison(df, q, columns)
    if result is not None:
        return safe_result(result)

    # =========================================================
    # PERIOD EXTREMES AND RANKINGS
    # =========================================================
    result = answer_period_extreme(df, q, columns)
    if result is not None:
        return safe_result(result)

    # =========================================================
    # MONTH-OVER-MONTH CHANGE ANALYSIS
    # =========================================================
    result = answer_month_over_month_change(df, q, columns)
    if result is not None:
        return safe_result(result)

    # =========================================================
    # MONTH-WISE TOTAL ANALYSIS
    # =========================================================
    asks_month_wise_total = bool(
        re.search(r"\b(month|months)\b", lower)
        and re.search(
            r"\b(wise|by month|each month|every month)\b",
            lower,
        )
        and re.search(
            r"\b(total|totals|profit|revenue|sales)\b",
            lower,
        )
    )

    if asks_month_wise_total:
        trend_df, year_message = filter_by_year(
            df, columns.get("date"), q
        )

        if year_message and trend_df.empty:
            return safe_result({
                "answer": year_message,
                "data": [],
                "insight": None,
                "rows_analyzed": 0,
            })

        result = answer_monthly_trend(trend_df, q, columns)

        if result is not None:
            result["rows_analyzed"] = len(trend_df)
            result["source_rows_analyzed"] = len(trend_df)
            result["periods_returned"] = len(result.get("data", []))
            return safe_result(result)

    # =========================================================
    # TREND ANALYSIS
    # =========================================================
    trend_requested = bool(
        re.search(
            r"\b(monthly|month by month|month-wise|monthwise|"
            r"over time|trend|trends|time series|daily|day by day|"
            r"weekly|week by week|yearly|year by year|annual)\b",
            lower,
        )
        or re.search(
            r"\b(month|months)\b.*\b(wise|by|each|every|total|totals)\b",
            lower,
        )
    )

    if trend_requested:
        trend_df, year_message = filter_by_year(
            df, columns.get("date"), q
        )

        if year_message and trend_df.empty:
            return safe_result({
                "answer": year_message,
                "data": [],
                "insight": None,
                "rows_analyzed": 0,
            })

        if year_message and (
            "no recognized date column" in year_message.lower()
            or "couldn't interpret" in year_message.lower()
        ):
            return safe_result({
                "answer": year_message,
                "data": [],
                "insight": None,
                "rows_analyzed": len(df),
            })

        result = answer_monthly_trend(trend_df, q, columns)

        if result is not None:
            result["rows_analyzed"] = len(trend_df)
            result["source_rows_analyzed"] = len(trend_df)
            result["periods_returned"] = len(result.get("data", []))
            return safe_result(result)

    # =========================================================
    # MULTI-METRIC GROUPED ANALYSIS
    # =========================================================
    result = answer_multi_metric_grouped(df, q, columns)
    if result is not None:
        return safe_result(result)

    # =========================================================
    # MULTI-REGION RANKING ANALYSIS
    # =========================================================
    result = answer_multi_region_ranking(df, q, columns)
    if result is not None:
        return safe_result(result)

    # =========================================================
    # APPLY MONTH AND YEAR FILTERS
    # =========================================================
    filtered_df, filter_message = filter_by_month(
        df, columns.get("date"), q
    )

    if filter_message and filtered_df.empty:
        return safe_result({
            "answer": filter_message,
            "data": [],
            "insight": None,
            "rows_analyzed": 0,
        })

    if filter_message and (
        "no recognized date column" in filter_message.lower()
        or "couldn't interpret" in filter_message.lower()
    ):
        return safe_result({
            "answer": filter_message,
            "data": [],
            "insight": None,
            "rows_analyzed": len(df),
        })

    if not filter_message:
        filtered_df, year_message = filter_by_year(
            df, columns.get("date"), q
        )

        if year_message and filtered_df.empty:
            return safe_result({
                "answer": year_message,
                "data": [],
                "insight": None,
                "rows_analyzed": 0,
            })

        if year_message and (
            "no recognized date column" in year_message.lower()
            or "couldn't interpret" in year_message.lower()
        ):
            return safe_result({
                "answer": year_message,
                "data": [],
                "insight": None,
                "rows_analyzed": len(df),
            })

        filter_message = year_message

    working = filtered_df

    # =========================================================
    # SINGLE-METRIC RANKING ANALYSIS
    # =========================================================
    result = answer_extreme_question(working, q, columns)

    if result is not None:
        if filter_message:
            result["answer"] = (
                filter_message + " " + result.get("answer", "")
            )
        result["rows_analyzed"] = len(working)
        return safe_result(result)

    # =========================================================
    # GROUPED ANALYSIS
    # =========================================================
    result = answer_group_summary(working, q, columns)

    if result is not None:
        if filter_message:
            result["answer"] = (
                filter_message + " " + result.get("answer", "")
            )
        result["rows_analyzed"] = len(working)
        return safe_result(result)

    # =========================================================
    # MULTIPLE OVERALL METRICS ANALYSIS
    # =========================================================
    result = answer_multi_metric_question(working, q, columns)

    if result is not None:
        if filter_message:
            result["answer"] = (
                filter_message + " " + result.get("answer", "")
            )
        result["rows_analyzed"] = len(working)
        return safe_result(result)

    # =========================================================
    # SINGLE TOTAL OR AVERAGE ANALYSIS
    # =========================================================
    result = answer_total_question(working, q, columns)

    if result is not None:
        if filter_message:
            result["answer"] = (
                filter_message + " " + result.get("answer", "")
            )
        result["rows_analyzed"] = len(working)
        return safe_result(result)

    # =========================================================
    # RECORD COUNT ANALYSIS
    # =========================================================
    if re.search(
        r"\b(how many records|number of records|record count|"
        r"how many transactions)\b",
        lower,
    ):
        return safe_result({
            "answer": (
                f"The dataset contains **{len(working):,} records**."
            ),
            "data": [{"records": len(working)}],
            "insight": None,
            "rows_analyzed": len(working),
        })

    # =========================================================
    # GUARANTEED FALLBACK RESPONSE
    # =========================================================
    return {
        "answer": (
            "I couldn't determine the exact analysis from that question. "
            "Try asking for total revenue, total profit, average revenue, "
            "highest-profit product, revenue by region, or a monthly trend."
        ),
        "data": [],
        "insight": None,
        "rows_analyzed": len(working),
    }

# =========================================================
# API ENDPOINT
# =========================================================

@router.post("/ask")
def ask_question(request: QuestionRequest):
    df = get_current_dataset()

    if df is None or df.empty:
        raise HTTPException(
            status_code=400,
            detail="Please upload a dataset before asking a question.",
        )

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=422,
            detail="Question cannot be empty.",
        )

    # A context-dependent follow-up must not silently default to revenue.
    if (
        not user_history(request.history)
        and is_ambiguous_extreme_followup(question)
    ):
        return {
            "question": question,
            "resolved_question": None,
            "answer": (
                "Which metric should I use for the lowest result: revenue, "
                "profit, or quantity? You can also resend this question with "
                "the previous user question in the history field."
            ),
            "data": [],
            "insight": "Conversation context was not provided.",
            "rows_analyzed": len(df),
        }

    resolved_question = resolve_question(question, request.history)

    try:
        result = analyze_question(df.copy(), resolved_question)

        response = {
            "question": question,
            "resolved_question": resolved_question,
            "answer": result.get("answer", ""),
            "data": result.get("data", []),
            "insight": result.get("insight"),
            "rows_analyzed": result.get("rows_analyzed", len(df)),
        }

        # Include optional fields when provided by the analysis handler.
        optional_fields = (
            "quality_summary",
            "source_rows_analyzed",
            "periods_returned",
            "recommendations",
            "recommendation_insight",
        )

        for key in optional_fields:
            if key in result:
                response[key] = result[key]

        # Send only verified analysis summaries to the AI provider.
        recommendations = result.get("recommendations", [])

        analysis_context = {
            "deterministic_answer": result.get("answer", ""),
            "insight": result.get("insight"),
            "rows_analyzed": result.get("rows_analyzed", len(df)),
            "recommendations": (
                recommendations[:10]
                if isinstance(recommendations, list)
                else []
            ),
            "recommendation_insight": result.get(
                "recommendation_insight"
            ),
        }

        response["ai_enhanced"] = False

        try:
            ai_answer = generate_business_response(
                question=resolved_question,
                analysis=analysis_context,
                history=[
                    {
                        "role": message.role,
                        "text": message.text,
                    }
                    for message in request.history
                ],
            )

            if ai_answer:
                response["answer"] = ai_answer
                response["ai_enhanced"] = True

        except AIServiceError:
            logger.warning(
                "Generative AI unavailable. "
                "Returning deterministic analysis response."
            )

        return response

    except HTTPException:
        raise

    except Exception as exc:
        print(f"AI Assistant error: {exc}")

        raise HTTPException(
            status_code=500,
            detail=(
                "An unexpected error occurred while analyzing the dataset. "
                "Check the backend terminal for diagnostic details."
            ),
        )
