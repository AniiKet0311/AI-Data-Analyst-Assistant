from datetime import date, datetime
from io import BytesIO

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from app.api import datasets


def _number(value):
    if value is None or pd.isna(value):
        return None

    result = float(value)

    return round(result, 2) if pd.notna(result) else None


def _group_performance(df, group_column, metric, metric_name, limit=None):
    if group_column is None or metric is None:
        return []

    values = (
        df[group_column]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
        .replace("", "Unknown")
    )

    grouped_data = pd.DataFrame({
        "name": values,
        "value": metric,
    }, index=df.index)

    grouped = (
        grouped_data.groupby("name", as_index=False)["value"]
        .sum(min_count=1)
        .dropna(subset=["value"])
        .sort_values("value", ascending=False)
    )

    if limit is not None:
        grouped = grouped.head(limit)

    return [
        {
            metric_name: str(row["name"]),
            "value": _number(row["value"]),
        }
        for _, row in grouped.iterrows()
    ]


def build_business_report(
    df: pd.DataFrame,
    filename: str | None = None,
    applied_filters: dict | None = None,
):
    if df is None or df.empty:
        raise ValueError("No records are available for the selected filters.")

    revenue, revenue_method = datasets.get_revenue_data(df)
    profit, profit_column = datasets.get_profit_data(df)

    order_column = datasets.find_column(
        df, datasets.ORDER_CANDIDATES
    )
    region_column = datasets.find_column(
        df, datasets.REGION_CANDIDATES
    )
    product_column = datasets.find_column(
        df, datasets.PRODUCT_CANDIDATES
    )
    date_column = datasets.find_column(
        df, datasets.DATE_CANDIDATES
    )
    quantity_column = datasets.find_column(
        df, {"quantity", "qty", "units", "unitsold"}
    )

    total_revenue = (
        _number(revenue.sum(min_count=1))
        if revenue is not None and revenue.notna().any()
        else None
    )

    total_profit = (
        _number(profit.sum(min_count=1))
        if profit is not None and profit.notna().any()
        else None
    )

    total_orders = (
        int(df[order_column].nunique())
        if order_column is not None
        else int(len(df))
    )

    average_order_value = (
        _number(total_revenue / total_orders)
        if total_revenue is not None and total_orders > 0
        else None
    )

    profit_margin = (
        _number((total_profit / total_revenue) * 100)
        if total_profit is not None
        and total_revenue not in (None, 0)
        else None
    )

    quantity = (
        datasets.to_numeric_series(df[quantity_column])
        if quantity_column is not None
        else None
    )

    total_quantity = (
        _number(quantity.sum(min_count=1))
        if quantity is not None and quantity.notna().any()
        else None
    )

    revenue_by_region = _group_performance(
        df, region_column, revenue, "region"
    )
    profit_by_region = _group_performance(
        df, region_column, profit, "region"
    )
    revenue_by_product = _group_performance(
        df, product_column, revenue, "product", limit=10
    )
    profit_by_product = _group_performance(
        df, product_column, profit, "product", limit=10
    )

    quantity_by_product = _group_performance(
        df, product_column, quantity, "product", limit=10
    )

    revenue_trend = []
    profit_trend = []

    if date_column is not None:
        parsed_dates = pd.to_datetime(
            df[date_column],
            errors="coerce",
            utc=True,
        ).dt.tz_localize(None)

        trend_data = pd.DataFrame({
            "month": parsed_dates.dt.to_period("M").astype("string"),
        }, index=df.index)

        if revenue is not None:
            trend_data["revenue"] = revenue

            grouped = (
                trend_data.dropna(subset=["month", "revenue"])
                .groupby("month", as_index=False)["revenue"]
                .sum(min_count=1)
                .dropna(subset=["revenue"])
                .sort_values("month")
            )

            revenue_trend = [
                {
                    "month": str(row["month"]),
                    "revenue": _number(row["revenue"]),
                }
                for _, row in grouped.iterrows()
            ]

        if profit is not None:
            trend_data["profit"] = profit

            grouped = (
                trend_data.dropna(subset=["month", "profit"])
                .groupby("month", as_index=False)["profit"]
                .sum(min_count=1)
                .dropna(subset=["profit"])
                .sort_values("month")
            )

            profit_trend = [
                {
                    "month": str(row["month"]),
                    "profit": _number(row["profit"]),
                }
                for _, row in grouped.iterrows()
            ]

    insights = []
    recommendations = []

    if total_revenue is not None:
        insights.append(
            f"Total revenue for the selected dataset is "
            f"{total_revenue:,.2f}."
        )

    if total_profit is not None and profit_margin is not None:
        insights.append(
            f"Total profit is {total_profit:,.2f}, with a "
            f"profit margin of {profit_margin:.2f}%."
        )

    if revenue_by_region:
        best_region = revenue_by_region[0]
        insights.append(
            f"{best_region['region']} is the highest-revenue region "
            f"at {best_region['value']:,.2f}."
        )
        recommendations.append(
            f"Review the practices contributing to revenue in "
            f"{best_region['region']} and assess whether they can "
            "be replicated in other regions."
        )

    if revenue_by_product:
        best_product = revenue_by_product[0]
        insights.append(
            f"{best_product['product']} is the top product by revenue "
            f"at {best_product['value']:,.2f}."
        )
        recommendations.append(
            f"Monitor demand, availability, and profitability for "
            f"{best_product['product']}."
        )

    if profit_margin is not None:
        if profit_margin < 0:
            recommendations.append(
                "Investigate operating costs, pricing, and loss-making "
                "transactions because the overall profit margin is negative."
            )
        elif profit_margin < 10:
            recommendations.append(
                "Review pricing and operating costs to identify "
                "opportunities to improve the profit margin."
            )
        else:
            recommendations.append(
                "Monitor profit margin regularly to maintain "
                "the current profitability."
            )

    if not insights:
        insights.append(
            "The selected dataset does not contain enough recognized "
            "business metrics to generate detailed financial insights."
        )

    if not recommendations:
        recommendations.append(
            "Add recognized revenue, profit, date, region, or product "
            "columns to enable more detailed business recommendations."
        )

    return {
        "filename": filename,
        "generated_at": datetime.now().astimezone().isoformat(),
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "total_revenue": total_revenue,
        "total_profit": total_profit,
        "total_orders": total_orders,
        "average_order_value": average_order_value,
        "profit_margin": profit_margin,
        "total_quantity": total_quantity,
        "revenue_available": total_revenue is not None,
        "profit_available": total_profit is not None,
        "quantity_available": total_quantity is not None,
        "revenue_method": revenue_method,
        "profit_column": profit_column,
        "revenue_by_region": revenue_by_region,
        "profit_by_region": profit_by_region,
        "revenue_by_product": revenue_by_product,
        "profit_by_product": profit_by_product,
        "quantity_by_product": quantity_by_product,
        "revenue_trend": revenue_trend,
        "profit_trend": profit_trend,
        "insights": insights,
        "recommendations": recommendations,
        "applied_filters": applied_filters or {},
    }


def _format_value(value):
    if value is None:
        return "N/A"

    if isinstance(value, (int, float)):
        return f"{value:,.2f}"

    return str(value)


def generate_excel_report(report: dict) -> bytes:
    workbook = Workbook()

    summary = workbook.active
    summary.title = "Executive Summary"

    summary.append(["INSIGHTAI - BUSINESS REPORT"])
    summary.append(["Source Dataset", report.get("filename") or "Unknown"])
    summary.append(["Generated At", report.get("generated_at", "")])
    summary.append(["Records Analyzed", report["rows"]])
    summary.append(["Columns", report["columns"]])
    summary.append([])
    summary.append(["Business Metric", "Value"])

    metrics = [
        ("Total Revenue", report["total_revenue"]),
        ("Total Profit", report["total_profit"]),
        ("Total Orders", report["total_orders"]),
        ("Average Order Value", report["average_order_value"]),
        ("Profit Margin (%)", report["profit_margin"]),
        ("Total Quantity", report["total_quantity"]),
    ]

    for label, value in metrics:
        summary.append([label, value if value is not None else "N/A"])

    summary.append([])
    summary.append(["KEY BUSINESS INSIGHTS"])

    for insight in report["insights"]:
        summary.append([insight])

    summary.append([])
    summary.append(["ACTIONABLE RECOMMENDATIONS"])

    for recommendation in report["recommendations"]:
        summary.append([recommendation])

    sheet_data = [
        ("Regional Revenue", "revenue_by_region", "region"),
        ("Regional Profit", "profit_by_region", "region"),
        ("Product Revenue", "revenue_by_product", "product"),
        ("Product Profit", "profit_by_product", "product"),
        ("Product Quantity", "quantity_by_product", "product"),
    ]

    for sheet_name, key, name_key in sheet_data:
        sheet = workbook.create_sheet(sheet_name)
        sheet.append([name_key.title(), "Value"])

        for item in report[key]:
            sheet.append([item[name_key], item["value"]])

    for sheet_name, key, metric in [
        ("Revenue Trend", "revenue_trend", "revenue"),
        ("Profit Trend", "profit_trend", "profit"),
    ]:
        sheet = workbook.create_sheet(sheet_name)
        sheet.append(["Month", metric.title()])

        for item in report[key]:
            sheet.append([item["month"], item[metric]])

    filters_sheet = workbook.create_sheet("Applied Filters")
    filters_sheet.append(["Filter", "Value"])

    for key, value in report["applied_filters"].items():
        filters_sheet.append([key, value if value is not None else "All"])

    header_fill = PatternFill(
        fill_type="solid",
        fgColor="273B80",
    )

    for sheet in workbook.worksheets:
        sheet.freeze_panes = "A2"

        for cell in sheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = header_fill
            cell.alignment = Alignment(
                horizontal="center",
                vertical="center",
            )

        for column_cells in sheet.columns:
            column_letter = get_column_letter(
                column_cells[0].column
            )

            max_length = max(
                len(str(cell.value or ""))
                for cell in column_cells
            )

            sheet.column_dimensions[column_letter].width = min(
                max(max_length + 3, 14),
                55,
            )

    output = BytesIO()
    workbook.save(output)

    return output.getvalue()


def generate_pdf_report(report: dict) -> bytes:
    output = BytesIO()

    document = SimpleDocTemplate(
        output,
        pagesize=landscape(A4),
        rightMargin=15 * mm,
        leftMargin=15 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        textColor=colors.HexColor("#273B80"),
        alignment=TA_CENTER,
        spaceAfter=8,
    )

    heading_style = ParagraphStyle(
        "ReportHeading",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#273B80"),
        spaceBefore=12,
        spaceAfter=6,
    )

    body_style = styles["BodyText"]

    story = [
        Paragraph("InsightAI - Business Performance Report", title_style),
        Paragraph(
            f"Dataset: {report.get('filename') or 'Unknown'}",
            body_style,
        ),
        Paragraph(
            f"Generated: {report.get('generated_at', '')}",
            body_style,
        ),
        Spacer(1, 12),
        Paragraph("Executive Summary", heading_style),
    ]

    summary_rows = [
        ["Business Metric", "Value"],
        ["Records Analyzed", _format_value(report["rows"])],
        ["Total Revenue", _format_value(report["total_revenue"])],
        ["Total Profit", _format_value(report["total_profit"])],
        ["Total Orders", _format_value(report["total_orders"])],
        ["Average Order Value", _format_value(report["average_order_value"])],
        ["Profit Margin (%)", _format_value(report["profit_margin"])],
        ["Total Quantity", _format_value(report["total_quantity"])],
    ]

    summary_table = Table(
        summary_rows,
        colWidths=[65 * mm, 55 * mm],
    )
    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#273B80")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("PADDING", (0, 0), (-1, -1), 7),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))

    story.extend([summary_table, Spacer(1, 12)])

    def add_section(title, rows, first_heading, second_heading):
        story.append(Paragraph(title, heading_style))

        if not rows:
            story.append(Paragraph("No data available.", body_style))
            return

        table_data = [[first_heading, second_heading]]

        for item in rows:
            table_data.append([
                item.get(first_heading.lower(), ""),
                _format_value(item.get("value")),
            ])

        table = Table(table_data, repeatRows=1)
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#273B80")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
            ("PADDING", (0, 0), (-1, -1), 6),
        ]))

        story.append(table)

    add_section(
        "Regional Revenue",
        report["revenue_by_region"],
        "Region",
        "Revenue",
    )
    add_section(
        "Regional Profit",
        report["profit_by_region"],
        "Region",
        "Profit",
    )
    add_section(
        "Top Products by Revenue",
        report["revenue_by_product"],
        "Product",
        "Revenue",
    )
    add_section(
        "Top Products by Profit",
        report["profit_by_product"],
        "Product",
        "Profit",
    )

    story.append(Paragraph("Monthly Revenue Trend", heading_style))

    for item in report["revenue_trend"]:
        story.append(Paragraph(
            f"{item['month']}: {_format_value(item['revenue'])}",
            body_style,
        ))

    story.append(Paragraph("Monthly Profit Trend", heading_style))

    for item in report["profit_trend"]:
        story.append(Paragraph(
            f"{item['month']}: {_format_value(item['profit'])}",
            body_style,
        ))

    story.append(Paragraph("Key Business Insights", heading_style))

    for insight in report["insights"]:
        story.append(Paragraph(f"&bull; {insight}", body_style))
        story.append(Spacer(1, 4))

    story.append(Paragraph("Actionable Recommendations", heading_style))

    for recommendation in report["recommendations"]:
        story.append(Paragraph(f"&bull; {recommendation}", body_style))
        story.append(Spacer(1, 4))

    story.append(Paragraph("Applied Filters", heading_style))

    for key, value in report["applied_filters"].items():
        story.append(Paragraph(
            f"{key.replace('_', ' ').title()}: "
            f"{value if value is not None else 'All'}",
            body_style,
        ))

    document.build(story)

    return output.getvalue()