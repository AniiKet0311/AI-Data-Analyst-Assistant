from datetime import date
from io import BytesIO
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse

from app.api import datasets
from app.services.reports import (
    build_business_report,
    generate_excel_report,
    generate_pdf_report,
)

router = APIRouter(prefix="/api/reports", tags=["Business Reports"])


def get_report_data(
    start_date: date | None = None,
    end_date: date | None = None,
    region: str | None = None,
    product: str | None = None,
):
    if datasets.current_dataset is None:
        raise HTTPException(
            status_code=404,
            detail="No dataset uploaded yet. Upload a CSV or Excel file first.",
        )

    if datasets.current_dataset.empty:
        raise HTTPException(
            status_code=400,
            detail="The uploaded dataset is empty.",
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

    filtered_df = datasets.apply_dataset_filters(
        datasets.current_dataset,
        start_date=start_date,
        end_date=end_date,
        region=region,
        product=product,
    )

    if filtered_df.empty:
        raise HTTPException(
            status_code=400,
            detail="No records found for the selected report filters.",
        )

    applied_filters = {
        "start_date": start_date.isoformat() if start_date else None,
        "end_date": end_date.isoformat() if end_date else None,
        "region": region,
        "product": product,
    }

    try:
        return build_business_report(
            filtered_df,
            filename=datasets.current_filename,
            applied_filters=applied_filters,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc


@router.get("/summary")
def get_business_report_summary(
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
    region: str | None = Query(default=None),
    product: str | None = Query(default=None),
):
    return get_report_data(
        start_date=start_date,
        end_date=end_date,
        region=region,
        product=product,
    )


@router.get("/export/pdf")
def export_business_report_pdf(
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
    region: str | None = Query(default=None),
    product: str | None = Query(default=None),
):
    report = get_report_data(
        start_date=start_date,
        end_date=end_date,
        region=region,
        product=product,
    )

    pdf_bytes = generate_pdf_report(report)

    filename = "InsightAI_Business_Report.pdf"

    return StreamingResponse(
        BytesIO(pdf_bytes),
        media_type="application/pdf",
        headers={
            "Content-Disposition": (
                f"attachment; filename*=UTF-8''{quote(filename)}"
            )
        },
    )


@router.get("/export/excel")
def export_business_report_excel(
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
    region: str | None = Query(default=None),
    product: str | None = Query(default=None),
):
    report = get_report_data(
        start_date=start_date,
        end_date=end_date,
        region=region,
        product=product,
    )

    excel_bytes = generate_excel_report(report)

    filename = "InsightAI_Business_Report.xlsx"

    return StreamingResponse(
        BytesIO(excel_bytes),
        media_type=(
            "application/vnd.openxmlformats-officedocument."
            "spreadsheetml.sheet"
        ),
        headers={
            "Content-Disposition": (
                f"attachment; filename*=UTF-8''{quote(filename)}"
            )
        },
    )