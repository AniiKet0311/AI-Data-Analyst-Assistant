
from typing import Literal

from fastapi import APIRouter, HTTPException, Query

import app.api.datasets as datasets
from app.services.anomaly import detect_anomalies


router = APIRouter(
    prefix="/api/anomaly",
    tags=["Anomaly Detection"],
)


@router.get("/detect")
def get_anomalies(
    metric: Literal["revenue", "profit", "quantity"] = Query(
        default="revenue",
        description="Business metric to analyze",
    ),
    multiplier: float = Query(
        default=1.5,
        ge=0.5,
        le=3.0,
        description="IQR sensitivity multiplier",
    ),
    limit: int = Query(
        default=100,
        ge=1,
        le=500,
        description="Maximum anomaly records to return",
    ),
):
    """Detect potential business metric anomalies."""

    df = getattr(datasets, "current_dataset", None)

    if df is None or not hasattr(df, "empty") or df.empty:
        raise HTTPException(
            status_code=400,
            detail="Please upload a dataset before detecting anomalies.",
        )

    try:
        return detect_anomalies(
            df=df.copy(),
            metric=metric,
            multiplier=multiplier,
            limit=limit,
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        print(f"Anomaly detection error: {exc}")

        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred during anomaly detection.",
        ) from exc
