from app.api import forecasting
import pandas as pd
import pytest
from io import BytesIO
from fastapi.testclient import TestClient

from app.main import app
from app.api import assistant
from app.api import datasets


# =========================================================
# TEST CLIENT
# =========================================================

@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


# =========================================================
# TEST DATA
# =========================================================

@pytest.fixture
def sample_df():
    """Small business dataset for integration testing."""
    return pd.DataFrame({
        "Order Date": [
            "2025-01-01",
            "2025-01-02",
            "2025-01-03",
            "2025-01-04",
        ],
        "Order ID": [
            "ORD001",
            "ORD002",
            "ORD003",
            "ORD004",
        ],
        "Product": [
            "Laptop",
            "Laptop",
            "Mouse",
            "Keyboard",
        ],
        "Region": [
            "East",
            "East",
            "West",
            "West",
        ],
        "Total Revenue": [
            100.0,
            200.0,
            150.0,
            50.0,
        ],
        "Profit": [
            20.0,
            30.0,
            25.0,
            5.0,
        ],
        "Quantity": [
            1,
            2,
            3,
            1,
        ],
    })


@pytest.fixture
def uploaded_dataset(monkeypatch, sample_df):
    """Make a dataset available to the API."""
    monkeypatch.setattr(
        assistant.datasets,
        "current_dataset",
        sample_df,
    )

    return sample_df


# =========================================================
# APPLICATION HEALTH ENDPOINTS
# =========================================================

def test_root_endpoint(client):
    """Root endpoint should confirm that the API is running."""

    response = client.get("/")

    assert response.status_code == 200

    assert response.json() == {
        "message": "AI Business Analyst Assistant API is running",
        "status": "success",
    }


def test_health_endpoint(client):
    """Health endpoint should return healthy status."""

    response = client.get("/api/health")

    assert response.status_code == 200

    assert response.json() == {
        "status": "healthy",
        "service": "AI Business Analyst Assistant",
    }


# =========================================================
# ASSISTANT API VALIDATION
# =========================================================

def test_ask_api_without_dataset(client, monkeypatch):
    """API should reject requests when no dataset is available."""

    monkeypatch.setattr(
        assistant.datasets,
        "current_dataset",
        None,
    )

    response = client.post(
        "/api/assistant/ask",
        json={
            "question": "Show total revenue",
        },
    )

    assert response.status_code == 400

    assert response.json()["detail"] == (
        "Please upload a dataset before asking a question."
    )


def test_ask_api_with_empty_question(client, uploaded_dataset):
    """API should reject an empty question."""

    response = client.post(
        "/api/assistant/ask",
        json={
            "question": "   ",
        },
    )

    assert response.status_code == 422

    assert response.json()["detail"] == "Question cannot be empty."


def test_ask_api_with_missing_question(client, uploaded_dataset):
    """API should reject a request without the question field."""

    response = client.post(
        "/api/assistant/ask",
        json={},
    )

    assert response.status_code == 422


# =========================================================
# SUCCESSFUL ASSISTANT API REQUEST
# =========================================================

def test_ask_api_successful_response(
    client,
    uploaded_dataset,
    monkeypatch,
):
    """API should return a successful analysis response."""

    monkeypatch.setattr(
        assistant,
        "resolve_question",
        lambda question, history: question,
    )

    monkeypatch.setattr(
        assistant,
        "analyze_question",
        lambda df, question: {
            "answer": "Total revenue is 500.00.",
            "data": [
                {
                    "metric": "Total Revenue",
                    "value": 500.0,
                }
            ],
            "insight": "Revenue analysis completed.",
            "rows_analyzed": 4,
        },
    )

    response = client.post(
        "/api/assistant/ask",
        json={
            "question": "Show total revenue",
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["question"] == "Show total revenue"

    assert result["resolved_question"] == "Show total revenue"

    assert result["answer"] == "Total revenue is 500.00."

    assert result["data"] == [
        {
            "metric": "Total Revenue",
            "value": 500.0,
        }
    ]

    assert result["insight"] == "Revenue analysis completed."

    assert result["rows_analyzed"] == 4



# =========================================================
# DATASET UPLOAD INTEGRATION TESTS
# =========================================================

def test_upload_csv_success(client, monkeypatch):
    """Valid CSV should upload successfully."""

    monkeypatch.setattr(datasets, "current_dataset", None)
    monkeypatch.setattr(datasets, "current_filename", None)

    csv_content = (
        "Order ID,Product,Total Revenue,Profit\n"
        "ORD001,Laptop,100,20\n"
        "ORD002,Mouse,200,30\n"
    )

    response = client.post(
        "/api/datasets/upload",
        files={
            "file": (
                "sales.csv",
                csv_content.encode("utf-8"),
                "text/csv",
            )
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["filename"] == "sales.csv"
    assert result["rows"] == 2
    assert result["columns"] == 4

    assert result["column_names"] == [
        "Order ID",
        "Product",
        "Total Revenue",
        "Profit",
    ]

    assert datasets.current_dataset is not None
    assert len(datasets.current_dataset) == 2
    assert datasets.current_filename == "sales.csv"


def test_upload_excel_success(client, monkeypatch):
    """Valid XLSX file should upload successfully."""

    monkeypatch.setattr(datasets, "current_dataset", None)
    monkeypatch.setattr(datasets, "current_filename", None)

    df = pd.DataFrame({
        "Order ID": ["ORD001", "ORD002"],
        "Product": ["Laptop", "Mouse"],
        "Total Revenue": [100, 200],
        "Profit": [20, 30],
    })

    excel_buffer = BytesIO()
    df.to_excel(excel_buffer, index=False)

    response = client.post(
        "/api/datasets/upload",
        files={
            "file": (
                "sales.xlsx",
                excel_buffer.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["filename"] == "sales.xlsx"
    assert result["rows"] == 2
    assert result["columns"] == 4

    assert datasets.current_dataset is not None
    assert len(datasets.current_dataset) == 2
    assert datasets.current_filename == "sales.xlsx"


def test_upload_unsupported_file_type(client):
    """Unsupported file extensions should be rejected."""

    response = client.post(
        "/api/datasets/upload",
        files={
            "file": (
                "sales.txt",
                b"Some text content",
                "text/plain",
            )
        },
    )

    assert response.status_code == 400

    assert response.json()["detail"] == (
        "Unsupported file type. Upload a CSV or Excel file."
    )


def test_upload_empty_file(client):
    """An empty uploaded file should be rejected."""

    response = client.post(
        "/api/datasets/upload",
        files={
            "file": (
                "empty.csv",
                b"",
                "text/csv",
            )
        },
    )

    assert response.status_code == 400

    assert response.json()["detail"] == (
        "The uploaded file is empty."
    )


def test_upload_invalid_excel_file(client):
    """Invalid Excel content should be rejected."""

    response = client.post(
        "/api/datasets/upload",
        files={
            "file": (
                "invalid.xlsx",
                b"This is not a valid Excel file.",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )

    assert response.status_code == 400

    assert response.json()["detail"] == (
        "Could not read the file. Check that it is a valid "
        "CSV or Excel file."
    )


def test_upload_dataset_without_data_rows(client):
    """CSV files without data rows should be rejected."""

    csv_content = "Order ID,Product,Total Revenue\n"

    response = client.post(
        "/api/datasets/upload",
        files={
            "file": (
                "empty_dataset.csv",
                csv_content.encode("utf-8"),
                "text/csv",
            )
        },
    )

    assert response.status_code == 400

    assert response.json()["detail"] == (
        "The uploaded dataset contains no data rows."
    )


def test_upload_duplicate_equivalent_columns(client):
    """Equivalent normalized column names should be rejected."""

    df = pd.DataFrame(
        [
            ["ORD001", "Laptop", 100],
            ["ORD002", "Mouse", 200],
        ],
        columns=[
            "Order ID",
            "Order-ID",
            "Total Revenue",
        ],
    )

    excel_buffer = BytesIO()
    df.to_excel(excel_buffer, index=False)

    response = client.post(
        "/api/datasets/upload",
        files={
            "file": (
                "duplicate_columns.xlsx",
                excel_buffer.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )

    assert response.status_code == 400

    assert response.json()["detail"] == (
        "Duplicate or equivalent column names were found. "
        "Rename them and upload the file again."
    )


def test_upload_file_exceeding_size_limit(client):
    """Files larger than 25 MB should be rejected."""

    oversized_content = b"x" * (25 * 1024 * 1024 + 1)

    response = client.post(
        "/api/datasets/upload",
        files={
            "file": (
                "large.csv",
                oversized_content,
                "text/csv",
            )
        },
    )

    assert response.status_code == 413

    assert response.json()["detail"] == (
        "File too large. Maximum upload size is 25 MB."
    )


def test_failed_upload_preserves_existing_dataset(
    client,
    monkeypatch,
):
    """Failed uploads should not replace the active dataset."""

    existing_df = pd.DataFrame({
        "Order ID": ["ORD001"],
        "Total Revenue": [100],
    })

    monkeypatch.setattr(
        datasets,
        "current_dataset",
        existing_df,
    )

    monkeypatch.setattr(
        datasets,
        "current_filename",
        "existing.csv",
    )

    response = client.post(
        "/api/datasets/upload",
        files={
            "file": (
                "invalid.txt",
                b"Invalid file",
                "text/plain",
            )
        },
    )

    assert response.status_code == 400

    assert datasets.current_dataset is existing_df
    assert datasets.current_filename == "existing.csv"

# =========================================================
# DATASET FILTER OPTIONS API INTEGRATION TESTS
# =========================================================

def test_filters_api_without_dataset(client, monkeypatch):
    """Filters API should reject requests when no dataset is available."""

    monkeypatch.setattr(datasets, "current_dataset", None)
    monkeypatch.setattr(datasets, "current_filename", None)

    response = client.get("/api/datasets/filters")

    assert response.status_code == 404

    assert response.json()["detail"] == (
        "No dataset uploaded yet. Upload a CSV or Excel file first."
    )


def test_filters_api_returns_correct_options(
    client,
    uploaded_dataset,
    monkeypatch,
):
    """Filters API should return detected columns and available options."""

    monkeypatch.setattr(
        datasets,
        "current_filename",
        "sales_data.csv",
    )

    response = client.get("/api/datasets/filters")

    assert response.status_code == 200

    result = response.json()

    assert result["filename"] == "sales_data.csv"

    assert result["date_column"] == "Order Date"
    assert result["region_column"] == "Region"
    assert result["product_column"] == "Product"

    assert result["regions"] == ["East", "West"]

    assert result["products"] == [
        "Keyboard",
        "Laptop",
        "Mouse",
    ]

    assert result["date_min"] == "2025-01-01"
    assert result["date_max"] == "2025-01-04"


def test_filters_api_removes_duplicates_and_empty_values(
    client,
    monkeypatch,
):
    """Filter options should exclude duplicates, blanks and null values."""

    df = pd.DataFrame({
        "Order Date": [
            "2025-01-03",
            "2025-01-01",
            "invalid-date",
            None,
            "2025-01-02",
        ],
        "Region": [
            "West",
            " East ",
            "East",
            "",
            None,
        ],
        "Product": [
            "Mouse",
            "Laptop",
            "Mouse",
            " ",
            None,
        ],
    })

    monkeypatch.setattr(datasets, "current_dataset", df)
    monkeypatch.setattr(
        datasets,
        "current_filename",
        "cleaning_test.csv",
    )

    response = client.get("/api/datasets/filters")

    assert response.status_code == 200

    result = response.json()

    assert result["regions"] == ["East", "West"]

    assert result["products"] == [
        "Laptop",
        "Mouse",
    ]

    assert result["date_min"] == "2025-01-01"
    assert result["date_max"] == "2025-01-03"


def test_filters_api_handles_missing_optional_columns(
    client,
    monkeypatch,
):
    """Missing date, region and product columns should be handled safely."""

    df = pd.DataFrame({
        "Order ID": ["ORD001", "ORD002"],
        "Total Revenue": [100, 200],
    })

    monkeypatch.setattr(datasets, "current_dataset", df)
    monkeypatch.setattr(
        datasets,
        "current_filename",
        "minimal_dataset.csv",
    )

    response = client.get("/api/datasets/filters")

    assert response.status_code == 200

    result = response.json()

    assert result["filename"] == "minimal_dataset.csv"

    assert result["date_column"] is None
    assert result["region_column"] is None
    assert result["product_column"] is None

    assert result["regions"] == []
    assert result["products"] == []

    assert result["date_min"] is None
    assert result["date_max"] is None

# =========================================================
# DATASET ANALYTICS API INTEGRATION TESTS
# =========================================================

def test_analytics_api_without_dataset(client, monkeypatch):
    """Analytics API should reject requests without an uploaded dataset."""

    monkeypatch.setattr(datasets, "current_dataset", None)

    response = client.get("/api/datasets/analytics")

    assert response.status_code == 404

    assert response.json()["detail"] == (
        "No dataset uploaded yet. Upload a CSV or Excel file first."
    )


def test_analytics_api_returns_correct_results(
    client,
    uploaded_dataset,
    monkeypatch,
):
    """Analytics API should return correct baseline calculations."""

    monkeypatch.setattr(
        datasets,
        "current_filename",
        "sales_data.csv",
    )

    response = client.get("/api/datasets/analytics")

    assert response.status_code == 200

    result = response.json()

    assert result["filename"] == "sales_data.csv"
    assert result["rows"] == 4
    assert result["columns"] == 7

    assert result["total_revenue"] == 500.0
    assert result["total_profit"] == 80.0
    assert result["profit_available"] is True

    assert result["total_orders"] == 4
    assert result["average_order_value"] == 125.0

    assert result["revenue_available"] is True

    assert result["revenue_by_region"] == [
        {"region": "East", "revenue": 300.0},
        {"region": "West", "revenue": 200.0},
    ]

    assert result["profit_by_region"] == [
        {"region": "East", "profit": 50.0},
        {"region": "West", "profit": 30.0},
    ]

    assert result["top_products"] == [
        {"product": "Laptop", "revenue": 300.0},
        {"product": "Mouse", "revenue": 150.0},
        {"product": "Keyboard", "revenue": 50.0},
    ]

    assert result["revenue_trend"] == [
        {"date": "2025-01", "revenue": 500.0},
    ]

    assert result["profit_trend"] == [
        {"date": "2025-01", "profit": 80.0},
    ]

    assert result["applied_filters"] == {
        "start_date": None,
        "end_date": None,
        "region": None,
        "product": None,
    }


def test_analytics_api_with_date_filters(
    client,
    uploaded_dataset,
):
    """Analytics API should correctly apply date filters."""

    response = client.get(
        "/api/datasets/analytics",
        params={
            "start_date": "2025-01-02",
            "end_date": "2025-01-03",
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["rows"] == 2
    assert result["total_revenue"] == 350.0
    assert result["total_profit"] == 55.0
    assert result["total_orders"] == 2
    assert result["average_order_value"] == 175.0

    assert result["applied_filters"]["start_date"] == "2025-01-02"
    assert result["applied_filters"]["end_date"] == "2025-01-03"


def test_analytics_api_with_region_filter(
    client,
    uploaded_dataset,
):
    """Analytics API should filter results by region."""

    response = client.get(
        "/api/datasets/analytics",
        params={"region": "East"},
    )

    assert response.status_code == 200

    result = response.json()

    assert result["rows"] == 2
    assert result["total_revenue"] == 300.0
    assert result["total_profit"] == 50.0
    assert result["total_orders"] == 2
    assert result["average_order_value"] == 150.0

    assert result["applied_filters"]["region"] == "East"


def test_analytics_api_with_product_filter(
    client,
    uploaded_dataset,
):
    """Analytics API should filter results by product."""

    response = client.get(
        "/api/datasets/analytics",
        params={"product": "Laptop"},
    )

    assert response.status_code == 200

    result = response.json()

    assert result["rows"] == 2
    assert result["total_revenue"] == 300.0
    assert result["total_profit"] == 50.0
    assert result["total_orders"] == 2
    assert result["average_order_value"] == 150.0

    assert result["applied_filters"]["product"] == "Laptop"


def test_analytics_api_with_combined_filters(
    client,
    uploaded_dataset,
):
    """Analytics API should correctly combine multiple filters."""

    response = client.get(
        "/api/datasets/analytics",
        params={
            "start_date": "2025-01-02",
            "end_date": "2025-01-03",
            "region": "East",
            "product": "Laptop",
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["rows"] == 1
    assert result["total_revenue"] == 200.0
    assert result["total_profit"] == 30.0
    assert result["total_orders"] == 1
    assert result["average_order_value"] == 200.0

    assert result["applied_filters"] == {
        "start_date": "2025-01-02",
        "end_date": "2025-01-03",
        "region": "East",
        "product": "Laptop",
    }


def test_analytics_api_rejects_invalid_date_range(
    client,
    uploaded_dataset,
):
    """Start date should not be later than end date."""

    response = client.get(
        "/api/datasets/analytics",
        params={
            "start_date": "2025-01-04",
            "end_date": "2025-01-01",
        },
    )

    assert response.status_code == 400

    assert response.json()["detail"] == (
        "start_date must be on or before end_date."
    )


@pytest.mark.parametrize(
    ("filter_params", "expected_detail"),
    [
        (
            {"start_date": "2025-01-01"},
            (
                "Date filtering is unavailable because "
                "no recognized date column was found."
            ),
        ),
        (
            {"region": "East"},
            (
                "Region filtering is unavailable because "
                "no recognized region column was found."
            ),
        ),
        (
            {"product": "Laptop"},
            (
                "Product filtering is unavailable because "
                "no recognized product column was found."
            ),
        ),
    ],
)
def test_analytics_api_rejects_unavailable_filters(
    client,
    monkeypatch,
    filter_params,
    expected_detail,
):
    """Analytics API should reject filters without matching columns."""

    df = pd.DataFrame({
        "Order ID": ["ORD001", "ORD002"],
        "Total Revenue": [100, 200],
        "Profit": [20, 30],
    })

    monkeypatch.setattr(datasets, "current_dataset", df)
    monkeypatch.setattr(
        datasets,
        "current_filename",
        "minimal_dataset.csv",
    )

    response = client.get(
        "/api/datasets/analytics",
        params=filter_params,
    )

    assert response.status_code == 400
    assert response.json()["detail"] == expected_detail


# =========================================================
# FORECASTING API INTEGRATION TESTS
# =========================================================

@pytest.fixture
def forecast_dataset(monkeypatch):
    """Ten-day business dataset for forecasting API tests."""

    dates = pd.date_range(
        start="2025-01-01",
        periods=10,
        freq="D",
    )

    df = pd.DataFrame({
        "Order Date": dates,
        "Total Revenue": [
            100.0, 110.0, 120.0, 130.0, 140.0,
            150.0, 160.0, 170.0, 180.0, 190.0,
        ],
        "Profit": [
            20.0, 22.0, 24.0, 26.0, 28.0,
            30.0, 32.0, 34.0, 36.0, 38.0,
        ],
    })

    monkeypatch.setattr(datasets, "current_dataset", df)
    monkeypatch.setattr(
        datasets,
        "current_filename",
        "forecast_test.csv",
    )

    return df


@pytest.fixture
def mocked_forecast_model(monkeypatch):
    """Replace forecasting models with deterministic predictions."""

    calls = []

    def fake_get_model_predictions(
        values,
        periods,
        observed_mask=None,
        missing_date_policy="interpolate",
    ):
        calls.append({
            "values": list(values),
            "periods": periods,
            "observed_mask": list(observed_mask),
            "missing_date_policy": missing_date_policy,
        })

        predictions = [
            200.0 + index
            for index in range(periods)
        ]

        comparison = {
            "linear_trend_mae": 2.0,
            "recent_average_mae": 3.0,
            "validation_windows": 3,
            "validation_days": 6,
        }

        return (
            predictions,
            "Linear trend baseline",
            2.0,
            comparison,
        )

    monkeypatch.setattr(
        forecasting,
        "get_model_predictions",
        fake_get_model_predictions,
    )

    return calls


def test_forecast_api_without_dataset(client, monkeypatch):
    """Forecasting should reject requests without an uploaded dataset."""

    monkeypatch.setattr(datasets, "current_dataset", None)

    response = client.get("/api/forecasting")

    assert response.status_code == 404

    assert response.json()["detail"] == (
        "No dataset uploaded. Upload a dataset first."
    )


def test_forecast_api_default_request(
    client,
    forecast_dataset,
    mocked_forecast_model,
):
    """Default forecast should return seven predictions."""

    response = client.get("/api/forecasting")

    assert response.status_code == 200

    result = response.json()

    assert result["filename"] == "forecast_test.csv"
    assert result["date_column"] == "Order Date"
    assert result["metric_column"] == "Total Revenue"

    assert result["forecast_periods"] == 7
    assert len(result["forecast"]) == 7

    assert result["forecast_mode"] == "dataset_end"
    assert result["forecast_gap_days"] == 0

    assert result["historical_days"] == 10
    assert result["transaction_days"] == 10
    assert result["missing_calendar_days"] == 0

    assert result["historical_total"] == 1450.0
    assert result["forecast_total"] == 1421.0

    assert result["forecast_average_daily"] == 203.0
    assert result["model"] == "Linear trend baseline"
    assert result["validation_mae"] == 2.0

    assert result["model_comparison"] == {
        "linear_trend_mae": 2.0,
        "recent_average_mae": 3.0,
        "validation_windows": 3,
        "validation_days": 6,
    }

    assert mocked_forecast_model[0]["periods"] == 7


def test_forecast_api_custom_periods_and_columns(
    client,
    forecast_dataset,
    mocked_forecast_model,
):
    """Custom periods, date column, and metric should be respected."""

    response = client.get(
        "/api/forecasting",
        params={
            "periods": 14,
            "date_column": "Order Date",
            "metric": "Profit",
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["forecast_periods"] == 14
    assert len(result["forecast"]) == 14

    assert result["date_column"] == "Order Date"
    assert result["metric_column"] == "Profit"

    assert result["historical_total"] == 290.0
    assert result["forecast_total"] == 2891.0

    assert mocked_forecast_model[0]["periods"] == 14


def test_forecast_api_forecast_dates(
    client,
    forecast_dataset,
    mocked_forecast_model,
):
    """Dataset-end forecasts should begin after the final recorded date."""

    response = client.get(
        "/api/forecasting",
        params={"periods": 7},
    )

    assert response.status_code == 200

    result = response.json()

    assert result["end_date"] == "2025-01-10"
    assert result["forecast"][0]["date"] == "2025-01-11"
    assert result["forecast"][-1]["date"] == "2025-01-17"


def test_forecast_api_with_missing_dates(
    client,
    forecast_dataset,
    mocked_forecast_model,
    monkeypatch,
):
    """Missing calendar dates should be handled using the selected policy."""

    df = forecast_dataset.drop(index=4).reset_index(drop=True)

    monkeypatch.setattr(datasets, "current_dataset", df)

    response = client.get(
        "/api/forecasting",
        params={"missing_date_policy": "zero"},
    )

    assert response.status_code == 200

    result = response.json()

    assert result["historical_days"] == 10
    assert result["transaction_days"] == 9
    assert result["missing_calendar_days"] == 1

    assert result["missing_date_policy"] == "zero"
    assert result["requested_missing_date_policy"] == "zero"

    assert result["data_quality"]["days_without_transactions"] == 1
    assert result["data_quality"]["missing_date_percentage"] == 10.0

    assert mocked_forecast_model[0]["missing_date_policy"] == "zero"


def test_forecast_api_current_date_mode(
    client,
    forecast_dataset,
    mocked_forecast_model,
):
    """Current-date mode should forecast beyond today's date."""

    response = client.get(
        "/api/forecasting",
        params={
            "periods": 7,
            "forecast_mode": "current_date",
        },
    )

    assert response.status_code == 200

    result = response.json()

    today = pd.Timestamp.now().normalize()
    last_date = pd.Timestamp("2025-01-10")

    expected_gap = (today - last_date).days

    assert result["forecast_mode"] == "current_date"
    assert result["forecast_gap_days"] == expected_gap

    assert result["forecast_origin_date"] == today.strftime("%Y-%m-%d")
    assert result["forecast"][0]["date"] == (
        today + pd.Timedelta(days=1)
    ).strftime("%Y-%m-%d")

    assert len(result["forecast"]) == 7

    assert mocked_forecast_model[0]["periods"] == expected_gap + 7


@pytest.mark.parametrize(
    "params",
    [
        {"periods": 6},
        {"periods": 31},
        {"missing_date_policy": "invalid"},
        {"forecast_mode": "invalid"},
    ],
)
def test_forecast_api_rejects_invalid_query_parameters(
    client,
    forecast_dataset,
    params,
):
    """Invalid forecasting query parameters should return HTTP 422."""

    response = client.get(
        "/api/forecasting",
        params=params,
    )

    assert response.status_code == 422


def test_forecast_api_rejects_unknown_date_column(
    client,
    forecast_dataset,
):
    """An unknown explicit date column should return HTTP 400."""

    response = client.get(
        "/api/forecasting",
        params={"date_column": "Unknown Date"},
    )

    assert response.status_code == 400

    assert response.json()["detail"] == (
        "Date column 'Unknown Date' was not found."
    )


def test_forecast_api_rejects_invalid_date_column(
    client,
    monkeypatch,
):
    """A column containing insufficient valid dates should be rejected."""

    df = pd.DataFrame({
        "Order Date": [
            "not-a-date",
            "invalid",
            "2025-01-03",
            "invalid",
            "invalid",
        ],
        "Total Revenue": [100, 200, 300, 400, 500],
    })

    monkeypatch.setattr(datasets, "current_dataset", df)

    response = client.get(
        "/api/forecasting",
        params={"date_column": "Order Date"},
    )

    assert response.status_code == 400

    assert response.json()["detail"] == (
        "Column 'Order Date' does not contain enough valid dates."
    )


def test_forecast_api_rejects_insufficient_calendar_days(
    client,
    sample_df,
    monkeypatch,
):
    """Forecasting should reject datasets with fewer than eight days."""

    monkeypatch.setattr(datasets, "current_dataset", sample_df)

    response = client.get("/api/forecasting")

    assert response.status_code == 400

    assert response.json()["detail"] == (
        "At least 8 calendar days are required for forecasting and validation."
    )

