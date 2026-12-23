import pandas as pd
import pytest

from fastapi import HTTPException
from app.services.ai_service import AIServiceError

from app.api import assistant
from app.api.assistant import QuestionRequest, HistoryMessage


# =========================================================
# TEST DATA
# =========================================================

@pytest.fixture
def sample_df():
    """Small business dataset for API endpoint testing."""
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


@pytest.fixture
def uploaded_dataset(monkeypatch, sample_df):
    """Make a dataset available without calling the real AI provider."""
    monkeypatch.setattr(
        assistant.datasets,
        "current_dataset",
        sample_df,
    )

    monkeypatch.setattr(
        assistant,
        "generate_business_response",
        lambda **kwargs: None,
    )

    return sample_df


# =========================================================
# DATASET VALIDATION
# =========================================================

def test_ask_question_without_dataset(monkeypatch):
    """Endpoint should reject requests when no dataset is uploaded."""

    monkeypatch.setattr(
        assistant.datasets,
        "current_dataset",
        None,
    )

    request = QuestionRequest(
        question="Show total revenue"
    )

    with pytest.raises(HTTPException) as exc_info:
        assistant.ask_question(request)

    assert exc_info.value.status_code == 400

    assert exc_info.value.detail == (
        "Please upload a dataset before asking a question."
    )


def test_ask_question_with_empty_dataset(monkeypatch):
    """Endpoint should reject an empty uploaded dataset."""

    monkeypatch.setattr(
        assistant.datasets,
        "current_dataset",
        pd.DataFrame(),
    )

    request = QuestionRequest(
        question="Show total revenue"
    )

    with pytest.raises(HTTPException) as exc_info:
        assistant.ask_question(request)

    assert exc_info.value.status_code == 400

    assert exc_info.value.detail == (
        "Please upload a dataset before asking a question."
    )


# =========================================================
# QUESTION VALIDATION
# =========================================================

def test_ask_question_with_empty_question(uploaded_dataset):
    """Endpoint should reject an empty question."""

    request = QuestionRequest(
        question="   "
    )

    with pytest.raises(HTTPException) as exc_info:
        assistant.ask_question(request)

    assert exc_info.value.status_code == 422

    assert exc_info.value.detail == (
        "Question cannot be empty."
    )


# =========================================================
# AMBIGUOUS FOLLOW-UP QUESTIONS
# =========================================================

def test_ask_question_ambiguous_followup_without_history(
    uploaded_dataset,
    monkeypatch,
):
    """Ambiguous follow-up should request clarification."""

    monkeypatch.setattr(
        assistant,
        "is_ambiguous_extreme_followup",
        lambda question: True,
    )

    def unexpected_analysis(*args, **kwargs):
        pytest.fail(
            "Analysis should not run for an ambiguous follow-up."
        )

    monkeypatch.setattr(
        assistant,
        "analyze_question",
        unexpected_analysis,
    )

    request = QuestionRequest(
        question="Which product has the lowest?"
    )

    result = assistant.ask_question(request)

    assert result["question"] == (
        "Which product has the lowest?"
    )

    assert result["resolved_question"] is None

    assert result["answer"] == (
        "Which metric should I use for the lowest result: revenue, "
        "profit, or quantity? You can also resend this question with "
        "the previous user question in the history field."
    )

    assert result["data"] == []

    assert result["insight"] == (
        "Conversation context was not provided."
    )

    assert result["rows_analyzed"] == len(uploaded_dataset)


def test_ask_question_ambiguous_followup_with_history(
    uploaded_dataset,
    monkeypatch,
):
    """A follow-up with history should proceed to analysis."""

    expected_resolved_question = (
        "Show the product with the lowest profit"
    )

    history = [
        HistoryMessage(
            role="user",
            text="Show the highest-profit product",
        ),
        HistoryMessage(
            role="assistant",
            text="Laptop has the highest profit.",
        ),
    ]

    monkeypatch.setattr(
        assistant,
        "is_ambiguous_extreme_followup",
        lambda question: True,
    )

    def mock_resolve_question(question, request_history):
        assert question == "Which product has the lowest?"
        assert request_history == history

        return expected_resolved_question

    monkeypatch.setattr(
        assistant,
        "resolve_question",
        mock_resolve_question,
    )

    monkeypatch.setattr(
        assistant,
        "analyze_question",
        lambda df, question: {
            "answer": "Keyboard has the lowest profit.",
            "data": [
                {
                    "Product": "Keyboard",
                    "Profit": 5.0,
                }
            ],
            "insight": "Keyboard has the lowest profit.",
            "rows_analyzed": 4,
        },
    )

    request = QuestionRequest(
        question="Which product has the lowest?",
        history=history,
    )

    result = assistant.ask_question(request)

    assert result["question"] == (
        "Which product has the lowest?"
    )

    assert result["resolved_question"] == (
        expected_resolved_question
    )

    assert result["answer"] == (
        "Keyboard has the lowest profit."
    )

    assert result["data"][0]["Product"] == "Keyboard"

    assert result["rows_analyzed"] == 4


# =========================================================
# SUCCESSFUL ANALYSIS RESPONSE
# =========================================================

def test_ask_question_successful_response(
    uploaded_dataset,
    monkeypatch,
):
    """Endpoint should return all expected analysis fields."""

    expected_question = "Show total revenue"

    expected_resolved_question = (
        "Show total revenue"
    )

    analysis_result = {
        "answer": "Total revenue is 500.00.",
        "data": [
            {
                "metric": "Total Revenue",
                "value": 500.0,
            }
        ],
        "insight": "Revenue analysis completed.",
        "rows_analyzed": 4,
        "quality_summary": {
            "status": "Good",
        },
        "source_rows_analyzed": 4,
        "periods_returned": 7,
        "recommendations": [
            "Monitor revenue trends.",
        ],
        "recommendation_insight": (
            "Revenue performance is stable."
        ),
    }

    def mock_resolve_question(question, history):
        assert question == expected_question
        assert history == []

        return expected_resolved_question

    received = {}

    def mock_analyze_question(df, question):
        received["df"] = df
        received["question"] = question

        return analysis_result

    monkeypatch.setattr(
        assistant,
        "resolve_question",
        mock_resolve_question,
    )

    monkeypatch.setattr(
        assistant,
        "analyze_question",
        mock_analyze_question,
    )

    request = QuestionRequest(
        question="  Show total revenue  "
    )

    result = assistant.ask_question(request)

    # Main response fields
    assert result["question"] == expected_question

    assert result["resolved_question"] == (
        expected_resolved_question
    )

    assert result["answer"] == (
        "Total revenue is 500.00."
    )

    assert result["data"] == analysis_result["data"]

    assert result["insight"] == (
        "Revenue analysis completed."
    )

    assert result["rows_analyzed"] == 4

    # Optional response fields
    assert result["quality_summary"] == {
        "status": "Good",
    }

    assert result["source_rows_analyzed"] == 4

    assert result["periods_returned"] == 7

    assert result["recommendations"] == [
        "Monitor revenue trends.",
    ]

    assert result["recommendation_insight"] == (
        "Revenue performance is stable."
    )

    # Verify analysis receives a copy of the dataset.
    assert received["df"] is not uploaded_dataset

    assert received["question"] == (
        expected_resolved_question
    )


# =========================================================
# DEFAULT RESPONSE VALUES
# =========================================================

def test_ask_question_uses_default_response_values(
    uploaded_dataset,
    monkeypatch,
):
    """Missing analysis fields should receive endpoint defaults."""

    monkeypatch.setattr(
        assistant,
        "resolve_question",
        lambda question, history: question,
    )

    monkeypatch.setattr(
        assistant,
        "analyze_question",
        lambda df, question: {},
    )

    request = QuestionRequest(
        question="Some analysis question"
    )

    result = assistant.ask_question(request)

    assert result["question"] == (
        "Some analysis question"
    )

    assert result["resolved_question"] == (
        "Some analysis question"
    )

    assert result["answer"] == ""

    assert result["data"] == []

    assert result["insight"] is None

    assert result["rows_analyzed"] == 4

    # Optional fields should not be included when absent.
    assert "quality_summary" not in result
    assert "source_rows_analyzed" not in result
    assert "periods_returned" not in result
    assert "recommendations" not in result
    assert "recommendation_insight" not in result


# =========================================================
# HTTP EXCEPTION HANDLING
# =========================================================

def test_ask_question_propagates_http_exception(
    uploaded_dataset,
    monkeypatch,
):
    """Existing HTTP exceptions should be propagated unchanged."""

    expected_exception = HTTPException(
        status_code=403,
        detail="Analysis is not permitted.",
    )

    monkeypatch.setattr(
        assistant,
        "resolve_question",
        lambda question, history: question,
    )

    def mock_analyze_question(df, question):
        raise expected_exception

    monkeypatch.setattr(
        assistant,
        "analyze_question",
        mock_analyze_question,
    )

    request = QuestionRequest(
        question="Show total revenue"
    )

    with pytest.raises(HTTPException) as exc_info:
        assistant.ask_question(request)

    assert exc_info.value.status_code == 403

    assert exc_info.value.detail == (
        "Analysis is not permitted."
    )


# =========================================================
# UNEXPECTED EXCEPTION HANDLING
# =========================================================

def test_ask_question_handles_unexpected_exception(
    uploaded_dataset,
    monkeypatch,
    capsys,
):
    """Unexpected errors should return a controlled HTTP 500."""

    monkeypatch.setattr(
        assistant,
        "resolve_question",
        lambda question, history: question,
    )

    def mock_analyze_question(df, question):
        raise ValueError("Test diagnostic error")

    monkeypatch.setattr(
        assistant,
        "analyze_question",
        mock_analyze_question,
    )

    request = QuestionRequest(
        question="Show total revenue"
    )

    with pytest.raises(HTTPException) as exc_info:
        assistant.ask_question(request)

    assert exc_info.value.status_code == 500

    assert exc_info.value.detail == (
        "An unexpected error occurred while analyzing the dataset. "
        "Check the backend terminal for diagnostic details."
    )

    captured = capsys.readouterr()

    assert "Test diagnostic error" in captured.out

# =========================================================
# GENERATIVE AI INTEGRATION
# =========================================================

def test_ask_question_returns_ai_enhanced_answer(
    uploaded_dataset,
    monkeypatch,
):
    """AI should enhance the answer without changing analysis data."""

    analysis_result = {
        "answer": "Total revenue is 500.00.",
        "data": [{"metric": "Total Revenue", "value": 500.0}],
        "insight": "Revenue analysis completed.",
        "rows_analyzed": 4,
        "recommendations": ["Monitor revenue trends."],
    }

    monkeypatch.setattr(
        assistant,
        "resolve_question",
        lambda question, history: question,
    )

    monkeypatch.setattr(
        assistant,
        "analyze_question",
        lambda df, question: analysis_result,
    )

    received = {}

    def mock_ai_response(**kwargs):
        received.update(kwargs)
        return "Total revenue is 500.00. Monitor its trend regularly."

    monkeypatch.setattr(
        assistant,
        "generate_business_response",
        mock_ai_response,
    )

    result = assistant.ask_question(
        QuestionRequest(question="Show total revenue")
    )

    assert result["answer"] == (
        "Total revenue is 500.00. Monitor its trend regularly."
    )
    assert result["ai_enhanced"] is True

    # Original deterministic data must remain unchanged.
    assert result["data"] == analysis_result["data"]
    assert result["insight"] == analysis_result["insight"]

    # Raw dataset records must not be sent to the AI service.
    assert "data" not in received["analysis"]
    assert received["analysis"]["deterministic_answer"] == (
        "Total revenue is 500.00."
    )


def test_ask_question_falls_back_when_ai_returns_none(
    uploaded_dataset,
    monkeypatch,
):
    """Deterministic answer should remain when AI is disabled."""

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
            "data": [],
            "insight": "Revenue analysis completed.",
            "rows_analyzed": 4,
        },
    )

    monkeypatch.setattr(
        assistant,
        "generate_business_response",
        lambda **kwargs: None,
    )

    result = assistant.ask_question(
        QuestionRequest(question="Show total revenue")
    )

    assert result["answer"] == "Total revenue is 500.00."
    assert result["ai_enhanced"] is False


def test_ask_question_falls_back_when_ai_provider_fails(
    uploaded_dataset,
    monkeypatch,
):
    """AI provider errors must not break successful analysis."""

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
            "data": [],
            "insight": "Revenue analysis completed.",
            "rows_analyzed": 4,
        },
    )

    def failing_ai_response(**kwargs):
        raise AIServiceError("Provider unavailable")

    monkeypatch.setattr(
        assistant,
        "generate_business_response",
        failing_ai_response,
    )

    result = assistant.ask_question(
        QuestionRequest(question="Show total revenue")
    )

    assert result["answer"] == "Total revenue is 500.00."
    assert result["ai_enhanced"] is False

# =========================================================
# REGIONAL REVENUE EXTREME TESTS
# =========================================================

@pytest.mark.parametrize(
    ("question", "expected_region", "expected_revenue"),
    [
        ("Which region has the highest revenue?", "East", 300.0),
        ("Which region has the maximum revenue?", "East", 300.0),
        ("Which region has the max revenue?", "East", 300.0),
        ("Which region has the lowest revenue?", "West", 200.0),
    ],
)
def test_regional_revenue_extreme_questions(
    uploaded_dataset,
    question,
    expected_region,
    expected_revenue,
):
    request = QuestionRequest(question=question)

    result = assistant.ask_question(request)

    assert result["data"]
    assert result["data"][0]["Region"] == expected_region
    assert result["data"][0]["Revenue"] == expected_revenue

# =========================================================
# CATEGORY REVENUE ROUTING REGRESSION TESTS
# =========================================================

def test_category_revenue_handler_ignores_explicit_region_question():
    df = pd.DataFrame({
        "Category": ["Electronics", "Clothing"],
        "Total Revenue": [200.0, 100.0],
    })

    columns = {
        "category": "Category",
        "revenue": "Total Revenue",
    }

    result = assistant.answer_category_revenue_contribution(
        df,
        "Which region has the highest revenue?",
        columns,
    )

    assert result is None


def test_category_revenue_handler_still_handles_category_question():
    df = pd.DataFrame({
        "Category": ["Electronics", "Clothing"],
        "Total Revenue": [200.0, 100.0],
    })

    columns = {
        "category": "Category",
        "revenue": "Total Revenue",
    }

    result = assistant.answer_category_revenue_contribution(
        df,
        "Which category has the highest revenue?",
        columns,
    )

    assert result is not None
    assert result["data"]