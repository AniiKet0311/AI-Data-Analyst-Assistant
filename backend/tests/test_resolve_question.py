
import pytest

from app.api.assistant import (
    HistoryMessage,
    resolve_question,
    user_history,
)


# =========================================================
# FIXTURES
# =========================================================

@pytest.fixture
def revenue_history():
    return [
        HistoryMessage(
            role="user",
            text="What was the revenue in October?",
        )
    ]


@pytest.fixture
def product_ranking_history():
    return [
        HistoryMessage(
            role="user",
            text="Which product has the highest revenue?",
        )
    ]


# =========================================================
# USER HISTORY TESTS
# =========================================================

def test_user_history_includes_user_messages():
    history = [
        HistoryMessage(role="user", text="Show revenue."),
        HistoryMessage(role="assistant", text="Here is the result."),
        HistoryMessage(role="user", text="Show profit."),
    ]

    assert user_history(history) == [
        "Show revenue.",
        "Show profit.",
    ]


def test_user_history_includes_human_messages():
    history = [
        HistoryMessage(role="human", text="Show revenue."),
    ]

    assert user_history(history) == ["Show revenue."]


def test_user_history_ignores_empty_messages():
    history = [
        HistoryMessage(role="user", text="   "),
        HistoryMessage(role="user", text="Show revenue."),
    ]

    assert user_history(history) == ["Show revenue."]


def test_user_history_returns_empty_list_without_user_messages():
    history = [
        HistoryMessage(role="assistant", text="Hello."),
    ]

    assert user_history(history) == []


# =========================================================
# BASIC RESOLUTION TESTS
# =========================================================

def test_resolve_question_without_history():
    result = resolve_question("Show revenue", [])

    assert result == "Show revenue"


def test_resolve_question_ignores_assistant_history():
    history = [
        HistoryMessage(role="assistant", text="Which product has highest revenue?")
    ]

    result = resolve_question("Show profit", history)

    assert result == "Show profit"


def test_resolve_question_preserves_normal_question(revenue_history):
    result = resolve_question(
        "Show total quantity by region",
        revenue_history,
    )

    assert result == "Show total quantity by region"


# =========================================================
# COMPARISON FOLLOW-UP TESTS
# =========================================================

def test_comparison_followup_carries_previous_metric(revenue_history):
    result = resolve_question(
        "Compare it with November.",
        revenue_history,
    )

    assert result == (
        "Compare revenue in October with revenue in November."
    )


def test_comparison_followup_carries_previous_year():
    history = [
        HistoryMessage(
            role="user",
            text="What was the revenue in October 2025?",
        )
    ]

    result = resolve_question(
        "Compare it with November 2025.",
        history,
    )

    assert result == (
        "Compare revenue in October 2025 "
        "with revenue in November 2025."
    )


# =========================================================
# MONTH FOLLOW-UP TESTS
# =========================================================

def test_month_followup_preserves_previous_metric(revenue_history):
    result = resolve_question(
        "What about February?",
        revenue_history,
    )

    assert result == "What was the revenue in February?"


def test_month_followup_can_change_metric(revenue_history):
    result = resolve_question(
        "What about profit in February?",
        revenue_history,
    )

    assert result == "What was the profit in February?"


def test_month_followup_preserves_product_ranking(
    product_ranking_history,
):
    result = resolve_question(
        "What about February?",
        product_ranking_history,
    )

    assert result == (
        "Which product has the highest revenue for February?"
    )


def test_month_followup_preserves_region_ranking():
    history = [
        HistoryMessage(
            role="user",
            text="Which region has the lowest profit?",
        )
    ]

    result = resolve_question(
        "What about February?",
        history,
    )

    assert result == (
        "Which region has the lowest profit for February?"
    )


def test_month_followup_preserves_month_level_question():
    history = [
        HistoryMessage(
            role="user",
            text="Which month had the highest revenue?",
        )
    ]

    result = resolve_question(
        "What about February?",
        history,
    )

    assert result == "What was the revenue in February?"


# =========================================================
# METRIC FOLLOW-UP TESTS
# =========================================================

def test_metric_followup_preserves_previous_month():
    history = [
        HistoryMessage(
            role="user",
            text="What was the revenue in January?",
        )
    ]

    result = resolve_question(
        "What about profit?",
        history,
    )

    assert result == "What was the profit in January?"


def test_metric_followup_preserves_product_ranking(
    product_ranking_history,
):
    result = resolve_question(
        "What about profit?",
        product_ranking_history,
    )

    assert result == "Which product has the highest profit?"


def test_metric_followup_preserves_region_ranking():
    history = [
        HistoryMessage(
            role="user",
            text="Which region has the lowest revenue?",
        )
    ]

    result = resolve_question(
        "What about quantity?",
        history,
    )

    assert result == "Which region has the lowest quantity?"


# =========================================================
# EXTREME FOLLOW-UP TESTS
# =========================================================

def test_extreme_followup_preserves_product_group(
    product_ranking_history,
):
    result = resolve_question(
        "What about the lowest?",
        product_ranking_history,
    )

    assert result == "Which product has the lowest revenue?"


def test_extreme_followup_preserves_region_group():
    history = [
        HistoryMessage(
            role="user",
            text="Which region has the highest profit?",
        )
    ]

    result = resolve_question(
        "What about the lowest?",
        history,
    )

    assert result == "Which region has the lowest profit?"


def test_extreme_followup_preserves_month_context():
    history = [
        HistoryMessage(
            role="user",
            text="Which month has the highest revenue?",
        )
    ]

    result = resolve_question(
        "What about the lowest?",
        history,
    )

    assert result == "Which month has the lowest revenue?"


def test_extreme_followup_defaults_to_product_group_when_no_group_is_mentioned():
    history = [
        HistoryMessage(
            role="user",
            text="Show the total revenue.",
        )
    ]

    result = resolve_question(
        "What about the lowest?",
        history,
    )

    assert result == "Which product has the lowest revenue?"