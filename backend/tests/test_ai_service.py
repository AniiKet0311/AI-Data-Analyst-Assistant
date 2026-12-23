
from types import SimpleNamespace

import pytest

from app.services import ai_service
from app.services.ai_service import (
    AIServiceError,
    generate_business_response,
)


@pytest.fixture
def enable_ai(monkeypatch):
    monkeypatch.setattr(
        ai_service.settings,
        "OPENAI_ENABLED",
        True,
    )
    monkeypatch.setattr(
        ai_service.settings,
        "OPENAI_API_KEY",
        "test-api-key",
    )
    monkeypatch.setattr(
        ai_service.settings,
        "OPENAI_MODEL",
        "gpt-6.3-astra",
    )


def test_returns_none_when_ai_is_disabled(monkeypatch):
    monkeypatch.setattr(
        ai_service.settings,
        "OPENAI_ENABLED",
        False,
    )
    monkeypatch.setattr(
        ai_service.settings,
        "OPENAI_API_KEY",
        "test-api-key",
    )

    result = generate_business_response(
        question="What is the total revenue?",
        analysis={"answer": "Revenue is 500."},
    )

    assert result is None


def test_returns_none_when_api_key_is_missing(monkeypatch):
    monkeypatch.setattr(
        ai_service.settings,
        "OPENAI_ENABLED",
        True,
    )
    monkeypatch.setattr(
        ai_service.settings,
        "OPENAI_API_KEY",
        "",
    )

    result = generate_business_response(
        question="What is the total revenue?",
        analysis={"answer": "Revenue is 500."},
    )

    assert result is None


def test_generates_response_with_verified_analysis(
    monkeypatch,
    enable_ai,
):
    captured = {}

    class FakeResponses:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                output_text="Revenue is 500, based on the supplied analysis."
            )

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured["client_options"] = kwargs
            self.responses = FakeResponses()

    monkeypatch.setattr(
        ai_service,
        "OpenAI",
        FakeOpenAI,
    )

    result = generate_business_response(
        question="Explain total revenue.",
        analysis={
            "deterministic_answer": "Total revenue is 500.",
            "insight": "Revenue is consistent.",
        },
    )

    assert result == (
        "Revenue is 500, based on the supplied analysis."
    )

    assert captured["model"] == "gpt-6.3-astra"
    assert captured["max_output_tokens"] == 700
    assert captured["client_options"]["timeout"] == 30.0

    user_message = captured["input"][-1]["content"]

    assert "Explain total revenue." in user_message
    assert '"deterministic_answer": "Total revenue is 500."' in user_message
    assert '"insight": "Revenue is consistent."' in user_message


def test_includes_only_recent_valid_history(
    monkeypatch,
    enable_ai,
):
    captured = {}

    class FakeResponses:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(output_text="Analysis completed.")

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.responses = FakeResponses()

    monkeypatch.setattr(
        ai_service,
        "OpenAI",
        FakeOpenAI,
    )

    history = [
        {"role": "user", "text": f"Question {i}"}
        for i in range(8)
    ]

    history.append({
        "role": "system",
        "text": "Invalid history role",
    })

    generate_business_response(
        question="Continue the analysis.",
        analysis={"answer": "Revenue is 500."},
        history=history,
    )

    messages = captured["input"]

    assert len(messages) == 7
    assert messages[0]["content"] == "Question 2"
    assert messages[-2]["content"] == "Question 7"
    assert messages[-1]["role"] == "user"


def test_wraps_provider_errors(
    monkeypatch,
    enable_ai,
):
    class FakeOpenAI:
        def __init__(self, **kwargs):
            raise RuntimeError("Provider connection failed")

    monkeypatch.setattr(
        ai_service,
        "OpenAI",
        FakeOpenAI,
    )

    with pytest.raises(AIServiceError):
        generate_business_response(
            question="Explain revenue.",
            analysis={"answer": "Revenue is 500."},
        )


def test_rejects_empty_provider_response(
    monkeypatch,
    enable_ai,
):
    class FakeResponses:
        def create(self, **kwargs):
            return SimpleNamespace(output_text="   ")

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.responses = FakeResponses()

    monkeypatch.setattr(
        ai_service,
        "OpenAI",
        FakeOpenAI,
    )

    with pytest.raises(
        AIServiceError,
        match="empty response",
    ):
        generate_business_response(
            question="Explain revenue.",
            analysis={"answer": "Revenue is 500."},
        )
