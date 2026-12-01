import pytest
from pydantic import ValidationError

from triage.agents.classifier import make_classifier, rule_based_label
from triage.schemas import TicketLabel


def _validation_error() -> ValidationError:
    try:
        TicketLabel.model_validate({"category": "Billing Issue", "priority": "high", "reason": "x"})
    except ValidationError as e:
        return e
    raise AssertionError("expected a ValidationError")


class FlakyLLM:
    """Fails `failures` times with a validation error, then returns a valid label."""

    def __init__(self, failures: int):
        self.failures = failures
        self.calls: list[list] = []

    def invoke(self, messages):
        self.calls.append(list(messages))
        if len(self.calls) <= self.failures:
            raise _validation_error()
        return TicketLabel(category="billing", priority="high", reason="double charge")


def test_schema_rejects_labels_outside_enum():
    with pytest.raises(ValidationError):
        TicketLabel.model_validate({"category": "Billing Issue", "priority": "high", "reason": ""})
    assert TicketLabel.model_validate({"category": "billing", "priority": "high", "reason": ""}).category == "billing"


def test_retry_feeds_error_back_and_recovers():
    llm = FlakyLLM(failures=2)
    out = make_classifier(llm)({"text": "charged twice", "done": []})
    assert out["category"] == "billing" and out["priority"] == "high"
    assert len(llm.calls) == 3
    assert "Invalid output" in llm.calls[2][-1][1]  # error was fed back to the model
    assert "status" not in out


def test_three_failures_go_to_human_not_crash():
    llm = FlakyLLM(failures=99)
    out = make_classifier(llm)({"text": "charged twice", "done": []})
    assert out["status"] == "needs_human"
    assert len(llm.calls) == 3
    assert len(out["errors"]) == 3


def test_api_error_goes_to_human():
    class Down:
        def invoke(self, _):
            raise ConnectionError("groq unreachable")

    out = make_classifier(Down())({"text": "hi", "done": []})
    assert out["status"] == "needs_human"


@pytest.mark.parametrize(
    "text,category,priority",
    [
        ("I was charged twice, please refund", "billing", "high"),
        ("Our dashboard is down for the whole team, 503 everywhere", "technical", "urgent"),
        ("How do I change my password?", "account", "low"),
        ("Tracking hasn't updated for my parcel", "shipping", "medium"),
        ("Love the product!", "other", "low"),
        ("Where can I download the app?", "other", "medium"),  # 'download' must not match 'down'
    ],
)
def test_offline_rules(text, category, priority):
    label = rule_based_label(text)
    assert (label.category, label.priority) == (category, priority)
