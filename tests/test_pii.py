"""Unit tests for PII and secret redaction."""

from llm_router.models import ChatMessage
from llm_router.pii import PIIRedactor


def test_redacts_email_ssn_phone_ipv4_and_secret() -> None:
    redactor = PIIRedactor()
    msg = ChatMessage(
        role="user",
        content=(
            "Contact alice.dev@example.com or 415-555-0199 from 192.168.1.42. "
            "SSN is 123-45-6789 and key is sk-test1234567890abcdef."
        ),
    )
    res = redactor.redact_messages([msg])
    cleaned = str(res.messages[0].content)
    assert "alice.dev@example.com" not in cleaned
    assert "415-555-0199" not in cleaned
    assert "192.168.1.42" not in cleaned
    assert "123-45-6789" not in cleaned
    assert "sk-test1234567890abcdef" not in cleaned
    assert res.redacted_count == 5
    assert res.entity_counts["EMAIL"] == 1
    assert res.entity_counts["SSN"] == 1
    assert res.entity_counts["SECRET"] == 1


def test_luhn_check_prevents_false_positive_card_redaction() -> None:
    redactor = PIIRedactor()
    # 4111-1111-1111-1111 passes Luhn; 4111-1111-1111-1112 fails Luhn
    res_valid = redactor.redact_text("Card: 4111-1111-1111-1111")
    assert "[REDACTED_CREDIT_CARD_1]" in res_valid[0]

    res_invalid = redactor.redact_text("Tracking ID: 4111-1111-1111-1112")
    assert "4111-1111-1111-1112" in res_invalid[0]
