"""PII sanitization and the Fair Lending bias screen."""

import json

from app.compliance.bias import detect_bias_signals
from app.compliance.pii import sanitize_pii


def test_identifiers_redacted_everywhere(sample_cases):
    raw = sample_cases[0]
    clean = sanitize_pii(raw)
    assert clean["name"] == "[APPLICANT_NAME]"
    assert clean["ssn"] == "***-**-XXXX" and clean["phone"] == "***-***-XXXX"
    assert clean["email"] == "[EMAIL]" and clean["address"] == "[ADDRESS]"
    assert all(job["employer"] == "[EMPLOYER]" for job in clean["employment"]["employment_history"])
    assert "expected_decision" not in clean
    text = json.dumps(clean)
    for secret in ("Sarah", "Johnson", "123-45-6789", "555-234-5678", "sarah.johnson@email.com", "Oak Street"):
        assert secret not in text


def test_raw_record_not_mutated(sample_cases):
    raw = sample_cases[1]
    sanitize_pii(raw)
    assert raw["name"] == "Michael Chen" and "expected_decision" in raw


def test_free_text_scrubbed():
    record = {"name": "Jane Doe", "credit_history": {
        "credit_notes": "Jane called from (415) 555-9876, SSN 111-22-3333, mail jane@x.com. Doe agreed."}}
    notes = sanitize_pii(record)["credit_history"]["credit_notes"]
    assert "Jane" not in notes and "Doe" not in notes
    assert "555-9876" not in notes and "111-22-3333" not in notes and "jane@x.com" not in notes


def test_amounts_and_dates_untouched(sample_cases):
    clean = sanitize_pii(sample_cases[0])
    assert clean["assets"]["recent_deposits"][0] == {"date": "2024-12-15", "amount": 22000,
                                                     "description": "Annual bonus"}


def test_bias_flags_protected_terms():
    flags = detect_bias_signals("Given the applicant's age and marital status, we recommend denial.")
    assert any("age" in f for f in flags) and any("marital status" in f for f in flags)


def test_bias_ignores_benign_underwriting_phrases():
    text = ("The mortgage file shows an average age of accounts of 8 years and the age of the oldest "
            "tradeline is 15 years. Social Security/Disability income is acceptable.")
    assert detect_bias_signals(text) == []


def test_bias_geographic_flag():
    assert any("geographic" in f for f in detect_bias_signals("The neighborhood is declining."))
