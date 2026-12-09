"""PII sanitization.

The raw application never enters the graph: `sanitize_pii()` runs first, so no checkpoint, LLM
prompt, A2A payload or evaluation ever sees a name, SSN, phone, email, address or employer.
Free-text fields are scrubbed too, because they are sent to the LLM as context.
"""

from __future__ import annotations

import copy
import re
from typing import Any, Dict, List

#: Fields replaced wherever they appear, including inside nested objects.
PII_REDACTIONS = {
    "name": "[APPLICANT_NAME]",
    "address": "[ADDRESS]",
    "email": "[EMAIL]",
    "employer": "[EMPLOYER]",
}
SSN_MASK = "***-**-XXXX"
PHONE_MASK = "***-***-XXXX"

#: Evaluation-only fields that must never reach an agent or travel over A2A.
EVALUATION_ONLY_KEYS = {"expected_decision"}

_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_PHONE_RE = re.compile(r"(?:\(\d{3}\)\s*|\b\d{3}[-.\s])\d{3}[-.\s]\d{4}\b")


def _name_tokens(data: Dict[str, Any]) -> List[str]:
    """Parts of the applicant's name worth scrubbing from free text (3+ letters)."""
    name = data.get("name")
    if not isinstance(name, str):
        return []
    return [part for part in re.split(r"[\s,.-]+", name) if len(part) >= 3]


def _scrub_text(text: str, name_tokens: List[str]) -> str:
    """Mask SSN, email and phone patterns and the applicant's name inside free text."""
    text = _SSN_RE.sub(SSN_MASK, text)
    text = _EMAIL_RE.sub(PII_REDACTIONS["email"], text)
    text = _PHONE_RE.sub(PHONE_MASK, text)
    for token in name_tokens:
        text = re.sub(rf"\b{re.escape(token)}\b", PII_REDACTIONS["name"], text, flags=re.IGNORECASE)
    return text


def _redact(node: Any, name_tokens: List[str]) -> Any:
    """Walk the record and redact PII at every nesting level."""
    if isinstance(node, dict):
        clean: Dict[str, Any] = {}
        for key, value in node.items():
            if key in EVALUATION_ONLY_KEYS:
                continue
            if key == "ssn" and isinstance(value, str):
                clean[key] = SSN_MASK
            elif key == "phone" and isinstance(value, str):
                clean[key] = PHONE_MASK
            elif key in PII_REDACTIONS:
                clean[key] = PII_REDACTIONS[key]
            else:
                clean[key] = _redact(value, name_tokens)
        return clean
    if isinstance(node, list):
        return [_redact(item, name_tokens) for item in node]
    if isinstance(node, str):
        return _scrub_text(node, name_tokens)
    return node


def sanitize_pii(data: Dict[str, Any]) -> Dict[str, Any]:
    """Return a deep copy of an application with all PII redacted.

    Args:
        data: Raw application data

    Returns:
        A copy that is safe for LLM processing, checkpointing and sending over A2A
    """
    return _redact(copy.deepcopy(data), _name_tokens(data))
