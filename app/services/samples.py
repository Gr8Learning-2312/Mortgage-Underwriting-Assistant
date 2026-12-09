"""Bundled sample applications and validation of user-supplied ones."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from pydantic import ValidationError

from app.config import get_settings
from app.errors import InvalidApplicationError
from app.schemas import LoanApplication

#: The JSON file uses short labels; the workflow uses the decision vocabulary below.
DECISION_ALIASES = {"CONDITIONAL": "CONDITIONAL_APPROVAL", "REJECTED": "DENIED"}


def normalize_expected(label: str | None) -> str | None:
    """Map an expected-decision label from the data file to the workflow vocabulary."""
    if not label:
        return None
    label = label.strip().upper()
    return DECISION_ALIASES.get(label, label)


def load_sample_cases(path: Path | None = None) -> List[Dict[str, Any]]:
    """Return the bundled sample applications (raw records, including PII and answer key)."""
    path = path or get_settings().sample_cases_path
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)["test_cases"]


def validate_application(data: Any) -> Dict[str, Any]:
    """Validate a user-supplied application and return it as a plain dict.

    Accepts a single application, or a file in the sample layout ({"test_cases": [...]}) holding one.
    """
    if isinstance(data, dict) and "test_cases" in data:
        cases = data["test_cases"]
        if not isinstance(cases, list) or len(cases) != 1:
            raise InvalidApplicationError("The file holds several applications; upload one at a time.")
        data = cases[0]
    if not isinstance(data, dict):
        raise InvalidApplicationError("An application must be a JSON object.")
    try:
        LoanApplication.model_validate(data)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()[:6]
        )
        raise InvalidApplicationError(f"The application is missing or has invalid fields ({problems}).")
    return data


def parse_application_json(text: str) -> Dict[str, Any]:
    """Parse and validate application JSON text."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise InvalidApplicationError(f"Not valid JSON (line {exc.lineno}: {exc.msg}).")
    return validate_application(data)
