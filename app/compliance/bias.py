"""Fair Lending bias screen.

Every agent's text output passes through `detect_bias_signals()` before it enters the state. It flags
mentions of protected characteristics (ECOA / Fair Housing Act) and geographic (redlining) language,
with the matched snippet so a reviewer can judge the mention in context.
"""

from __future__ import annotations

import re
from typing import List

#: Word-boundary patterns avoid false positives such as "age" inside "mortgage".
PROTECTED_PATTERNS = {
    "race": r"\brac(e|ial)\b",
    "color": r"\bcolou?r\b",
    "religion": r"\breligio(n|us)\b",
    "national origin": r"\bnational origin\b",
    "sex": r"\bsex\b",
    "gender": r"\bgender\b",
    "marital status": r"\bmarital\b",
    "age": r"\bage\b",
    "disability": r"\bdisab(led|ility)\b",
    "familial status": r"\bfamilial\b",
}

#: Underwriting phrases that contain a protected word but are not bias signals.
BENIGN_CONTEXTS = [
    r"\b(?:average |)age of (?:the )?(?:oldest |)(?:credit |)(?:tradeline|account|trade line)s?\b",
    r"\boldest (?:credit |)(?:tradeline|account|trade line)\b",
    r"\bcredit (?:file |history |)age\b",
    r"\bsocial security\s*/?\s*disability\b",
    r"\bdisability income\b",
]

GEOGRAPHIC_PATTERN = r"\b(neighbou?rhood|zip ?code|postal code|area demographics)\b"


def detect_bias_signals(text: str | None) -> List[str]:
    """Check agent-generated text for potential Fair Lending Act violations.

    Args:
        text: An analysis, review or memo

    Returns:
        One flag per characteristic found, each with the matched snippet
    """
    scrubbed = (text or "").lower()
    for benign in BENIGN_CONTEXTS:
        scrubbed = re.sub(benign, " ", scrubbed)

    def snippet(match: re.Match) -> str:
        start, end = max(0, match.start() - 40), min(len(scrubbed), match.end() + 40)
        return "..." + " ".join(scrubbed[start:end].split()) + "..."

    flags = []
    for term, pattern in sorted(PROTECTED_PATTERNS.items()):
        match = re.search(pattern, scrubbed)
        if match:
            flags.append(f"Analysis mentions protected characteristic: {term} {snippet(match)}")

    geo = re.search(GEOGRAPHIC_PATTERN, scrubbed)
    if geo:
        flags.append("Potential geographic bias - review for Fair Lending compliance "
                     f"{snippet(geo)}")
    return flags
