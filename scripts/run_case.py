"""Run one application end to end from the terminal (needs the MCP and Critic services running).

Usage:
    python scripts/run_case.py --case 2                 # sample case 1, 2 or 3
    python scripts/run_case.py --file my_application.json
    python scripts/run_case.py --case 1 --force-review  # pause for review even if not conditional

If the run pauses for senior underwriter review, you are prompted for the decision in the terminal.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from app.config import get_settings
from app.errors import UnderwritingError
from app.services import samples, underwriting
from app.services.report import build_report
from app.utils.logging import configure_logging


def _prompt_review(view: underwriting.CaseView) -> underwriting.CaseView:
    request = view.pending_review or {}
    print("\n" + "=" * 70)
    print(f"PAUSED FOR REVIEW - AI recommends {request.get('ai_decision')} (risk {request.get('risk_score')}/100)")
    for reason in request.get("review_reasons", []):
        print(f"  - {reason}")
    print("-" * 70)
    print(request.get("decision_memo", ""))
    print("=" * 70)
    while True:
        decision = input("Decision [APPROVED / CONDITIONAL_APPROVAL / DENIED] "
                         f"(Enter = {request.get('ai_decision')}): ").strip() or request.get("ai_decision")
        reviewer = input("Reviewer ID (Enter = senior_underwriter_01): ").strip() or "senior_underwriter_01"
        notes = input("Review notes (required): ").strip()
        justification = ""
        if decision.strip().upper() != request.get("ai_decision"):
            justification = input("Override justification (required): ").strip()
        try:
            return asyncio.run(underwriting.resume_case(view.thread_id, decision, reviewer, notes, justification))
        except UnderwritingError as exc:
            print(f"  ! {exc.user_message()} Please try again.")


def main() -> int:
    configure_logging("WARNING")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--case", type=int, choices=[1, 2, 3], help="Sample case number")
    group.add_argument("--file", type=Path, help="Path to an application JSON file")
    parser.add_argument("--force-review", action="store_true")
    args = parser.parse_args()

    try:
        if args.case:
            application = samples.load_sample_cases()[args.case - 1]
        else:
            application = samples.validate_application(json.loads(args.file.read_text(encoding="utf-8")))
        print(f"Running {application['case_id']} ...")
        view = asyncio.run(underwriting.run_case(
            application, on_event=lambda e: print(f"  - {e.message}"), force_review=args.force_review,
            settings=get_settings()))
        if view.paused:
            view = _prompt_review(view)
    except UnderwritingError as exc:
        print(f"ERROR: {exc.user_message()}", file=sys.stderr)
        return 1

    rep = build_report(view.values)
    print("\n" + "=" * 70)
    print(f"FINAL: {rep['final_decision']} - {rep['outcome']}")
    print(f"AI recommendation: {rep['ai_decision']} | risk {rep['risk_score']}/100 | "
          f"reviewer: {rep['human_decision']}")
    print(f"DTI {rep['dti']:.1f}% | LTV {rep['ltv']:.1f}% | reserves {rep['reserves']}")
    for condition in rep["conditions"]:
        print(f"  condition: {condition}")
    expected = samples.normalize_expected(application.get("expected_decision"))
    if expected:
        print(f"Expected (sample label): {expected}")
    print(f"Thread id: {view.thread_id} (open it in the app's Results tab)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
