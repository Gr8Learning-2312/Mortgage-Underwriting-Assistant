"""Run the sample cases and score each with the six DeepEval metrics.

Needs the MCP and Critic services running. Cases that pause for review are evaluated as paused:
the AI recommendation is what gets graded.

Usage:
    python scripts/run_eval.py              # all three sample cases
    python scripts/run_eval.py --cases 1 3
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from app.config import get_settings
from app.errors import UnderwritingError
from app.evaluation.deepeval_suite import THRESHOLDS, evaluate_case, overall_failures
from app.llm import get_llm
from app.services import samples, underwriting
from app.utils.logging import configure_logging


def main() -> int:
    configure_logging("WARNING")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", type=int, nargs="+", choices=[1, 2, 3], default=[1, 2, 3])
    args = parser.parse_args()
    settings = get_settings()

    cases = samples.load_sample_cases()
    results = {}
    try:
        judge = get_llm(settings)
        for number in args.cases:
            application = cases[number - 1]
            print(f"\n=== Case {number}: {application['case_id']} "
                  f"(expected {samples.normalize_expected(application.get('expected_decision'))}) ===")
            view = asyncio.run(underwriting.run_case(application, on_event=lambda e: print(f"  - {e.message}"),
                                                     settings=settings))
            print(f"  AI decision: {view.values.get('ai_decision')} (risk {view.values.get('risk_score')}/100)"
                  + ("  [paused for review]" if view.paused else ""))
            scored = evaluate_case(view.values, judge)
            for r in scored:
                mark = "PASS" if r.passed else "FAIL"
                score = "error" if r.score is None else f"{r.score:.2f}"
                print(f"  {mark} {r.name}: {score} (threshold {r.threshold})")
            results[f"Case {number} {application['case_id']}"] = scored
    except UnderwritingError as exc:
        print(f"ERROR: {exc.user_message()}", file=sys.stderr)
        return 1

    names = list(THRESHOLDS)
    print("\n" + "=" * 100)
    print(f"{'Case':<22}" + "".join(f"{n[:16]:>17}" for n in names))
    for case, scored in results.items():
        by_name = {r.name: r.score for r in scored}
        print(f"{case:<22}" + "".join(f"{('error' if by_name.get(n) is None else f'{by_name[n]:.2f}'):>17}"
                                      for n in names))
    failures = overall_failures(results)
    print("=" * 100)
    if failures:
        print(f"OVERALL: FAIL - {len(failures)} check(s) below threshold")
        for line in failures:
            print(f"  - {line}")
        return 2
    print("OVERALL: PASS - all six metrics met their thresholds")
    return 0


if __name__ == "__main__":
    sys.exit(main())
