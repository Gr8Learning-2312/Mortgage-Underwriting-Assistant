"""Streamlit UI for the mortgage underwriting assistant.

UI only: every action calls `app.services.*`, which holds the workflow logic.
Run from the repo root:  streamlit run app/main.py
"""

from __future__ import annotations

import asyncio
import html
import json
import logging
from typing import Any, Callable, Dict, List, Optional

import pandas as pd
import streamlit as st

from app.config import get_settings
from app.errors import UnderwritingError
from app.services import report as report_service
from app.services import samples, underwriting
from app.tools.metrics import case_metrics, describe_reserves, rate_credit, rate_dti, rate_ltv
from app.utils.health import run_all_checks
from app.utils.logging import configure_logging

configure_logging()
logger = logging.getLogger("app.ui")
settings = get_settings()

st.set_page_config(page_title="Mortgage Underwriting Assistant", page_icon="🏠", layout="wide")

SAMPLE_LABELS = {0: "Strong applicant", 1: "Borderline applicant", 2: "Weak applicant"}
DECISION_STYLE = {"APPROVED": st.success, "CONDITIONAL_APPROVAL": st.warning, "DENIED": st.error}
DECISION_TEXT = {"APPROVED": "Approved", "CONDITIONAL_APPROVAL": "Conditional approval", "DENIED": "Denied"}


# ---------------------------------------------------------------------------------------------
# Helpers (presentation only)
# ---------------------------------------------------------------------------------------------

def guarded(action: Callable[[], Any], what: str) -> Any:
    """Run an action; show a clear message instead of a stack trace if it fails."""
    try:
        return action()
    except UnderwritingError as exc:
        st.error(f"**{what} failed.** {exc.user_message()}")
    except Exception as exc:  # unexpected: log the detail, show a short message
        logger.exception("%s failed", what)
        st.error(f"**{what} failed.** {type(exc).__name__}: {exc}")
    return None


def run(coro: Any) -> Any:
    """Run a coroutine from Streamlit's (non-async) script thread."""
    return asyncio.run(coro)


def decision_banner(decision: Optional[str], prefix: str = "") -> None:
    show = DECISION_STYLE.get(decision or "", st.info)
    show(f"{prefix}**{DECISION_TEXT.get(decision or '', decision or 'Pending')}**")


def figures_row(app_data: Dict[str, Any]) -> None:
    m = case_metrics(app_data)
    cols = st.columns(5)
    cols[0].metric("Credit score", app_data.get("credit_score"), rate_credit(app_data.get("credit_score") or 0),
                   delta_color="off")
    cols[1].metric("Back-end DTI", f"{m['back_end_dti']:.1f}%", rate_dti(m["back_end_dti"]), delta_color="off")
    cols[2].metric("LTV", f"{m['ltv']:.1f}%", rate_ltv(m["ltv"]), delta_color="off")
    cols[3].metric("Qualifying income", f"${m['qualifying_income']:,.0f}/mo", f"PITI ${m['piti']:,.0f}",
                   delta_color="off")
    cols[4].metric("Post-closing reserves", describe_reserves(m).split(" (")[0],
                   f"{m['required_reserve_months']} months required", delta_color="off")
    st.caption(f"DTI exception test: {m['dti_exception']}  \nIncome: {m['income_note']}")


def case_label(record: Any) -> str:
    decision = record.final_decision or record.ai_decision or "—"
    return f"{record.case_id} · {record.status.lower()} · {decision} · {record.created_at[:16].replace('T', ' ')}"


@st.cache_data(ttl=15, show_spinner=False)
def system_status() -> List[Dict[str, Any]]:
    return [vars(r) for r in run(run_all_checks(settings))]


# ---------------------------------------------------------------------------------------------
# Sidebar: system status
# ---------------------------------------------------------------------------------------------

with st.sidebar:
    st.header("System status")
    if st.button("Refresh status", width="stretch"):
        system_status.clear()
    checks = system_status()
    for check in checks:
        icon = "🟢" if check["ok"] else "🔴"
        st.markdown(f"{icon} **{check['name']}**  \n<small>{check['detail']}</small>", unsafe_allow_html=True)
        if not check["ok"] and check["hint"]:
            st.caption(check["hint"])
    all_ready = all(c["ok"] for c in checks)
    st.divider()
    st.caption(f"Model: `{settings.llm_model}` · Embeddings: `{settings.embedding_model}`")
    st.caption(f"MCP: `{settings.mcp_server_url}`  \nCritic: `{settings.critic_a2a_url}`")
    paused = guarded(lambda: underwriting.list_cases("PAUSED", settings), "Loading the review queue") or []
    if paused:
        st.warning(f"{len(paused)} case(s) waiting for senior underwriter review")

st.title("🏠 Mortgage Underwriting Assistant")
st.caption("Specialist AI agents analyse a loan file against the written policy, a Critic peer-reviews "
           "them, a Decision Agent recommends, and a senior underwriter signs off on conditional approvals.")

tab_new, tab_results, tab_review, tab_eval, tab_about = st.tabs(
    ["New application", "Results", "Review queue", "Evaluation", "How it works"])

# ---------------------------------------------------------------------------------------------
# Tab 1: New application
# ---------------------------------------------------------------------------------------------

with tab_new:
    source = st.radio("Application source", ["Sample case", "Upload JSON file", "Paste JSON"], horizontal=True)
    application: Optional[Dict[str, Any]] = None
    expected: Optional[str] = None

    if source == "Sample case":
        cases = guarded(lambda: samples.load_sample_cases(settings.sample_cases_path), "Loading sample cases") or []
        if cases:
            index = st.selectbox(
                "Sample application", range(len(cases)),
                format_func=lambda i: f"{cases[i]['case_id']} — {SAMPLE_LABELS.get(i, 'Sample')} "
                                      f"(expected {samples.normalize_expected(cases[i].get('expected_decision'))})")
            application = cases[index]
            expected = samples.normalize_expected(application.get("expected_decision"))
    elif source == "Upload JSON file":
        uploaded = st.file_uploader("Application JSON (same layout as data/mortgage_test_cases.json)", type=["json"])
        if uploaded is not None:
            application = guarded(lambda: samples.parse_application_json(uploaded.getvalue().decode("utf-8")),
                                  "Reading the application")
    else:
        text = st.text_area("Application JSON", height=260, placeholder='{"case_id": "MTG-...", ...}')
        if text.strip():
            application = guarded(lambda: samples.parse_application_json(text), "Reading the application")

    if application:
        st.subheader(f"Case {application.get('case_id')}")
        figures_row(application)
        with st.expander("Privacy: what the AI agents receive"):
            sanitized = underwriting.build_graph_input(application)["sanitized_data"]
            rows = [{"Field": f, "As submitted": str(application.get(f, "—")), "Sent to the agents": str(sanitized.get(f, "—"))}
                    for f in ("name", "ssn", "phone", "email", "address")]
            st.table(pd.DataFrame(rows))
            st.caption("Identifiers are removed before the workflow starts and are never stored or sent to the model.")

        force_review = st.checkbox("Send every decision to a senior underwriter (not just conditional approvals)",
                                   help="By policy only a CONDITIONAL_APPROVAL needs sign-off. Tick this to "
                                        "review approvals and denials too.")
        if not all_ready:
            st.info("Some services are not ready (see the sidebar). Start them before running.")
        if st.button("Run underwriting", type="primary", disabled=not all_ready):
            with st.status("Underwriting in progress…", expanded=True) as status:
                view = guarded(lambda: run(underwriting.run_case(
                    application, on_event=lambda e: status.write(e.message), force_review=force_review,
                    settings=settings)), "Underwriting")
                if view is None:
                    status.update(label="Underwriting stopped", state="error")
                else:
                    st.session_state["current_thread"] = view.thread_id
                    label = ("Paused for senior underwriter review" if view.paused
                             else f"Complete: {view.values.get('final_decision')}")
                    status.update(label=label, state="complete", expanded=False)
            if view is not None:
                decision_banner(view.values.get("ai_decision"), "AI recommendation: ")
                if expected:
                    st.caption(f"Expected outcome for this sample: {expected}")
                if view.paused:
                    st.warning("This case needs a senior underwriter's sign-off. Open the **Review queue** tab.")
                st.info("Open the **Results** tab for the full report.")

# ---------------------------------------------------------------------------------------------
# Tab 2: Results
# ---------------------------------------------------------------------------------------------

with tab_results:
    records = guarded(lambda: underwriting.list_cases(settings=settings), "Loading cases") or []
    records = [r for r in records if r.status in ("COMPLETE", "PAUSED")]
    if not records:
        st.info("No completed cases yet. Run one from the **New application** tab.")
    else:
        ids = [r.thread_id for r in records]
        current = st.session_state.get("current_thread")
        selected = st.selectbox("Case", ids, index=ids.index(current) if current in ids else 0,
                                format_func=lambda t: case_label(next(r for r in records if r.thread_id == t)))
        view = guarded(lambda: run(underwriting.get_case(selected, settings)), "Loading the case")
        if view is not None:
            values = view.values
            rep = report_service.build_report(values)
            left, right = st.columns([2, 1])
            with left:
                decision_banner(rep["final_decision"], "Final outcome: " if not view.paused else "AI recommendation: ")
                st.write(rep["outcome"] if not view.paused else "Waiting for senior underwriter sign-off.")
            right.metric("Risk score", f"{rep['risk_score']}/100" if rep["risk_score"] is not None else "—")
            figures_row(values.get("sanitized_data") or {})

            if rep["conditions"]:
                st.markdown("**Conditions**\n" + "\n".join(f"- {c}" for c in rep["conditions"]))
            st.markdown(f"**AI recommendation:** {rep['ai_decision']} · **Senior underwriter:** {rep['human_decision']}"
                        + (f" ({rep['reviewer_id']})" if rep["reviewer_id"] else ""))
            if rep["reviewed"]:
                st.caption(f"Reviewer notes: {rep['human_notes']}")
            if rep["human_override"]:
                st.warning(f"Override of the AI recommendation. Justification: {rep['override_justification']}")

            summary_key = f"summary::{selected}::{rep['final_decision']}"
            if st.button("Write executive summary", key="summary_btn"):
                from app.llm import get_llm
                with st.spinner("Writing summary…"):
                    summary = guarded(lambda: run(report_service.executive_summary(rep, get_llm(settings))),
                                      "Writing the summary")
                if summary:
                    st.session_state[summary_key] = summary
            if st.session_state.get(summary_key):
                st.info(st.session_state[summary_key])

            with st.expander("Decision memo", expanded=True):
                st.text(values.get("decision_memo") or "—")
            for name in ("credit", "income", "asset", "collateral"):
                with st.expander(f"{name.capitalize()} analysis"):
                    st.markdown(values.get(f"{name}_analysis") or "—")
                    calls = [e for e in values.get("tool_trace", []) if e.get("agent") == name]
                    if calls:
                        st.caption("Tools called over MCP")
                        st.dataframe(pd.DataFrame([{"tool": e["tool"], "arguments": json.dumps(e["args"]),
                                                    "result": str(e["result"]).splitlines()[0][:160]} for e in calls]),
                                     width="stretch", hide_index=True)
            with st.expander(f"Critic review (A2A) — verdict: {values.get('critic_verdict')}"):
                st.markdown(values.get("critic_review") or "—")
                if rep["risk_flags"]:
                    st.markdown("**Risk flags**\n" + "\n".join(f"- {f}" for f in rep["risk_flags"]))
            with st.expander(f"Compliance — {len(rep['bias_flags'])} bias flag(s), "
                             f"{len(rep['policy_violations'])} policy violation(s)"):
                st.markdown("**Policy violations**\n" + ("\n".join(f"- {v}" for v in rep["policy_violations"]) or "None"))
                st.markdown("**Bias flags**\n" + ("\n".join(f"- {f}" for f in rep["bias_flags"]) or "None"))
            with st.expander("Supervisor plan and routing"):
                st.text(values.get("supervisor_plan") or "—")
                st.markdown("\n".join(f"- {h}" for h in values.get("plan_history", [])))
            with st.expander("Audit trail"):
                st.markdown("\n".join(f"{i}. {s}" for i, s in enumerate(values.get("reasoning_chain", []), 1)))

            st.download_button("Download report (Markdown)",
                               report_service.report_markdown(values, st.session_state.get(summary_key)),
                               file_name=f"{rep['case_id']}_report.md", mime="text/markdown")

# ---------------------------------------------------------------------------------------------
# Tab 3: Review queue (human in the loop)
# ---------------------------------------------------------------------------------------------

with tab_review:
    pending = guarded(lambda: underwriting.list_cases("PAUSED", settings), "Loading the review queue") or []
    if not pending:
        st.success("No cases are waiting for review.")
    else:
        thread = st.selectbox("Case awaiting sign-off", [r.thread_id for r in pending],
                              format_func=lambda t: case_label(next(r for r in pending if r.thread_id == t)))
        view = guarded(lambda: run(underwriting.get_case(thread, settings)), "Loading the case")
        if view is not None and view.pending_review:
            request = view.pending_review
            decision_banner(request.get("ai_decision"), "AI recommendation: ")
            st.metric("Risk score", f"{request.get('risk_score')}/100")
            st.markdown("**Why review is required**\n" + "\n".join(f"- {r}" for r in request.get("review_reasons", [])))
            if request.get("bias_flags"):
                st.warning("Bias flags:\n" + "\n".join(f"- {f}" for f in request["bias_flags"]))
            with st.expander("Decision memo", expanded=True):
                st.text(request.get("decision_memo") or "—")

            options = ["APPROVED", "CONDITIONAL_APPROVAL", "DENIED"]
            with st.form(f"review_{thread}"):
                decision = st.radio("Your decision", options, index=options.index(request.get("ai_decision"))
                                    if request.get("ai_decision") in options else 1, horizontal=True,
                                    format_func=lambda d: DECISION_TEXT[d])
                reviewer = st.text_input("Reviewer ID", value="senior_underwriter_01")
                notes = st.text_area("Review notes (required)")
                justification = st.text_area("Override justification (required only if your decision differs "
                                             "from the AI recommendation)")
                submitted = st.form_submit_button("Submit decision", type="primary")
            if submitted:
                result = guarded(lambda: run(underwriting.resume_case(thread, decision, reviewer, notes,
                                                                      justification, settings)), "Submitting the review")
                if result is not None:
                    st.session_state["current_thread"] = thread
                    st.success(f"Decision recorded: {DECISION_TEXT[result.values.get('final_decision')]}. "
                               "See the **Results** tab.")
                    st.rerun()

# ---------------------------------------------------------------------------------------------
# Tab 4: Evaluation (DeepEval)
# ---------------------------------------------------------------------------------------------

with tab_eval:
    st.write("Score completed runs with six DeepEval agentic metrics. The AI recommendation is graded, "
             "not the reviewer's decision.")
    st.caption("Each case makes roughly 10–20 extra LLM calls to the judge model and takes a minute or two.")
    done = guarded(lambda: underwriting.list_cases(settings=settings), "Loading cases") or []
    done = [r for r in done if r.status in ("COMPLETE", "PAUSED")]
    if not done:
        st.info("Run at least one case first.")
    else:
        chosen = st.multiselect("Cases to evaluate", [r.thread_id for r in done],
                                default=[r.thread_id for r in done[:1]],
                                format_func=lambda t: case_label(next(r for r in done if r.thread_id == t)))
        if st.button("Run evaluation", disabled=not chosen or not settings.has_api_key):
            from app.evaluation import deepeval_suite
            from app.llm import get_llm
            results: Dict[str, List[Any]] = {}
            progress = st.progress(0.0, text="Evaluating…")
            for i, thread in enumerate(chosen, 1):
                view = guarded(lambda: run(underwriting.get_case(thread, settings)), "Loading the case")
                if view is not None:
                    scored = guarded(lambda: deepeval_suite.evaluate_case(view.values, get_llm(settings)),
                                     f"Evaluating {view.values.get('case_id')}")
                    if scored is not None:
                        results[f"{view.values.get('case_id')} ({thread[-8:]})"] = scored
                progress.progress(i / len(chosen), text=f"Evaluated {i}/{len(chosen)}")
            st.session_state["eval_results"] = results

        results = st.session_state.get("eval_results")
        if results:
            from app.evaluation.deepeval_suite import overall_failures
            table = pd.DataFrame({case: {r.name: r.score for r in rs} for case, rs in results.items()})
            st.dataframe(table.style.format("{:.2f}", na_rep="error"), width="stretch")
            st.bar_chart(table.T, stack=False)
            failures = overall_failures(results)
            if failures:
                st.error(f"Overall: FAIL — {len(failures)} check(s) below threshold\n\n"
                         + "\n".join(f"- {f}" for f in failures))
            else:
                st.success("Overall: PASS — all six metrics met their thresholds")
            for case, rs in results.items():
                with st.expander(f"Reasons — {case}"):
                    for r in rs:
                        mark = "✅" if r.passed else "❌"
                        score = "error" if r.score is None else f"{r.score:.2f}"
                        st.markdown(f"{mark} **{r.name}** {score} (threshold {r.threshold})  \n{r.reason}")

# ---------------------------------------------------------------------------------------------
# Tab 5: How it works
# ---------------------------------------------------------------------------------------------

with tab_about:
    st.subheader("Workflow graph (compiled LangGraph)")
    from app.agents.graph import graph_mermaid
    mermaid_src = graph_mermaid()
    # The diagram source is generated by our own code (never user input), so an iframe is safe here.
    # Mermaid draws only once the iframe has a size: tabs that are not open yet are laid out at
    # zero width, which would leave the diagram blank.
    st.iframe(
        f"""<pre class="mermaid" id="graph" style="visibility:hidden">{html.escape(mermaid_src)}</pre>
        <script src="https://cdn.jsdelivr.net/npm/mermaid@10.9.1/dist/mermaid.min.js"></script>
        <script>
          mermaid.initialize({{startOnLoad: false}});
          let drawn = false;
          function draw() {{
            if (drawn || document.body.clientWidth === 0) return;
            drawn = true;
            const node = document.getElementById("graph");
            mermaid.run({{nodes: [node]}}).then(() => {{ node.style.visibility = "visible"; }});
          }}
          new ResizeObserver(draw).observe(document.body);
          draw();
        </script>""",
        height=720)
    with st.expander("Mermaid source (if the diagram does not render offline)"):
        st.code(mermaid_src, language="text")
    st.markdown("""
| Role | Job | Reached via |
|---|---|---|
| Supervisor (LLM planner) | Plans the order of the four analyses, routes them, drives the rework loop | Graph node |
| Credit / Income / Asset / Collateral analysts | Domain analyses; pick their own tools (DTI, LTV, reserves, deposits, policy search) | Graph nodes → **MCP** tool server |
| Critic | Peer-reviews the four analyses; can send one back for rework | **A2A** service |
| Decision Agent | Risk score, decision, conditions, credit memo | Graph node |
| Senior underwriter | Signs off on conditional approvals | **Human-in-the-loop** (`interrupt` / resume) |

PII is removed before the workflow starts. Every agent's output is screened for Fair Lending language.
Policies are retrieved from the policy manual (RAG) and cited by section number.
""")
