"""Run the agent one step at a time, with a short message about each step for the page."""

from __future__ import annotations

from collections.abc import Callable

from doc_agent.doctypes import get_document_type
from doc_agent.models import Draft, GapAnalysis, QualityReview, RequestAnalysis
from doc_agent.nodes import (
    analyze_gaps,
    analyze_request,
    export_document,
    research_inputs,
    review_quality,
    should_revise,
    write_draft,
)
from doc_agent.state import AgentState, new_agent_state


def _message(title: str, feedback: str) -> str:
    return f"**{title}**\n\n{feedback.strip()}"


def _listed(items: list[str], limit: int = 8) -> str:
    return ", ".join(items[:limit]) or "—"


def _research_feedback(state: AgentState) -> str:
    doc = get_document_type(state["doc_type"])
    lines = [
        f"- Read the {doc.source_label} ({len(state['source_text'].split())} words)",
        f"- Read the {doc.request_label} ({len(state['request_text'].split())} words)",
    ]
    checks = [line for line in state["evidence_notes"].splitlines() if line.startswith("- [")]
    if checks:
        lines.append(f"- Looked for evidence in the {doc.source_label}:")
        lines.extend(f"  {line}" for line in checks[:6])
    return "\n".join(lines)


def _request_feedback(request: RequestAnalysis) -> str:
    asker = f" for **{request.organization}**" if request.organization else ""
    lines = [f"- **{request.title}**{asker}", f"- Must have: {_listed(request.must_have)}"]
    if request.nice_to_have:
        lines.append(f"- Nice to have: {_listed(request.nice_to_have)}")
    if request.max_words:
        lines.append(f"- Word limit: {request.max_words}")
    return "\n".join([*lines, *([f"- {request.summary}"] if request.summary.strip() else [])])


def _gaps_feedback(gaps: GapAnalysis) -> str:
    lines = [
        f"- Match: **{gaps.match_score}/100**",
        f"- Covered: {_listed(gaps.matched)}",
        f"- Missing: {_listed(gaps.missing)}",
    ]
    lines += [f"- [{g.status.replace('_', ' ')}] {g.requirement}: {g.suggestion}" for g in gaps.gaps[:3]]
    return "\n".join([*lines, f"- Plan: {gaps.strategy}"])


def _draft_feedback(draft: Draft) -> str:
    lines = [f"- Wrote {len(draft.sections)} sections, {draft.word_count()} words"]
    return "\n".join([*lines, *(f"- {change}" for change in draft.changes_made[:4])])


def _review_feedback(review: QualityReview, *, revising: bool) -> str:
    if review.approved:
        return "- No invented claims found."
    intro = "- Found issues to fix:" if revising else "- **Check these before you use it:**"
    return "\n".join([intro, *(f"  - {issue}" for issue in review.issues[:8])])


def _export_feedback(state: AgentState) -> str:
    doc, coverage = get_document_type(state["doc_type"]), state["coverage"]
    lines = []
    if doc.keep_structure:
        lines.append(
            f"- Words from the {doc.request_label} found: "
            f"**{coverage['before']} → {coverage['after']}** of {coverage['total']}"
        )
    if doc.copy_header:
        lines.append("- The name and contact details were copied over unchanged.")
    return "\n".join([*lines, "- Ready as PDF, Word and plain text."])


class StepwiseAgent:
    """The same steps as graph.py, run one at a time so the page can show progress."""

    def __init__(
        self, source_path: str, request: str, doc_type: str, output_path: str = "output"
    ) -> None:
        self.doc = get_document_type(doc_type)
        self.state = new_agent_state(source_path, request, doc_type, output_path)
        self._next: str | None = "research_inputs"

    def current_progress_label(self) -> str | None:
        """What the next step does, to show while it runs."""
        return self._titles().get(self._next)

    def _titles(self) -> dict[str | None, str]:
        doc = self.doc
        return {
            "research_inputs": f"Reading the {doc.source_label} and the {doc.request_label}",
            "analyze_request": "Working out what was asked for",
            "analyze_gaps": f"Comparing it with the {doc.source_label}",
            "write_draft": f"Writing the {doc.result_label}",
            "review_quality": "Checking every claim",
            "export_document": "Making the files",
        }

    def run_next(self) -> tuple[str | None, bool]:
        """Run the next step. Returns (message about it, whether the run is complete)."""
        step, title = self._next, self.current_progress_label()
        if step is None:
            return None, True

        run: dict[str, Callable[[AgentState], dict]] = {
            "research_inputs": research_inputs,
            "analyze_request": analyze_request,
            "analyze_gaps": analyze_gaps,
            "write_draft": write_draft,
            "review_quality": review_quality,
            "export_document": export_document,
        }
        self.state.update(run[step](self.state))
        state = self.state

        if step == "research_inputs":
            self._next, feedback = "analyze_request", _research_feedback(state)
        elif step == "analyze_request":
            self._next, feedback = "analyze_gaps", _request_feedback(state["request_analysis"])
        elif step == "analyze_gaps":
            self._next, feedback = "write_draft", _gaps_feedback(state["gap_analysis"])
        elif step == "write_draft":
            self._next, feedback = "review_quality", _draft_feedback(state["draft"])
        elif step == "review_quality":
            self._next = should_revise(state)
            revising = self._next == "write_draft"
            feedback = _review_feedback(state["quality_review"], revising=revising)
        else:
            self._next, feedback = None, _export_feedback(state)
        return _message(title or "", feedback), False
