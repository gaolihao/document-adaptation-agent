"""Run the agent one step at a time, with a short message about each step for the page."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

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


@dataclass(frozen=True)
class Step:
    """What one step did: a short note for the progress list, and the details."""

    title: str
    note: str
    details: str
    caught: bool = False  # the draft was sent back


def _count(number: int, thing: str) -> str:
    return f"{number} {thing}{'' if number == 1 else 's'}"


class StepwiseAgent:
    """The same steps as graph.py, run one at a time so the page can show progress."""

    def __init__(
        self, source_path: str, request: str, doc_type: str, output_path: str = "output"
    ) -> None:
        self.doc = get_document_type(doc_type)
        self.state = new_agent_state(source_path, request, doc_type, output_path)
        self._next: str | None = "research_inputs"

    def next_title(self) -> str | None:
        """What the next step does, to show while it runs. None when the run is complete."""
        doc, again = self.doc, self.state["revision_count"] > 0
        return {
            "research_inputs": f"Read the {doc.source_label} and the {doc.request_label}",
            "analyze_request": "Work out what was asked for",
            "analyze_gaps": f"Compare it with the {doc.source_label}",
            "write_draft": "Write it again" if again else f"Write the {doc.result_label}",
            "review_quality": "Check every claim",
            "export_document": "Make the files",
        }.get(self._next or "")

    def run_next(self) -> Step | None:
        """Run the next step. Returns None once the run is complete."""
        step, title = self._next, self.next_title()
        if step is None or title is None:
            return None
        run: dict[str, Callable[[AgentState], dict]] = {
            "research_inputs": research_inputs,
            "analyze_request": analyze_request,
            "analyze_gaps": analyze_gaps,
            "write_draft": write_draft,
            "review_quality": review_quality,
            "export_document": export_document,
        }
        self.state.update(run[step](self.state))
        state, caught = self.state, False

        if step == "research_inputs":
            self._next, details = "analyze_request", _research_feedback(state)
            checks = state["evidence_notes"].count("- [")
            missing = state["evidence_notes"].count("- [unsupported]")
            note = f"{_count(checks, 'requirement')} looked up, {missing} not found"
        elif step == "analyze_request":
            request = state["request_analysis"]
            self._next, details = "analyze_gaps", _request_feedback(request)
            note = f"{_count(len(request.must_have), 'requirement')}"
        elif step == "analyze_gaps":
            gaps = state["gap_analysis"]
            self._next, details = "write_draft", _gaps_feedback(gaps)
            note = f"{gaps.match_score}% match"
        elif step == "write_draft":
            self._next, details = "review_quality", _draft_feedback(state["draft"])
            note = f"{state['draft'].word_count()} words"
        elif step == "review_quality":
            review = state["quality_review"]
            self._next = should_revise(state)
            caught = self._next == "write_draft"
            details = _review_feedback(review, revising=caught)
            problems = _count(len(review.issues) or 1, "problem")
            note = (
                "Nothing made up was found"
                if review.approved
                else f"{problems} found, so it goes back" if caught else f"{problems} left for you to check"
            )
        else:
            self._next, details, note = None, _export_feedback(state), "PDF, Word and text"
        return Step(title, note, details, caught)
