"""Pair each claim the code checks rejected with what the final document says instead."""

from __future__ import annotations

import difflib
from dataclasses import dataclass

from doc_agent.doctypes import get_document_type
from doc_agent.guardrails import find_unsupported_claims
from doc_agent.models import Section
from doc_agent.state import AgentState


@dataclass(frozen=True)
class Correction:
    section: str
    before: str
    after: str | None  # None if the line was removed
    reasons: tuple[str, ...]


def _lines(section: Section) -> list[str]:
    return [*(line for entry in section.entries for line in entry.lines), *section.texts()]


def find_corrections(state: AgentState) -> list[Correction]:
    """Check the rejected drafts line by line, and find each flagged line's replacement."""
    doc = get_document_type(state["doc_type"])
    final = {line for section in state["draft"].sections for line in _lines(section)}
    found: dict[str, Correction] = {}
    for draft in state.get("rejected_drafts") or []:
        for section in draft.sections:
            for line in _lines(section):
                if line in final or line in found:
                    continue
                alone = draft.model_copy(
                    update={"sections": [Section(heading=section.heading, bullets=[line])]}
                )
                reasons = find_unsupported_claims(
                    state["source_text"], alone, doc, state["request_analysis"], state["request_text"]
                )
                if reasons:
                    close = difflib.get_close_matches(line, final, n=1, cutoff=0.6)
                    prefix = f"{section.heading}: "
                    found[line] = Correction(
                        section.heading,
                        line,
                        close[0] if close else None,
                        tuple(reason.removeprefix(prefix) for reason in reasons),
                    )
    return list(found.values())


def changed_words(before: str, after: str) -> tuple[list[tuple[str, bool]], list[tuple[str, bool]]]:
    """Split two lines into pieces, each marked with whether it differs from the other line."""
    old, new = before.split(), after.split()
    left: list[tuple[str, bool]] = []
    right: list[tuple[str, bool]] = []
    for kind, a, b, c, d in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if b > a:
            left.append((" ".join(old[a:b]), kind != "equal"))
        if d > c:
            right.append((" ".join(new[c:d]), kind != "equal"))
    return left, right
