from __future__ import annotations

from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages

from doc_agent.models import Draft, GapAnalysis, QualityReview, RequestAnalysis


class AgentState(TypedDict, total=False):
    """Shared state flowing through the graph."""

    doc_type: str  # a key of DOCUMENT_TYPES
    source_path: str
    request: str  # a link, or the request text itself
    source_text: str
    request_text: str
    evidence_notes: str
    tool_trace: list[str]
    request_analysis: RequestAnalysis
    gap_analysis: GapAnalysis
    draft: Draft
    rejected_drafts: list[Draft]  # earlier drafts that were sent back
    quality_review: QualityReview
    output_path: str
    output_files: dict[str, str]
    unresolved_issues: list[str]
    coverage: dict[str, int]
    revision_count: int
    messages: Annotated[list, add_messages]


def new_agent_state(source_path: str, request: str, doc_type: str, output_path: str) -> AgentState:
    return {
        "doc_type": doc_type,
        "source_path": source_path,
        "request": request,
        "output_path": output_path,
        "revision_count": 0,
        "messages": [],
        "rejected_drafts": [],
        "tool_trace": [],
        "evidence_notes": "",
    }
