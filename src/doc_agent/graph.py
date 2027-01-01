from langgraph.graph import END, START, StateGraph

from doc_agent.doctypes import get_document_type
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


def build_graph():
    """
    research_inputs (model ⇄ tools)
      → analyze_request → analyze_gaps → write_draft
      → review_quality ⇄ write_draft (max 2 revisions)
      → export_document
    """
    graph = StateGraph(AgentState)

    graph.add_node("research_inputs", research_inputs)
    graph.add_node("analyze_request", analyze_request)
    graph.add_node("analyze_gaps", analyze_gaps)
    graph.add_node("write_draft", write_draft)
    graph.add_node("review_quality", review_quality)
    graph.add_node("export_document", export_document)

    graph.add_edge(START, "research_inputs")
    graph.add_edge("research_inputs", "analyze_request")
    graph.add_edge("analyze_request", "analyze_gaps")
    graph.add_edge("analyze_gaps", "write_draft")
    graph.add_edge("write_draft", "review_quality")
    graph.add_conditional_edges(
        "review_quality",
        should_revise,
        {"write_draft": "write_draft", "export_document": "export_document"},
    )
    graph.add_edge("export_document", END)

    return graph.compile()


def run_agent(
    source_path: str, request: str, doc_type: str, output_path: str = "output"
) -> AgentState:
    """Adapt a document. `request` is a link or the request text itself."""
    get_document_type(doc_type)  # fail early on a typo
    return build_graph().invoke(new_agent_state(source_path, request, doc_type, output_path))
