"""A scripted stand-in for the model, so the demo runs without an API key.

Only the model's answers are prepared, one file per sample in examples/<type>/demo.json.
The tools, evidence checks, truth checks, revision loop and exports are the real ones.
Each first draft contains made-up claims on purpose, to show the truth checks catching them.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from langchain_core.messages import AIMessage, ToolMessage

from doc_agent.doctypes import DOCUMENT_TYPES
from doc_agent.models import Draft, GapAnalysis, QualityReview, RequestAnalysis

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def sample_paths(key: str) -> tuple[Path, Path]:
    """The sample source document and request for one document type."""
    return EXAMPLES / key / "source.txt", EXAMPLES / key / "request.txt"


def demo_types() -> list[str]:
    return [key for key in DOCUMENT_TYPES if (EXAMPLES / key / "demo.json").is_file()]


@lru_cache
def _answers(key: str) -> dict:
    return json.loads((EXAMPLES / key / "demo.json").read_text(encoding="utf-8"))


def _find_answers(text: str) -> dict:
    """Pick the sample whose request or source is in the prompt."""
    for key in demo_types():
        source, request = (p.read_text(encoding="utf-8").strip() for p in sample_paths(key))
        if source in text or request in text:
            return _answers(key)
    raise RuntimeError("The demo only has prepared answers for the samples.")


class DemoLLM:
    """Implements the two model interfaces the agent uses."""

    def bind_tools(self, tools) -> DemoLLM:
        return self

    def with_structured_output(self, schema) -> _DemoAnswer:
        return _DemoAnswer(schema)

    def invoke(self, messages) -> AIMessage:
        results = [message for message in messages if isinstance(message, ToolMessage)]
        done = {message.name for message in results}
        if not done:
            calls = [("read_source", {}), ("read_request", {})]
        else:
            answers = _find_answers("\n".join(str(message.content) for message in results))
            if "evidence_check" in done:
                return AIMessage(content=answers["research_summary"])
            calls = [("evidence_check", {"claim": claim}) for claim in answers["claims"]]
        return AIMessage(
            content="",
            tool_calls=[
                {"name": name, "args": args, "id": f"demo-{len(done)}-{i}"}
                for i, (name, args) in enumerate(calls)
            ],
        )


class _DemoAnswer:
    def __init__(self, schema) -> None:
        self.schema = schema

    def invoke(self, messages):
        if self.schema is QualityReview:
            return QualityReview(approved=True)
        prompt = messages[-1].content
        answers = _find_answers(prompt)
        if self.schema is RequestAnalysis:
            return RequestAnalysis(**answers["request"])
        if self.schema is GapAnalysis:
            return GapAnalysis(**answers["gaps"])
        draft = json.dumps(answers["draft"], ensure_ascii=False)
        if "Problems to fix in the previous draft" not in prompt:
            for true, invented in answers["inventions"].items():
                draft = draft.replace(true, invented)
        return Draft(**json.loads(draft))
