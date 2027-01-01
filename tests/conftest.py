from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from doc_agent import nodes, research_agent
from doc_agent.config import get_settings
from doc_agent.demo import sample_paths
from doc_agent.models import (
    Draft,
    Entry,
    GapAnalysis,
    QualityReview,
    RequestAnalysis,
    Section,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    """A made-up key keeps tests out of demo mode and away from a developer's .env."""
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setenv("DEMO_MODE", "false")
    monkeypatch.setenv("MODEL_URL", "")
    get_settings.cache_clear()
    yield get_settings()
    get_settings.cache_clear()


@pytest.fixture
def resume_path() -> Path:
    return sample_paths("resume")[0]


@pytest.fixture
def resume_text(resume_path) -> str:
    return resume_path.read_text(encoding="utf-8")


@pytest.fixture
def job_text() -> str:
    return sample_paths("resume")[1].read_text(encoding="utf-8")


@pytest.fixture
def job() -> RequestAnalysis:
    return RequestAnalysis(
        title="Senior Software Engineer",
        organization="Northstar Labs",
        must_have=["Python", "TypeScript", "REST APIs", "AWS", "Docker"],
        nice_to_have=["Kubernetes production experience"],
        key_terms=["observability", "CI/CD"],
        summary="Backend platform role.",
    )


def make_resume(**changes: Section) -> Draft:
    """A truthful rewrite of the sample resume. Pass a section by name to replace it."""
    sections = {
        "summary": Section(
            heading="Professional Summary",
            paragraphs=["Software engineer with 6 years building Python backends on AWS."],
        ),
        "skills": skills("Python", "TypeScript", "FastAPI", "AWS (EC2, S3, RDS, Lambda)", "RESTful APIs"),
        "experience": Section(
            heading="Experience",
            entries=[
                Entry(
                    lines=["Software Engineer II — BrightCart, Remote", "Jan 2022 – Present"],
                    bullets=["Built FastAPI services used by 200,000 monthly users", "Cut p95 API latency by 28%"],
                ),
                Entry(
                    lines=["Software Engineer — Helio Health, Boston, MA", "Jun 2019 – Dec 2021"],
                    bullets=["Developed Python microservices for patient scheduling"],
                ),
            ],
        ),
        "projects": Section(
            heading="Projects", bullets=["Personal expense tracker API (FastAPI + PostgreSQL + React)"]
        ),
    }
    return Draft(
        title="Jordan Lee",
        sections=list({**sections, **changes}.values()),
        changes_made=["Moved AWS work up"],
    )


def skills(*names: str) -> Section:
    return Section(heading="Skills", bullets=list(names))


class FakeLLM:
    """Stands in for Gemini: replays tool calls, then returns prepared objects."""

    def __init__(self, job: RequestAnalysis, drafts: list[Draft], reviews=None) -> None:
        self.job = job
        self.drafts = list(drafts)
        self.reviews = list(reviews or [])
        self.prompts: list[tuple[str, str]] = []
        self._turn = 0

    def bind_tools(self, tools):
        self.tools = tools
        return self

    def with_structured_output(self, schema):
        return _Structured(self, schema)

    def invoke(self, messages):
        self._turn += 1
        if self._turn == 1:
            calls = [("read_source", {}), ("read_request", {})]
        elif self._turn == 2:
            calls = [("evidence_check", {"claim": "Docker"}), ("evidence_check", {"claim": "Kubernetes"})]
        else:
            # Gemini 3 returns content blocks rather than a plain string.
            return AIMessage(content=[{"type": "text", "text": "Docker is supported."}])
        return AIMessage(
            content="",
            tool_calls=[
                {"name": name, "args": args, "id": f"{self._turn}-{i}"}
                for i, (name, args) in enumerate(calls)
            ],
        )


class _Structured:
    def __init__(self, llm: FakeLLM, schema) -> None:
        self.llm, self.schema = llm, schema

    def invoke(self, messages):
        self.llm.prompts.append((self.schema.__name__, messages[-1].content))
        if self.schema is RequestAnalysis:
            return self.llm.job
        if self.schema is GapAnalysis:
            return GapAnalysis(match_score=70, strategy="Lead with AWS.")
        if self.schema is Draft:
            return self.llm.drafts.pop(0) if len(self.llm.drafts) > 1 else self.llm.drafts[0]
        return self.llm.reviews.pop(0) if self.llm.reviews else QualityReview(approved=True)


@pytest.fixture
def use_llm(monkeypatch, job):
    def install(*drafts: Draft, reviews=None) -> FakeLLM:
        llm = FakeLLM(job, list(drafts) or [make_resume()], reviews)
        monkeypatch.setattr(nodes, "get_llm", lambda *a, **k: llm)
        monkeypatch.setattr(research_agent, "get_llm", lambda *a, **k: llm)
        return llm

    return install
