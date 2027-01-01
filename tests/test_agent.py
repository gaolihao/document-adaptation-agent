import pymupdf
import pytest
from conftest import make_resume, skills
from docx import Document

from doc_agent.errors import RequestError
from doc_agent.graph import run_agent
from doc_agent.models import QualityReview
from doc_agent.streaming import StepwiseAgent


def test_full_run_writes_three_formats_with_contact_details(use_llm, resume_path, job_text, tmp_path):
    use_llm()
    result = run_agent(str(resume_path), job_text, "resume", str(tmp_path))

    files = result["output_files"]
    with pymupdf.open(files["pdf"]) as pdf:
        pdf_text = "".join(page.get_text() for page in pdf)
    docx_text = "\n".join(p.text for p in Document(files["docx"]).paragraphs)
    txt = open(files["txt"], encoding="utf-8").read()
    for text in (pdf_text, docx_text, txt):
        assert text.startswith("Jordan Lee")
        assert "jordan.lee@email.com" in text
        assert "BrightCart" in text and "expense tracker" in text

    assert result["quality_review"].approved
    assert result["unresolved_issues"] == []
    assert result["evidence_notes"].endswith("Docker is supported.")
    assert "[unsupported] Kubernetes" in result["evidence_notes"]


def test_invented_claim_triggers_a_revision_even_if_the_llm_approves(
    use_llm, resume_path, job_text, tmp_path
):
    llm = use_llm(make_resume(skills=skills("Python", "Kubernetes")), make_resume())
    result = run_agent(str(resume_path), job_text, "resume", str(tmp_path))

    assert result["revision_count"] == 2
    assert result["quality_review"].approved
    second_draft_prompt = [text for name, text in llm.prompts if name == "Draft"][1]
    assert "“Kubernetes” is not in the resume" in second_draft_prompt


def test_unfixed_claims_are_reported_not_hidden(use_llm, resume_path, job_text, tmp_path):
    use_llm(make_resume(skills=skills("Python", "Kubernetes")))
    result = run_agent(str(resume_path), job_text, "resume", str(tmp_path))
    assert result["revision_count"] == 3  # first draft plus two revisions
    assert any("Kubernetes" in issue for issue in result["unresolved_issues"])


def test_llm_rejection_is_kept(use_llm, resume_path, job_text, tmp_path):
    use_llm(reviews=[QualityReview(approved=False, issues=["Too vague"])] * 3)
    result = run_agent(str(resume_path), job_text, "resume", str(tmp_path))
    assert result["unresolved_issues"] == ["Too vague"]


def test_bad_job_input_stops_before_any_llm_call(resume_path, tmp_path):
    with pytest.raises(RequestError):
        run_agent(str(resume_path), "Software engineer", "resume", str(tmp_path))


def test_streaming_matches_the_graph(use_llm, resume_path, job_text, tmp_path):
    use_llm(make_resume(skills=skills("Kubernetes")), make_resume())
    agent = StepwiseAgent(str(resume_path), job_text, "resume", str(tmp_path))
    steps = []
    while step := agent.run_next():
        steps.append(step)
    assert [step.title for step in steps if step.caught] == ["Check every claim"]
    text = "\n".join(step.details for step in steps)
    assert "Found issues to fix" in text
    assert "No invented claims found" in text
    assert "of 8" in text
    assert agent.state["revision_count"] == 2


def test_long_resume_uses_more_pages(resume_text, tmp_path):
    from doc_agent.models import Section
    from doc_agent.writers import write_pdf

    bullets = [f"Project {i}: café “quotes” and long text " + "word " * 30 for i in range(40)]
    draft = make_resume(projects=Section(heading="Projects", bullets=bullets))
    with pymupdf.open(write_pdf(draft, ["Zoë Núñez"], tmp_path / "x.pdf")) as pdf:
        assert len(pdf) > 1
        text = "".join(page.get_text() for page in pdf)
    assert "Zoë Núñez" in text and "Project 39" in text


def test_the_previous_draft_is_shown_when_revising(use_llm, resume_path, job_text, tmp_path):
    llm = use_llm(make_resume(skills=skills("Kubernetes")), make_resume())
    run_agent(str(resume_path), job_text, "resume", str(tmp_path))
    first, second = [text for name, text in llm.prompts if name == "Draft"]
    assert "Previous draft" not in first and "Previous draft" in second


def test_an_unknown_type_is_refused(resume_path, job_text, tmp_path):
    with pytest.raises(ValueError, match="Unknown document type"):
        run_agent(str(resume_path), job_text, "poem", str(tmp_path))


def test_a_document_without_a_header_starts_with_its_title(tmp_path):
    from doc_agent.models import Draft, Section
    from doc_agent.writers import export_draft

    draft = Draft(title="A & B <plan>", sections=[Section(heading="One", paragraphs=["Text"])])
    files = export_draft(draft, tmp_path, "../a b")
    assert files["txt"] == tmp_path / "a_b.txt"
    with pymupdf.open(files["pdf"]) as pdf:
        assert pdf[0].get_text().startswith("A & B <plan>")


def test_a_model_that_skips_the_evidence_checks_is_reminded_once(monkeypatch, resume_path, job_text):
    from langchain_core.messages import AIMessage

    from doc_agent import research_agent
    from doc_agent.doctypes import RESUME

    class Lazy:
        calls = 0

        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            self.calls += 1
            return AIMessage(content="Looks good.")

    lazy = Lazy()
    monkeypatch.setattr(research_agent, "get_llm", lambda: lazy)
    result = research_agent.run_research_agent(str(resume_path), job_text, RESUME)
    assert lazy.calls == 2
    assert result["evidence_notes"] == "Looks good."


def test_a_word_limit_the_model_made_up_is_ignored(use_llm, job, resume_path, job_text, tmp_path):
    job.max_words = 77
    use_llm()
    result = run_agent(str(resume_path), job_text, "resume", str(tmp_path))
    assert result["request_analysis"].max_words is None
    assert result["unresolved_issues"] == []
