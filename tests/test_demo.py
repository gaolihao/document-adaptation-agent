import json

import pytest
from conftest import ROOT
from streamlit.testing.v1 import AppTest

from doc_agent.corrections import changed_words, find_corrections
from doc_agent.demo import EXAMPLES, demo_types, sample_paths
from doc_agent.doctypes import DOCUMENT_TYPES
from doc_agent.graph import run_agent

SAMPLES = demo_types()


def test_every_type_except_other_has_a_sample():
    assert set(SAMPLES) == set(DOCUMENT_TYPES) - {"other"}


@pytest.mark.parametrize("key", SAMPLES)
def test_demo_catches_its_invented_claims_and_fixes_them(settings, tmp_path, key):
    settings.demo_mode = True
    source, request = sample_paths(key)
    result = run_agent(str(source), request.read_text(encoding="utf-8"), key, str(tmp_path))
    assert result["revision_count"] == 2
    assert result["unresolved_issues"] == []
    assert "[supported]" in result["evidence_notes"]
    text = open(result["output_files"]["txt"], encoding="utf-8").read()
    answers = json.loads((EXAMPLES / key / "demo.json").read_text(encoding="utf-8"))
    for invented in answers["inventions"].values():
        assert invented not in text


@pytest.mark.parametrize("key", SAMPLES)
def test_each_planted_claim_is_caught_on_its_own(key):
    from doc_agent.guardrails import find_unsupported_claims
    from doc_agent.models import Draft, RequestAnalysis

    source, request = (path.read_text(encoding="utf-8") for path in sample_paths(key))
    answers = json.loads((EXAMPLES / key / "demo.json").read_text(encoding="utf-8"))
    final = json.dumps(answers["draft"], ensure_ascii=False)
    assert len(answers["inventions"]) == 2
    for true, invented in answers["inventions"].items():
        assert true in final
        draft = Draft(**json.loads(final.replace(true, invented)))
        wanted = RequestAnalysis(**answers["request"])
        assert find_unsupported_claims(source, draft, DOCUMENT_TYPES[key], wanted, request), invented


def _page_text(app):
    return "\n".join(item.value for item in [*app.markdown, *app.get("html")])


@pytest.mark.parametrize("key", SAMPLES)
def test_app_without_a_key_runs_the_labelled_demo(settings, key):
    settings.demo_step_seconds = 0
    settings.google_api_key = settings.gemini_api_key = ""
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30)
    app.session_state["doc_type"] = key
    app.run()
    assert "answers were prepared in advance" in _page_text(app)
    assert not app.text_area  # visitors can't send the demo their own documents
    app.button(key="run").click().run()
    assert not app.exception
    text = _page_text(app)
    assert "corrected before you got it" in text
    assert "First draft" in text and "<del>" in text and "<mark>" in text
    assert "Found issues to fix" in text


@pytest.mark.parametrize("key", SAMPLES)
def test_corrections_pair_each_planted_claim_with_its_fix(settings, tmp_path, key):
    settings.demo_mode = True
    source, request = sample_paths(key)
    result = run_agent(str(source), request.read_text(encoding="utf-8"), key, str(tmp_path))
    fixes = find_corrections(result)
    final = open(result["output_files"]["txt"], encoding="utf-8").read()
    assert len(result["rejected_drafts"]) == 1
    assert len(fixes) >= 2
    for fix in fixes:
        assert fix.before not in final and fix.reasons
        assert fix.after is None or fix.after in final


def test_changed_words_marks_only_the_difference():
    assert changed_words("fell to 3% now", "fell to 8% now") == (
        [("fell to", False), ("3%", True), ("now", False)],
        [("fell to", False), ("8%", True), ("now", False)],
    )
