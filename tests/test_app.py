from pathlib import Path

from conftest import ROOT, make_resume, skills
from streamlit.testing.v1 import AppTest


def _app(doc_type="resume") -> AppTest:
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30)
    app.session_state["doc_type"] = doc_type
    return app.run()


def _text(app: AppTest) -> str:
    return "\n".join(item.value for item in [*app.markdown, *app.get("html"), *app.warning, *app.error])


def _run_sample(app: AppTest) -> AppTest:
    app.button(key="sample").click().run()
    return app.button(key="run").click().run()


def test_sample_run_offers_downloads_then_starts_over(use_llm):
    use_llm()
    app = _run_sample(_app())

    assert not app.exception
    assert "Nothing made up was found" in _text(app)
    work_dir = Path(app.session_state["work_dir"])
    assert {p.suffix for p in (work_dir / "output").iterdir()} == {".txt", ".docx", ".pdf"}

    next(b for b in app.button if b.label == "Start over").click().run()
    assert not work_dir.exists()
    assert app.session_state["source_path"] is None
    assert app.session_state["doc_type"] == "resume"


def test_unconfirmed_claims_are_shown(use_llm):
    use_llm(make_resume(skills=skills("Kubernetes")))
    assert "couldn't confirm these from the resume" in _text(_run_sample(_app()))


def test_visitors_get_separate_folders(use_llm):
    use_llm()
    assert len({_run_sample(_app()).session_state["work_dir"] for _ in range(2)}) == 2


def test_a_short_request_gets_a_plain_message(use_llm):
    use_llm()
    app = _app()
    app.button(key="sample").click().run()
    app.text_area[0].set_value("hello").run()
    app.button(key="run").click().run()
    assert not app.exception
    assert "too short for the job posting" in _text(app)


def test_writing_needs_a_document_and_a_request(use_llm):
    use_llm()
    app = _app("proposal")
    assert app.button(key="run").disabled
    app.button(key="sample").click().run()
    assert not app.button(key="run").disabled


def test_changing_the_type_starts_over(use_llm):
    use_llm()
    app = _run_sample(_app())
    app.button_group(key="type_picker").set_value("summary").run()
    assert not app.exception
    assert app.session_state["doc_type"] == "summary"
    assert app.session_state["result"] is None
    assert app.session_state["source_path"] is None
