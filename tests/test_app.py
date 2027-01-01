from pathlib import Path

from conftest import ROOT, make_resume, skills
from streamlit.testing.v1 import AppTest


def _app(doc_type="resume") -> AppTest:
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30)
    app.session_state["doc_type"] = doc_type
    return app.run()


def _text(app: AppTest) -> str:
    return "\n".join(item.value for item in app.markdown)


def _run_sample(app: AppTest) -> AppTest:
    return app.button(key="sample").click().run()


def test_sample_run_offers_downloads_then_starts_over(use_llm):
    use_llm()
    app = _run_sample(_app())

    assert not app.exception
    assert "All done." in _text(app)
    work_dir = Path(app.session_state["work_dir"])
    assert {p.suffix for p in (work_dir / "output").iterdir()} == {".txt", ".docx", ".pdf"}

    next(b for b in app.button if b.label == "Start over").click().run()
    assert not work_dir.exists()
    assert app.session_state["source_path"] is None
    assert app.session_state["doc_type"] == "resume"


def test_unconfirmed_claims_are_shown(use_llm):
    use_llm(make_resume(skills=skills("Kubernetes")))
    assert "Done, but check these first" in _text(_run_sample(_app()))


def test_visitors_get_separate_folders(use_llm):
    use_llm()
    assert len({_run_sample(_app()).session_state["work_dir"] for _ in range(2)}) == 2


def test_a_short_request_gets_a_plain_message(use_llm, resume_path):
    use_llm()
    app = _app()
    app.session_state["source_path"] = str(resume_path)
    app.run()
    app.chat_input[0].set_value("hello").run()
    assert not app.exception
    assert "too short for the job posting" in _text(app)


def test_text_before_a_document_asks_for_the_document(use_llm):
    use_llm()
    app = _app("proposal")
    app.chat_input[0].set_value("hello").run()
    assert "attach the company profile as a file first" in _text(app)


def test_changing_the_type_starts_over(use_llm):
    use_llm()
    app = _run_sample(_app())
    app.button_group(key="type_picker").set_value("summary").run()
    assert not app.exception
    assert app.session_state["doc_type"] == "summary"
    assert app.session_state["last_result"] is None
    assert "Attach your report" in _text(app)
