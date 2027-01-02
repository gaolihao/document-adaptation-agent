"""Streamlit page for the document adaptation agent."""

from __future__ import annotations

import html
import logging
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

import streamlit as st

# Hosts such as Streamlit Community Cloud install requirements.txt but not this package.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from doc_agent.config import get_settings
from doc_agent.corrections import changed_words, find_corrections
from doc_agent.demo import demo_types, sample_paths
from doc_agent.doctypes import DOCUMENT_TYPES, DocumentType
from doc_agent.errors import RequestError
from doc_agent.parsers import extract_text
from doc_agent.streaming import StepwiseAgent

logger = logging.getLogger(__name__)

STYLE_FILE = Path(__file__).resolve().parent / "assets" / "style.css"
UPLOAD_ROOT = Path(tempfile.gettempdir()) / "doc_agent_uploads"
UPLOAD_LIFETIME_SECONDS = 6 * 60 * 60
FILE_TYPES = ["pdf", "docx", "txt", "md"]
DOWNLOADS = {
    "pdf": ("PDF", "application/pdf"),
    "docx": ("Word", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
    "txt": ("Text", "text/plain"),
}

BAND = """
<div class="band">
  <nav><strong>Document Adaptation Agent</strong>
  <a href="https://github.com/gaolihao/document-adaptation-agent" target="_blank">Code on GitHub</a></nav>
  <h1>Tailored documents, checked against your original</h1>
  <p>Give the agent a document and a request. It writes a version that fits, then checks its
  numbers, names and promises against your original. Read it before you use it.</p>
</div>
"""

# ---------- State ----------


def _demo_mode() -> bool:
    """Demo mode is on when requested, or when there is no model to use."""
    settings = get_settings()
    if not settings.has_model:
        settings.demo_mode = True
    return settings.demo_mode


def _doc() -> DocumentType:
    return DOCUMENT_TYPES[st.session_state.doc_type]


def _init_session() -> None:
    defaults = {
        "doc_type": "proposal",
        "source_path": None,
        "source_label": None,
        "request": "",
        "runner": None,
        "steps": [],
        "result": None,
        "error": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    if _demo_mode() and not st.session_state.source_path:
        _use_sample()


def _use_sample() -> None:
    source, request = sample_paths(st.session_state.doc_type)
    st.session_state.source_path = str(source)
    st.session_state.source_label = f"sample_{st.session_state.doc_type}.txt"
    st.session_state.request = request.read_text(encoding="utf-8")


def _session_dir() -> Path:
    """A private folder per visitor, so two people's documents can never mix."""
    existing = st.session_state.get("work_dir")
    if existing and Path(existing).is_dir():
        return Path(existing)
    UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    _delete_old_uploads()
    st.session_state.work_dir = tempfile.mkdtemp(dir=UPLOAD_ROOT)
    return Path(st.session_state.work_dir)


def _delete_old_uploads() -> None:
    cutoff = time.time() - UPLOAD_LIFETIME_SECONDS
    for folder in UPLOAD_ROOT.iterdir():
        try:
            if folder.is_dir() and folder.stat().st_mtime < cutoff:
                shutil.rmtree(folder, ignore_errors=True)
        except OSError:
            continue


def _start_over(doc_type: str | None = None) -> None:
    """Forget everything except the document type."""
    doc_type = doc_type or st.session_state.doc_type
    if work_dir := st.session_state.get("work_dir"):
        shutil.rmtree(work_dir, ignore_errors=True)
    st.session_state.clear()
    st.session_state.doc_type = doc_type


def _start_run() -> None:
    st.session_state.update(steps=[], result=None, error=None)
    st.session_state.runner = StepwiseAgent(
        source_path=st.session_state.source_path,
        request=st.session_state.request,
        doc_type=st.session_state.doc_type,
        output_path=str(_session_dir() / "output"),
    )


# ---------- Documents ----------

HEADING = re.compile(r"[A-Z][A-Z0-9 &/,:?'-]{3,}")


def _page_html(text: str) -> str:
    """Lay out plain text as a printed page."""
    parts = []
    for i, line in enumerate(text.strip().splitlines()):
        plain = re.sub(r"\*\*", "", line.strip())
        if not plain:
            continue
        safe = html.escape(plain.lstrip("# "))
        if i == 0 and len(plain) < 90:
            parts.append(f"<h2>{safe}</h2>")
        elif plain.startswith("#"):
            parts.append(f"<h3>{safe}</h3>")
        elif HEADING.fullmatch(plain):
            parts.append(f"<h3>{safe.capitalize()}</h3>")
        elif plain.startswith(("- ", "• ")):
            parts.append(f'<p class="bullet">{html.escape(plain[2:])}</p>')
        else:
            parts.append(f"<p>{safe}</p>")
    return "".join(parts)


def _mark_changes(page: str, original: str) -> str:
    """Mark the lines that are not in the original."""
    before = {re.sub(r"\W+", "", html.escape(line)).lower() for line in original.splitlines()}

    def mark(match: re.Match) -> str:
        if re.sub(r"\W+", "", match[2]).lower() in before:
            return match[0]
        return f"{match[1]}<mark>{match[2]}</mark></p>"

    return re.sub(r'(<p(?: class="bullet")?>)(.*?)</p>', mark, page)


def _panel_title(text: str) -> None:
    st.html(f'<h2 class="panel-title">{html.escape(text)}</h2>')


def _paper(page: str, label: str) -> None:
    st.html(f'<div class="paper" tabindex="0" role="region" aria-label="{html.escape(label)}">{page}</div>')


def _sentence(text: str) -> str:
    return text[:1].upper() + text[1:]


# ---------- Screens ----------


def _render_toolbar() -> None:
    doc, result = _doc(), st.session_state.result
    with st.container(key="toolbar"):
        bar = st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center")
        with bar:
            keys = demo_types() if _demo_mode() else list(DOCUMENT_TYPES)
            chosen = st.segmented_control(
                "Document type",
                keys,
                default=st.session_state.doc_type,
                format_func=lambda key: DOCUMENT_TYPES[key].name,
                disabled=bool(st.session_state.runner),
                label_visibility="collapsed",
                key="type_picker",
            )
            if chosen and chosen != st.session_state.doc_type:
                _start_over(chosen)
                st.rerun()
            actions = st.container(horizontal=True, width="content")
        with actions:
            if result:
                _render_downloads(result)
            elif not st.session_state.runner:
                ready = bool(st.session_state.source_path) and bool(st.session_state.request.strip())
                st.button(
                    f"Write the {doc.result_label}",
                    type="primary",
                    key="run",
                    on_click=_start_run,
                    disabled=not ready,
                )
    if _demo_mode() and not result:
        st.html(
            '<p class="note">This demo uses made-up samples, and the AI\'s answers were prepared in advance. '
            "The checks, corrections and files are real. Each first draft has two made-up claims planted in it "
            "for the agent to catch.</p>"
        )


def _render_downloads(result: dict) -> None:
    stem = Path(st.session_state.source_label or "document").stem
    name = f"{stem}_{_doc().result_label.replace(' ', '_')}"
    for kind, (label, mime) in DOWNLOADS.items():
        st.download_button(
            "Download PDF" if kind == "pdf" else label,
            data=Path(result["output_files"][kind]).read_bytes(),
            file_name=f"{name}.{kind}",
            mime=mime,
            type="primary" if kind == "pdf" else "secondary",
            key=f"download_{kind}",
        )
    st.button("Start over", on_click=_start_over, type="tertiary")


def _render_source() -> None:
    doc, path = _doc(), st.session_state.source_path
    _panel_title(_sentence(doc.source_label))
    if path:
        _paper(_page_html(extract_text(path)), doc.source_label)
        return
    uploaded = st.file_uploader(f"Upload your {doc.source_label}", type=FILE_TYPES, key="upload")
    if uploaded:
        saved = _session_dir() / f"source{Path(uploaded.name).suffix.lower()}"
        saved.write_bytes(uploaded.getbuffer())
        try:
            extract_text(saved)
        except Exception:
            st.error(
                "I couldn't read any text in that file. It may be a scan or password-protected. "
                "Please try another PDF, a Word (.docx) file, or a text file."
            )
        else:
            st.session_state.update(source_path=str(saved), source_label=uploaded.name)
            st.rerun()
    if doc.key in demo_types():
        st.button("Try it with a sample", on_click=_use_sample, key="sample")


def _render_request() -> None:
    doc = _doc()
    _panel_title(_sentence(doc.request_label))
    if _demo_mode():
        _paper(_page_html(st.session_state.request), doc.request_label)
        return
    st.session_state.request = st.text_area(
        f"Paste the {doc.request_label}, or a link to it",
        value=st.session_state.request,
        height=420,
        key=f"request_{st.session_state.source_label}",
    )


def _render_progress(running: str | None) -> None:
    rows = []
    for step in st.session_state.steps:
        kind, icon = ("caught", "!") if step.caught else ("done", "✓")
        rows.append(
            f'<li class="{kind}"><i aria-hidden="true">{icon}</i><div>{html.escape(step.title)}</div>'
            f"<small>{html.escape(step.note)}</small></li>"
        )
    if running:
        rows.append(f'<li class="running"><i></i><div>{html.escape(running)}</div><small>Working</small></li>')
    st.html(f'<ol class="steps">{"".join(rows)}</ol>')


def _render_details() -> None:
    with st.expander("See what the agent did at each step"):
        for step in st.session_state.steps:
            tags = {"supported": "Found", "partial": "Partly", "unsupported": "Not found"}
            details = re.sub(
                r"\[(supported|partial|unsupported)\] (.+?) \(matched: .*\)", lambda m: f"{tags[m[1]]}: {m[2]}", step.details
            )
            st.markdown(f"**{step.title}**\n\n{details}")


def _words(pieces: list[tuple[str, bool]], tag: str) -> str:
    return " ".join(
        f"<{tag}>{html.escape(text)}</{tag}>" if changed else html.escape(text) for text, changed in pieces
    )


def _render_review(result: dict) -> None:
    """What the checks caught, next to what the document says now."""
    doc, issues = _doc(), result["unresolved_issues"]
    fixes = find_corrections(result)
    if issues:
        st.html(f'<p class="verdict">{len(issues)} thing{"s" if len(issues) > 1 else ""} for you to check</p>')
        listed = "\n".join(f"- {issue}" for issue in issues)
        st.warning(f"The agent couldn't confirm these from the {doc.source_label}:\n\n{listed}")
    else:
        heading = (
            f"{len(fixes)} line{'s' if len(fixes) > 1 else ''} corrected before you got it"
            if fixes
            else "Nothing made up was found"
        )
        st.html(f'<p class="verdict">{heading}</p>')
        st.markdown(f"The checks compare words, not meaning, so read the {doc.result_label} before you use it.")

    parts = []
    for fix in fixes[:8]:
        if fix.after:
            old, new = changed_words(fix.before, fix.after)
            before, after = _words(old, "del"), _words(new, "mark")
        else:
            before, after = f"<del>{html.escape(fix.before)}</del>", "Removed"
        reason = html.escape(_sentence(" ".join(fix.reasons)))
        parts.append(
            f'<section class="fix"><h4>{html.escape(fix.section)}</h4>'
            f"<div class='pair'><small>First draft</small><div>{before}</div><small>Now</small><div>{after}</div></div>"
            f"<p>{reason}</p></section>"
        )
    st.html("".join(parts) or "<span></span>")
    _render_details()


def _render_result(result: dict) -> None:
    doc = _doc()
    original = extract_text(st.session_state.source_path)
    same = doc.source_label == doc.result_label
    names = [f"New {doc.result_label}" if same else doc.result_label, f"Original {doc.source_label}" if same else doc.source_label]
    finished, source, request = st.tabs([_sentence(name) for name in [*names, doc.request_label]])
    with finished:
        page = _page_html(Path(result["output_files"]["txt"]).read_text(encoding="utf-8"))
        if doc.keep_structure:
            st.html('<p class="note">New or reworded lines are marked.</p>')
            page = _mark_changes(page, original)
        _paper(page, doc.result_label)
    with source:
        _paper(_page_html(original), doc.source_label)
    with request:
        _paper(_page_html(result["request_text"]), doc.request_label)


# ---------- Running ----------


def _error_message(exc: Exception) -> str:
    if isinstance(exc, RequestError):
        return str(exc)
    logger.exception("Agent run failed")
    return (
        "Something went wrong while contacting the AI model. Please try again in a minute. "
        "If you run this app yourself, check the log and your model settings."
    )


def _run_step() -> None:
    """Run one step, then redraw the page, so each step shows as it happens."""
    runner = st.session_state.runner
    if _demo_mode():
        time.sleep(get_settings().demo_step_seconds)
    try:
        step = runner.run_next()
    except Exception as exc:
        st.session_state.update(runner=None, steps=[], error=_error_message(exc))
    else:
        if step:
            st.session_state.steps.append(step)
        if runner.next_title() is None:
            st.session_state.update(runner=None, result=runner.state)
    st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="Document Adaptation Agent", page_icon=":material/fact_check:", layout="wide"
    )
    st.html(f"<style>{STYLE_FILE.read_text(encoding='utf-8')}</style>")
    _init_session()
    st.html(BAND)
    _render_toolbar()
    if st.session_state.error:
        st.error(st.session_state.error)

    runner, result = st.session_state.runner, st.session_state.result
    left, right = st.columns(2, gap="large")
    # Placeholders are replaced whole, so nothing from the last screen lingers.
    with left.empty().container():
        if result:
            _render_result(result)
        else:
            _render_source()
    with right.empty().container():
        if result:
            _render_review(result)
        elif runner:
            _panel_title("Progress")
            _render_progress(runner.next_title())
        else:
            _render_request()
    if runner:
        _run_step()


if __name__ == "__main__":
    main()
