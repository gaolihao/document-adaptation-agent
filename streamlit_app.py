"""Streamlit chat page for the document adaptation agent."""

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
from streamlit.elements.widgets.chat import ChatInputValue

# Hosts such as Streamlit Community Cloud install requirements.txt but not this package.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from doc_agent.config import get_settings
from doc_agent.demo import demo_types, sample_paths
from doc_agent.doctypes import DOCUMENT_TYPES, DocumentType
from doc_agent.errors import RequestError
from doc_agent.parsers import extract_text
from doc_agent.streaming import StepwiseAgent

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent
UPLOAD_ROOT = Path(tempfile.gettempdir()) / "doc_agent_uploads"
UPLOAD_LIFETIME_SECONDS = 6 * 60 * 60
FILE_TYPES = ["pdf", "docx", "txt", "md"]
STYLE_FILE = ROOT / "assets" / "style.css"

DEMO_NOTICE = (
    "**Demo.** The AI's answers were prepared in advance for these samples. The evidence checks, "
    "truth checks, revisions and file exports run for real."
)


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
        "messages": [],
        "source_path": None,
        "source_label": None,
        "last_result": None,
        "pending_request": None,
        "agent_runner": None,
        "agent_executing_step": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _has_source() -> bool:
    return bool(st.session_state.source_path)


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


def _start_over() -> None:
    """Forget everything except the chosen document type."""
    doc_type = st.session_state.doc_type
    work_dir = st.session_state.get("work_dir")
    if work_dir:
        shutil.rmtree(work_dir, ignore_errors=True)
    st.session_state.clear()
    st.session_state.doc_type = doc_type


def _save_upload(uploaded_file) -> Path:
    dest = _session_dir() / f"source{Path(uploaded_file.name).suffix.lower()}"
    dest.write_bytes(uploaded_file.getbuffer())
    return dest


def _append(role: str, content: str) -> None:
    st.session_state.messages.append({"role": role, "content": content})


def _set_source(path: Path, label: str) -> None:
    st.session_state.source_path = str(path)
    st.session_state.source_label = label


def _start_sample() -> None:
    source, request = sample_paths(st.session_state.doc_type)
    _set_source(source, f"sample_{st.session_state.doc_type}.txt")
    _queue_run(request.read_text(encoding="utf-8"))


def _agent_busy() -> bool:
    return bool(st.session_state.pending_request or st.session_state.agent_runner)


PROGRESS_MARKER = "<!--agent-progress-->"


def _progress_html(label: str) -> str:
    safe_label = label.rstrip(".")
    return f"""{PROGRESS_MARKER}
<style>
@keyframes agentDotPulse {{
  0%, 80%, 100% {{ opacity: 0.2; }}
  40% {{ opacity: 1; }}
}}
.agent-dot {{
  animation: agentDotPulse 1.4s infinite ease-in-out both;
  font-weight: bold;
}}
.agent-dot:nth-child(2) {{ animation-delay: 0.2s; }}
.agent-dot:nth-child(3) {{ animation-delay: 0.4s; }}
</style>
<p><strong>{safe_label}<span aria-hidden="true"><span class="agent-dot">.</span><span class="agent-dot">.</span><span class="agent-dot">.</span></span></strong></p>"""


def _is_progress_message(content: str) -> bool:
    return content.startswith(PROGRESS_MARKER)


EVIDENCE_LINE = re.compile(r"\[(supported|partial|unsupported)\] (.+?) \(matched: .*\)$", re.MULTILINE)


MATCH_TAG = re.compile(r"- \[(strong match|partial match|missing|transferable)\] ")


def _friendly_step(content: str) -> str:
    """Show the bracketed tags in a step as labels."""
    labels = {
        "supported": ":green-badge[Found]",
        "partial": ":gray-badge[Partly]",
        "unsupported": ":orange-badge[Not found]",
    }
    content = EVIDENCE_LINE.sub(lambda m: f"{labels[m[1]]} {m[2]}", content)
    return MATCH_TAG.sub(lambda m: f"- :gray-badge[{m[1].capitalize()}] ", content)


def _message_kind(message: dict) -> str:
    content = message["content"]
    if message["role"] == "user":
        return "user"
    if _is_progress_message(content):
        return "progress"
    if "Found issues to fix" in content or content.startswith("**Done, but check"):
        return "caught"
    return "step"


def _render_message(index: int, message: dict) -> None:
    # The key gives each kind of message its own CSS class.
    content = message["content"]
    with st.container(key=f"{_message_kind(message)}_{index}"):
        if _is_progress_message(content):
            st.html(content[len(PROGRESS_MARKER) :].strip(), unsafe_allow_javascript=False)
        else:
            st.markdown(_friendly_step(content))


def _render_messages(*, finished: bool) -> None:
    messages = list(enumerate(st.session_state.messages))
    if not finished:
        for index, message in messages:
            _render_message(index, message)
        return
    # Once done, keep the outcome and any caught claims in view and fold the rest away.
    shown = [m for m in messages[:-1] if _message_kind(m[1]) == "caught"] + messages[-1:]
    for index, message in shown:
        _render_message(index, message)
    with st.expander("See every step"):
        for index, message in messages:
            if (index, message) not in shown:
                _render_message(index, message)


HEADING = re.compile(r"[A-Z][A-Z0-9 &/,:?'-]{3,}")


def _page_html(text: str) -> str:
    """Lay out plain text as a printed page."""
    parts = []
    for i, line in enumerate(text.strip().splitlines()):
        safe = html.escape(line.strip())
        if not safe:
            continue
        if i == 0:
            parts.append(f"<h2>{safe}</h2>")
        elif HEADING.fullmatch(line.strip()):
            parts.append(f"<h3>{safe.capitalize()}</h3>")
        elif line.lstrip().startswith(("- ", "• ")):
            parts.append(f'<p class="bullet">{safe[2:]}</p>')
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


def _paper(text: str) -> None:
    st.html(f'<div class="paper">{text}</div>')


def _render_paper() -> None:
    """The source while working, and the finished document next to it when done."""
    doc, result, path = _doc(), st.session_state.last_result, st.session_state.source_path
    if not path and _demo_mode():
        path = sample_paths(doc.key)[0]
    if not path:
        st.html(
            f'<div class="paper paper-empty"><h2>Your {doc.source_label} will appear here</h2>'
            "<p>PDF, Word and text files all work.</p></div>"
        )
        return

    original = extract_text(Path(path))
    if not result:
        st.html(f'<p class="paper-label">The {doc.source_label}</p>')
        _paper(_page_html(original))
        return

    finished, source, request = st.tabs(
        [f"The {doc.result_label}", f"The {doc.source_label}", f"The {doc.request_label}"]
        if doc.source_label != doc.result_label
        else [f"New {doc.result_label}", f"Original {doc.source_label}", f"The {doc.request_label}"]
    )
    with finished:
        page = _page_html(Path(result["output_files"]["txt"]).read_text(encoding="utf-8"))
        if doc.keep_structure:
            st.html('<p class="paper-label">New or reworded lines are marked.</p>')
            page = _mark_changes(page, original)
        _paper(page)
    with source:
        _paper(_page_html(original))
    with request:
        _paper(_page_html(result["request_text"]))


def _render_demo_start() -> None:
    doc = _doc()
    request = sample_paths(doc.key)[1].read_text(encoding="utf-8")
    with st.container(key="posting"):
        st.markdown(f"**The {doc.request_label}**")
        first, _, rest = request.partition("\n")
        # The first line is often a title, which reads badly when run into the text.
        preview = " ".join((rest if first.isupper() or first.startswith("#") else request).split())
        preview = re.sub(r"#+ |\*\*", "", preview)
        st.text(preview if len(preview) < 260 else preview[:240].rsplit(" ", 1)[0] + "…")
        if len(preview) >= 260:
            with st.expander("Read all of it"):
                st.text(re.sub(r"(?m)^#+ |\*\*", "", request))
    st.markdown(
        "The first draft contains two made-up claims. "
        "The agent has to catch both and fix them before you get the file."
    )
    if st.button(f"Write the {doc.result_label}", type="primary", key="run_demo", use_container_width=True):
        _start_sample()
        st.rerun()


def _caught(message: dict) -> int:
    return message["content"].count("\n  - ") if "Found issues to fix" in message["content"] else 0


def _render_scores(result: dict) -> None:
    coverage = result["coverage"]
    figures = [(f"{result['gap_analysis'].match_score}%", "match before writing")]
    if _doc().keep_structure:
        figures.insert(0, (f"{coverage['before']} → {coverage['after']}", f"of {coverage['total']} key words"))
    else:
        figures.append((str(result["draft"].word_count()), "words"))
    caught = sum(_caught(message) for message in st.session_state.messages)
    if caught:
        figures.insert(0, (str(caught), f"problem{'s' if caught > 1 else ''} caught"))
    cells = "".join(f"<div><strong>{value}</strong><span>{text}</span></div>" for value, text in figures)
    st.html(f'<div class="scores">{cells}</div>')


def _format_result_markdown(result: dict) -> str:
    doc, issues = _doc(), result.get("unresolved_issues") or []
    if issues:
        listed = "\n".join(f"- {issue}" for issue in issues)
        return (
            "**Done, but check these first.** I couldn't confirm them from the "
            f"{doc.source_label}:\n\n{listed}"
        )
    return f"**All done.** Read the {doc.result_label} through before you use it."


DOWNLOADS = {
    "pdf": ("PDF", "application/pdf"),
    "docx": (
        "Word",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ),
    "txt": ("Text", "text/plain"),
}


def _download_name(kind: str) -> str:
    stem = Path(st.session_state.source_label or "document").stem
    return f"{stem}_{_doc().result_label.replace(' ', '_')}.{kind}"


def _render_output_actions(result: dict) -> None:
    files = result["output_files"]

    columns = st.columns([2, 1, 1])
    for column, (kind, (label, mime)) in zip(columns, DOWNLOADS.items(), strict=True):
        path = Path(files.get(kind, ""))
        if path.is_file():
            column.download_button(
                f"Download {label}" if kind == "pdf" else label,
                data=path.read_bytes(),
                file_name=_download_name(kind),
                mime=mime,
                use_container_width=True,
                type="primary" if kind == "pdf" else "secondary",
                key=f"download_{kind}",
            )
    st.button("Start over", on_click=_start_over, type="tertiary")
    if not _demo_mode():
        st.caption(f"To try another one with the same {_doc().source_label}, paste the {_doc().request_label} below.")


def _append_step(content: str) -> None:
    """Append an assistant message and render it as its own step."""
    _append("assistant", content)
    _render_message(len(st.session_state.messages) - 1, st.session_state.messages[-1])


def _replace_last_assistant(content: str) -> None:
    if st.session_state.messages and st.session_state.messages[-1]["role"] == "assistant":
        st.session_state.messages[-1]["content"] = content
    else:
        _append("assistant", content)


def _append_progress_step(label: str) -> None:
    _append_step(_progress_html(label))


def _handle_source_file(uploaded_file) -> None:
    path = _save_upload(uploaded_file)
    try:
        extract_text(path)
    except Exception:
        _append(
            "assistant",
            "I couldn't read any text in that file. It may be a scan or password-protected. "
            "Please try another PDF, a Word (.docx) file, or a text file.",
        )
        return
    _set_source(path, uploaded_file.name)
    doc = _doc()
    _append("assistant", f"I've loaded **{uploaded_file.name}**. Now paste the {doc.request_label}, or send a link or a file.")


def _queue_run(request: str) -> None:
    st.session_state.last_result = None
    st.session_state.pending_request = request.strip()


def _error_message(exc: Exception) -> str:
    if isinstance(exc, RequestError):
        return str(exc)
    logger.exception("Agent run failed")
    if "API_KEY is not set" in str(exc):
        return "This app has no Gemini API key yet. Set `GOOGLE_API_KEY`, then try again."
    return (
        "Something went wrong while contacting the AI model. Please try again in a minute. "
        "If you run this app yourself, check the log and that `GOOGLE_API_KEY` is valid."
    )


def _finish_run(message: str, result: dict | None) -> None:
    st.session_state.pending_request = None
    st.session_state.agent_runner = None
    st.session_state.agent_executing_step = False
    st.session_state.last_result = result
    _append("assistant", message)
    st.rerun()


def _process_pending_request() -> None:
    """Run one step, then redraw the page, so each step shows as it happens."""
    if not st.session_state.pending_request:
        return
    if st.session_state.agent_runner is None:
        st.session_state.agent_runner = StepwiseAgent(
            source_path=st.session_state.source_path,
            request=st.session_state.pending_request,
            doc_type=st.session_state.doc_type,
            output_path=str(_session_dir() / "output"),
        )
    runner = st.session_state.agent_runner

    if not st.session_state.agent_executing_step and runner.current_progress_label():
        _append("assistant", _progress_html(runner.current_progress_label()))
        st.session_state.agent_executing_step = True
        st.rerun()

    try:
        if _demo_mode():
            time.sleep(get_settings().demo_step_seconds)
        message, done = runner.run_next()
    except Exception as exc:
        st.session_state.messages.pop()  # the progress line
        _finish_run(_error_message(exc), None)
        return
    if done:
        _finish_run(_format_result_markdown(runner.state), runner.state)
    st.session_state.messages[-1]["content"] = message
    st.session_state.agent_executing_step = False
    st.rerun()


def _handle_chat_input(prompt: ChatInputValue) -> None:
    """First the source document, then the request."""
    text, files = (prompt.text or "").strip(), prompt.files or []
    doc = _doc()
    _append("user", "\n\n".join([*(f"📎 {file.name}" for file in files[:1]), *([text] if text else [])]))

    if not _has_source():
        if files:
            _handle_source_file(files[0])
        else:
            _append("assistant", f"Please attach the {doc.source_label} as a file first.")
        return
    if files:
        path = _session_dir() / f"request{Path(files[0].name).suffix.lower()}"
        path.write_bytes(files[0].getbuffer())
        try:
            text = f"{extract_text(path)}\n\n{text}"
        except Exception:
            _append("assistant", "I couldn't read any text in that file. Please paste the text instead.")
            return
    _queue_run(text)


def _render_type_picker() -> None:
    keys = demo_types() if _demo_mode() else list(DOCUMENT_TYPES)
    started = bool(st.session_state.messages or _agent_busy())
    chosen = st.pills(
        "What do you want to write?",
        keys,
        default=st.session_state.doc_type,
        format_func=lambda key: DOCUMENT_TYPES[key].name,
        disabled=_agent_busy(),
        key="type_picker",
    )
    if chosen and chosen != st.session_state.doc_type:
        st.session_state.doc_type = chosen
        if started or _has_source():
            _start_over()
        st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="Document Adaptation Agent", page_icon=":material/description:", layout="wide"
    )
    st.html(f"<style>{STYLE_FILE.read_text(encoding='utf-8')}</style>")
    _init_session()

    with st.container(key="intro"):
        st.title("Rewrite a document without making things up", anchor=False)
        st.markdown(
            DEMO_NOTICE
            if _demo_mode()
            else "An AI agent writes a version that fits a request, then checks every claim "
            "against your original."
        )
        _render_type_picker()

    paper, side = st.columns([1.15, 1], gap="large")
    with paper:
        _render_paper()
    with side:
        _render_side()


def _render_side() -> None:
    result, doc = st.session_state.last_result, _doc()
    # One replaceable slot, so nothing from the start view lingers beside the first steps.
    top = st.empty()
    if result:
        with top.container():
            _render_scores(result)
            _render_output_actions(result)
    elif not _agent_busy() and not st.session_state.messages:
        with top.container():
            if _demo_mode():
                _render_demo_start()
            else:
                st.markdown(f"Attach your {doc.source_label} below as a PDF, Word or text file.")
                if doc.key in demo_types() and st.button("Use the sample", key="sample"):
                    _start_sample()
                    st.rerun()

    _render_messages(finished=bool(result))

    if not _demo_mode():
        prompt = st.chat_input(
            f"Paste the {doc.request_label} or a link..." if _has_source() else f"Attach the {doc.source_label}...",
            accept_file=True,
            file_type=FILE_TYPES,
            disabled=_agent_busy(),
        )
        if prompt:
            _handle_chat_input(prompt)
            st.rerun()

    _process_pending_request()


if __name__ == "__main__":
    main()
