from __future__ import annotations

from pathlib import Path

from doc_agent.parsers.docx_parser import extract_text_from_docx
from doc_agent.parsers.pdf import extract_text_from_pdf


SUPPORTED_SUFFIXES = {".pdf", ".docx", ".doc", ".txt", ".md"}


def extract_text(path: str | Path) -> str:
    """Load text from PDF, Word, or plain text."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        text = extract_text_from_pdf(file_path)
    elif suffix in {".docx", ".doc"}:
        if suffix == ".doc":
            raise ValueError(
                "Legacy .doc is not supported. Save as .docx or PDF, then retry."
            )
        text = extract_text_from_docx(file_path)
    elif suffix in {".txt", ".md"}:
        text = file_path.read_text(encoding="utf-8", errors="replace").lstrip("\ufeff")
    else:
        raise ValueError(
            f"Unsupported file type '{suffix}'. "
            f"Use one of: {', '.join(sorted(SUPPORTED_SUFFIXES))}"
        )

    cleaned = "\n".join(line.rstrip() for line in text.splitlines()).strip()
    if not cleaned:
        raise ValueError(f"No extractable text found in {file_path.name}")
    return cleaned

