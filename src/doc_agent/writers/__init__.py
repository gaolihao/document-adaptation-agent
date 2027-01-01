"""Write the finished draft as plain text, Word and PDF."""

from __future__ import annotations

from html import escape
from pathlib import Path

import pymupdf
from docx import Document
from docx.enum.text import WD_PARAGRAPH_ALIGNMENT
from docx.shared import Inches, Pt

from doc_agent.models import Draft, Section

# A list of short items, such as skills, reads better on one line.
_INLINE_ITEMS = 6


def _items(section: Section) -> tuple[list[str], list[str]]:
    """Return (paragraphs, bullets), with many short items joined into one paragraph."""
    items = [item.strip() for item in section.bullets if item.strip()]
    if len(items) >= _INLINE_ITEMS and all(len(i.split()) <= 5 and ":" not in i for i in items):
        return [*section.paragraphs, ", ".join(items)], []
    return section.paragraphs, items


def _top_lines(draft: Draft, header: list[str] | None) -> list[str]:
    """The copied name and contact lines, or else the title."""
    return header or [draft.title]


def to_plain_text(draft: Draft, header: list[str] | None = None) -> str:
    lines = [*_top_lines(draft, header), ""]
    for section in draft.sections:
        paragraphs, bullets = _items(section)
        lines.extend([section.heading.upper(), *paragraphs])
        for i, entry in enumerate(section.entries):
            lines.extend([""] if i else [])
            lines.extend([*entry.lines, *(f"- {bullet}" for bullet in entry.bullets)])
        lines.extend([*(f"- {bullet}" for bullet in bullets), ""])
    return "\n".join(lines).strip() + "\n"


def write_docx(draft: Draft, header: list[str], path: Path) -> Path:
    """Single-column Word file with real headings and lists."""
    doc = Document()
    for part in doc.sections:
        part.left_margin = part.right_margin = Inches(0.8)
        part.top_margin = part.bottom_margin = Inches(0.7)
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(2)

    for index, line in enumerate(_top_lines(draft, header)):
        paragraph = doc.add_paragraph()
        if header:
            paragraph.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
        run = paragraph.add_run(line)
        if index == 0:
            run.bold = True
            run.font.size = Pt(16)

    for section in draft.sections:
        paragraphs, bullets = _items(section)
        doc.add_heading(section.heading, level=2)
        for text in paragraphs:
            doc.add_paragraph(text)
        for entry in section.entries:
            for line in entry.lines:
                paragraph = doc.add_paragraph()
                paragraph.paragraph_format.keep_with_next = True
                paragraph.add_run(line).bold = True
            for bullet in entry.bullets:
                doc.add_paragraph(bullet, style="List Bullet")
        for bullet in bullets:
            doc.add_paragraph(bullet, style="List Bullet")

    doc.save(str(path))
    return path


_PDF_CSS = """
body { font-family: sans-serif; font-size: 10pt; line-height: 1.3; }
h1 { font-size: 16pt; margin: 0 0 2pt 0; }
h2 { font-size: 11.5pt; margin: 9pt 0 3pt 0; }
p { margin: 0 0 2pt 0; }
h1.name, p.contact { text-align: center; }
p.role { font-weight: bold; margin-top: 4pt; }
ul { margin: 0 0 3pt 0; padding-left: 14pt; }
li { margin: 0 0 1.5pt 0; }
"""


def _to_html(draft: Draft, header: list[str]) -> str:
    def listed(items: list[str]) -> str:
        return "<ul>" + "".join(f"<li>{escape(item)}</li>" for item in items) + "</ul>" if items else ""

    first, *rest = _top_lines(draft, header)
    parts = [f'<h1 class="name">{escape(first)}</h1>' if header else f"<h1>{escape(first)}</h1>"]
    parts.extend(f'<p class="contact">{escape(line)}</p>' for line in rest)
    for section in draft.sections:
        paragraphs, bullets = _items(section)
        parts.append(f"<h2>{escape(section.heading)}</h2>")
        parts.extend(f"<p>{escape(text)}</p>" for text in paragraphs)
        for entry in section.entries:
            parts.extend(f'<p class="role">{escape(line)}</p>' for line in entry.lines)
            parts.append(listed(entry.bullets))
        parts.append(listed(bullets))
    return "".join(parts)


def write_pdf(draft: Draft, header: list[str], path: Path) -> Path:
    """Letter-size PDF with selectable text; long lines wrap and long documents paginate."""
    page = pymupdf.paper_rect("letter")
    content = page + (50, 45, -50, -45)
    story = pymupdf.Story(html=_to_html(draft, header), user_css=_PDF_CSS)
    writer = pymupdf.DocumentWriter(str(path))
    more = True
    while more:
        device = writer.begin_page(page)
        more, _ = story.place(content)
        story.draw(device)
        writer.end_page()
    writer.close()
    return path


def export_draft(draft: Draft, out_dir: Path, name: str, header: list[str] | None = None) -> dict[str, Path]:
    """Write the draft as PDF, DOCX and TXT."""
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / _slug(name)
    header = header or []

    txt = Path(f"{base}.txt")
    txt.write_text(to_plain_text(draft, header), encoding="utf-8")
    return {
        "pdf": write_pdf(draft, header, Path(f"{base}.pdf")),
        "docx": write_docx(draft, header, Path(f"{base}.docx")),
        "txt": txt,
    }


def _slug(value: str) -> str:
    cleaned = "".join(ch.lower() if ch.isalnum() else " " for ch in value)
    return "_".join(cleaned.split())[:60] or "document"
