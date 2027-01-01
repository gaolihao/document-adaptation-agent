"""Checks on the draft that do not depend on an LLM.

They compare the draft with the source and flag numbers, names and requirements that
the source never mentions. They are word-based, so they can miss a subtle exaggeration
or flag a harmless word; the LLM review and the user still have to read the result.
"""

from __future__ import annotations

import re

from doc_agent.doctypes import DocumentType
from doc_agent.models import Draft, RequestAnalysis, Section
from doc_agent.textmatch import match_terms, specific, stem, stems, words

_NUMBER = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s?([kmb](?![a-z]))?", re.IGNORECASE)
_SCALE = {"k": 1e3, "m": 1e6, "b": 1e9}
_NUMBER_WORDS = {
    word: float(value)
    for value, word in enumerate(
        "one two three four five six seven eight nine ten eleven twelve".split(), start=1
    )
}


def _numbers(text: str) -> dict[float, str]:
    """Each number in the text, with the way it was written."""
    found = {}
    for digits, scale in _NUMBER.findall(text):
        value = float(digits.replace(",", "")) * _SCALE.get(scale.lower(), 1)
        found.setdefault(value, digits.rstrip(",") + scale)
    return found


def _source_numbers(text: str) -> set[float]:
    spelled = {_NUMBER_WORDS[w] for w in re.findall(r"[a-z]+", text.lower()) if w in _NUMBER_WORDS}
    return set(_numbers(text)) | spelled


def mentions_number(text: str, number: float) -> bool:
    return float(number) in _source_numbers(text)


def _parts(item: str) -> list[str]:
    """Split 'Languages: Python, Go' into ['Python', 'Go']."""
    return [part.strip() for part in re.split(r"[,;|()/]", item.split(":", 1)[-1]) if part.strip()]


def _names(text: str) -> list[str]:
    """Words written like names: capitalized mid-sentence, or with several capitals."""
    found = []
    for sentence in re.split(r"(?<=[.!?:;])\s+|\n", text):
        for i, token in enumerate(re.findall(r"[A-Za-z][\w+#&-]*", sentence)):
            capitals = sum(ch.isupper() for ch in token)
            if (i > 0 and token[0].isupper() and len(token) > 1) or capitals > 1:
                found.append(token)
    return found


def _in(heading: str, names: tuple[str, ...]) -> bool:
    return heading.strip().lower() in {name.lower() for name in names}


def find_unsupported_claims(
    source_text: str,
    draft: Draft,
    doc_type: DocumentType,
    request: RequestAnalysis | None = None,
    request_text: str = "",
) -> list[str]:
    """List claims in the draft that the source document does not back up."""
    issues: list[str] = []
    # The organization being written to may be named anywhere, if the request really names it.
    addressed = (
        stems(f"{request.organization or ''} {request.title}") & stems(request_text) if request else set()
    )
    for section in draft.sections:
        # Only sections that restate the request may use facts from it.
        restates = _in(section.heading, doc_type.request_sections)
        allowed = f"{source_text}\n{request_text}" if restates else source_text
        issues.extend(
            _check_section(section, allowed, doc_type, None if restates else request, addressed)
        )
    if request and request.max_words and draft.word_count() > request.max_words:
        # Trust the limit only if the request really contains that number.
        if mentions_number(request_text, request.max_words):
            issues.append(f"It has {draft.word_count()} words. The limit is {request.max_words}.")
    return list(dict.fromkeys(issues))


def _check_section(
    section: Section,
    allowed: str,
    doc_type: DocumentType,
    request: RequestAnalysis | None,
    addressed: set[str],
) -> list[str]:
    source, numbers, where = stems(allowed), _source_numbers(allowed), doc_type.source_label
    issues: list[str] = []
    reported: set[str] = set()

    headings = [line for entry in section.entries for line in entry.lines]
    for text in [*headings, *section.texts()]:
        for value, number in _numbers(text).items():
            if value not in numbers:
                issues.append(f"{section.heading}: the number {number} is not in the {where}.")

    for line in headings:
        if words(line) and match_terms(line, source)[1] < 0.75:
            issues.append(f"{section.heading}: “{line}” does not match anything in the {where}.")

    if _in(section.heading, doc_type.listed_sections):
        for part in (part for text in section.texts() for part in _parts(text)):
            named = specific(part)
            if named and match_terms(named, source)[1] < 0.6:
                issues.append(f"{section.heading}: “{part}” is not in the {where}.")
        return issues

    written = stems(" ".join(section.texts()))
    for requirement in [*request.must_have, *request.nice_to_have] if request else []:
        for part in _parts(requirement):
            named = stems(specific(part))
            if named and named <= written and not named & source:
                issues.append(
                    f"{section.heading}: “{part}” comes from the {doc_type.request_label}, "
                    f"not the {where}."
                )
                reported |= named

    for name in (name for text in section.texts() for name in _names(text)):
        unknown = stems(specific(name)) - source - addressed - reported
        if unknown:
            issues.append(f"{section.heading}: the name “{name}” is not in the {where}.")
            reported |= {stem(word) for word in words(name)}
    return issues


def request_coverage(request: RequestAnalysis, text: str) -> tuple[int, int]:
    """Count how many of the request's requirements and key terms appear in the text."""
    terms = {
        term.strip().lower()
        for term in [*request.must_have, *request.nice_to_have, *request.key_terms]
        if words(term)
    }
    source = stems(text)
    covered = sum(match_terms(specific(term) or term, source)[1] >= 0.6 for term in terms)
    return covered, len(terms)
