"""The structured answers the model has to return at each step."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from doc_agent.textmatch import stems


class RequestAnalysis(BaseModel):
    """What the result has to achieve."""

    title: str = Field(description="Short name of what is being asked for, such as the job title or project")
    organization: str | None = Field(default=None, description="Who is asking, if named")
    audience: str | None = Field(default=None, description="Who will read the result, if stated")
    must_have: list[str] = Field(
        default_factory=list, description="Hard requirements, each a short phrase of 1-5 words"
    )
    nice_to_have: list[str] = Field(
        default_factory=list, description="Preferred extras, each a short phrase of 1-5 words"
    )
    key_terms: list[str] = Field(
        default_factory=list, description="Important words and phrases used in the request"
    )
    max_words: int | None = Field(
        default=None, description="Word limit, only if the request gives one as a number"
    )
    summary: str = Field(description="1-3 sentences on what is being asked for, not the answer")


class GapItem(BaseModel):
    requirement: str
    status: Literal["strong_match", "partial_match", "missing", "transferable"]
    evidence: str = Field(description="Where the source shows this, or why it is missing")
    suggestion: str = Field(description="How to present it without inventing anything")


class GapAnalysis(BaseModel):
    match_score: int = Field(ge=0, le=100, description="How well the source already covers the request")
    matched: list[str] = Field(default_factory=list, description="Requirements the source supports")
    missing: list[str] = Field(default_factory=list, description="Requirements the source does not support")
    gaps: list[GapItem] = Field(default_factory=list)
    strategy: str = Field(description="Overall plan for the new document")


# Helper verbs change nothing about what a line says. "Not" and "no" do, so they stay.
_HELPERS = {"was", "were", "has", "have", "had", "also"}
_ABBREVIATION = re.compile(r"\b(?:inc|ltd|co|corp|llc|jr|sr)\.$", re.IGNORECASE)


def _is_sentence(line: str) -> bool:
    line = line.strip()
    return line.endswith((".", "!", "?")) and len(line.split()) >= 6 and not _ABBREVIATION.search(line)


def _key(line: str) -> str:
    return " ".join(line.lower().split()).rstrip(".")


def _fresh(lines: list[str], said: list[str]) -> list[str]:
    """Drop lines that repeat an earlier line, or only repeat part of an earlier sentence."""
    keys = {_key(line) for line in said}
    sentences = [stems(s) for line in said for s in re.split(r"(?<=[.!?])\s+", line)]
    kept = []
    for line in lines:
        facts = stems(line) - _HELPERS
        # Short lines, such as skills, are only dropped when they are exactly the same.
        repeated = len(facts) >= 4 and any(facts <= sentence for sentence in sentences)
        if not _key(line) or _key(line) in keys or repeated:
            continue
        kept.append(line)
        keys.add(_key(line))
        sentences += [stems(s) for s in re.split(r"(?<=[.!?])\s+", line)]
    return kept


class Entry(BaseModel):
    """A block with its own heading lines, such as a role or a past project."""

    lines: list[str] = Field(description="1-2 heading lines, such as title, organization and dates")
    bullets: list[str] = Field(default_factory=list, description="Details, with no leading dash")


class Section(BaseModel):
    heading: str
    paragraphs: list[str] = Field(default_factory=list)
    entries: list[Entry] = Field(default_factory=list)
    bullets: list[str] = Field(default_factory=list, description="Plain list items, with no leading dash")

    def tidied(self) -> Section:
        """Undo two habits of small models: saying one thing as a paragraph, a heading and a
        bullet, and putting whole sentences where an entry's heading lines belong."""
        paragraphs = list(self.paragraphs)
        merged: dict[tuple[str, ...], list[str]] = {}  # entries, by their heading lines
        loose: list[str] = []
        for entry in self.entries:
            lines = [line for line in entry.lines if not _is_sentence(line)]
            # A moved sentence is still checked, as ordinary text.
            paragraphs += [line for line in entry.lines if _is_sentence(line)]
            own = _fresh(entry.bullets, [])
            # Without details of its own, a heading has to say something new.
            lines = _fresh(lines, own if own else paragraphs)
            if lines:
                merged.setdefault(tuple(lines), []).extend(own)
            else:
                loose += own

        paragraphs = _fresh(paragraphs, [])
        entries = []
        for lines, bullets in merged.items():
            kept = _fresh(bullets, paragraphs)
            if kept or not bullets:
                entries.append(Entry(lines=list(lines), bullets=kept))
        said = [*paragraphs, *(text for e in entries for text in [*e.lines, *e.bullets])]
        return Section(
            heading=self.heading,
            paragraphs=paragraphs,
            entries=entries,
            bullets=_fresh([*loose, *self.bullets], said),
        )

    def texts(self) -> list[str]:
        """All body text, without the entry headings."""
        return [*self.paragraphs, *(b for e in self.entries for b in e.bullets), *self.bullets]


class Draft(BaseModel):
    """The new document."""

    title: str = Field(description="Title of the new document")
    sections: list[Section] = Field(min_length=1)
    changes_made: list[str] = Field(default_factory=list, description="What was changed or chosen, and why")

    def word_count(self) -> int:
        lines = [line for s in self.sections for e in s.entries for line in e.lines]
        return sum(len(t.split()) for s in self.sections for t in s.texts()) + sum(
            len(line.split()) for line in lines
        )


class QualityReview(BaseModel):
    approved: bool
    issues: list[str] = Field(default_factory=list)
    revision_notes: str = Field(default="", description="Concrete fix instructions if not approved")
