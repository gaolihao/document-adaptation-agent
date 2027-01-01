"""The structured answers the model has to return at each step."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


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


class Entry(BaseModel):
    """A block with its own heading lines, such as a role or a past project."""

    lines: list[str] = Field(description="1-2 heading lines, such as title, organization and dates")
    bullets: list[str] = Field(default_factory=list, description="Details, with no leading dash")


class Section(BaseModel):
    heading: str
    paragraphs: list[str] = Field(default_factory=list)
    entries: list[Entry] = Field(default_factory=list)
    bullets: list[str] = Field(default_factory=list, description="Plain list items, with no leading dash")

    def without_repeats(self) -> Section:
        """Small models sometimes give the same lines as paragraphs, entries and bullets."""
        seen: set[str] = set()

        def fresh(lines: list[str]) -> list[str]:
            kept = []
            for line in lines:
                key = " ".join(line.lower().split()).rstrip(".")
                if key and key not in seen:
                    seen.add(key)
                    kept.append(line)
            return kept

        paragraphs = fresh(self.paragraphs)
        entries = [Entry(lines=e.lines, bullets=fresh(e.bullets)) for e in self.entries]
        # An entry with no details left only repeats its heading.
        entries = [e for e, old in zip(entries, self.entries) if e.bullets or (not old.bullets and fresh(e.lines))]
        return Section(heading=self.heading, paragraphs=paragraphs, entries=entries, bullets=fresh(self.bullets))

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
