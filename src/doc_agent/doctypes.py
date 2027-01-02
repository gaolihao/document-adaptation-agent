"""The kinds of document the agent can adapt.

Everything that depends on the kind of document lives here: what the two inputs are
called, what the writer is asked for, and how strict the checks are. To support a new
kind, add one DocumentType to the list. Nothing else has to change.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DocumentType:
    key: str
    name: str
    source_label: str  # what the user starts from
    request_label: str  # what the result has to fit
    result_label: str
    instructions: str  # what the writer should produce
    sections: tuple[str, ...] = ()  # suggested headings, in order
    # Sections that list names, such as skills. Every item must be in the source.
    listed_sections: tuple[str, ...] = ()
    # Sections that restate the request. Facts from the request are allowed here only.
    request_sections: tuple[str, ...] = ()
    # The request lists things the writer would have to provide, so each one is a possible false promise.
    promises: bool = False
    # Entries are real roles or past projects, so their headings must match the source.
    # Otherwise a heading is only a topic, such as "Phone use".
    named_entries: bool = True
    keep_structure: bool = False  # the result is the same document, reworded
    copy_header: bool = False  # copy the name and contact lines without the model
    min_request_words: int = 30  # shorter requests are probably a mistake


PROPOSAL = DocumentType(
    key="proposal",
    name="Proposal",
    source_label="company profile",
    request_label="request for proposals",
    result_label="proposal",
    instructions=(
        "Write a proposal that answers the client's request using only what the company profile "
        "shows. Lead with the most relevant work. Put past projects in entries. In 'Your needs', "
        "restate what the client asked for and nothing about the company. In 'Points to discuss', "
        "say plainly which requirements the profile does not show."
    ),
    sections=("Summary", "Your needs", "Our approach", "Relevant work", "Points to discuss"),
    listed_sections=("Certifications", "Technologies"),
    request_sections=("Your needs", "Points to discuss"),
    promises=True,
)

SUMMARY = DocumentType(
    key="summary",
    name="Report summary",
    source_label="report",
    request_label="instructions",
    result_label="summary",
    instructions=(
        "Summarize the report for the audience in the instructions. Start with what they need to "
        "know or decide. Use plain words, explain technical terms, and keep every figure exactly "
        "as the report gives it. Do not calculate new figures."
    ),
    sections=("In short", "What happened", "What we need from you"),
    named_entries=False,
    min_request_words=5,
)

PRODUCT = DocumentType(
    key="product",
    name="Product overview",
    source_label="product details",
    request_label="customer's needs",
    result_label="product overview",
    instructions=(
        "Write a short product overview for this customer. Explain how the features in the "
        "product details meet their needs, most important first. In 'What you asked for', restate "
        "their needs. In 'Not included', list the needs the product details do not cover."
    ),
    sections=("Overview", "What you asked for", "How it helps", "Not included"),
    request_sections=("What you asked for", "Not included"),
    promises=True,
    named_entries=False,
    min_request_words=10,
)

RESUME = DocumentType(
    key="resume",
    name="Resume",
    source_label="resume",
    request_label="job posting",
    result_label="resume",
    instructions=(
        "Rewrite the resume for this job. Use the posting's words where they are true. Keep the "
        "same section order, every role and project, and about the same number of bullets. Put each "
        "role in an entry whose lines are the original title, employer and dates. Put each skill in "
        "its own bullet under 'Skills'. Leave out the name and contact details; they are added "
        "back afterwards."
    ),
    sections=("Professional Summary", "Skills", "Experience", "Projects", "Education"),
    listed_sections=("Skills",),
    keep_structure=True,
    copy_header=True,
)

OTHER = DocumentType(
    key="other",
    name="Something else",
    source_label="document",
    request_label="instructions",
    result_label="new version",
    instructions="Rewrite the document to follow the instructions, using only facts it contains.",
    min_request_words=5,
)

DOCUMENT_TYPES = {t.key: t for t in (PROPOSAL, SUMMARY, PRODUCT, RESUME, OTHER)}


def get_document_type(key: str) -> DocumentType:
    try:
        return DOCUMENT_TYPES[key]
    except KeyError:
        raise ValueError(
            f"Unknown document type '{key}'. Use one of: {', '.join(DOCUMENT_TYPES)}"
        ) from None
