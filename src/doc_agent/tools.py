"""Research tools.

The tools are built per run and bound to the user's own document and request. The
model chooses when to call them, but it cannot choose a file path or a URL, so a
malicious request cannot make it read other files or reach other hosts.
"""

from __future__ import annotations

import html
import ipaddress
import json
import re
import socket
from functools import cached_property
from urllib.parse import urljoin, urlparse

import httpx
from langchain_core.tools import BaseTool, tool

from doc_agent.doctypes import DocumentType
from doc_agent.errors import RequestError
from doc_agent.parsers import extract_text
from doc_agent.textmatch import match_terms, specific, stems

_USER_AGENT = "document-adaptation-agent/0.3"
_MAX_REDIRECTS = 5
_MAX_DOWNLOAD_BYTES = 3_000_000
_MAX_REQUEST_CHARS = 20_000
_MIN_PAGE_WORDS = 30
_PASTE_HINT = "Paste the text instead."


def is_url(value: str) -> bool:
    value = value.strip()
    parsed = urlparse(value)
    return (
        len(value.split()) == 1
        and parsed.scheme.lower() in {"http", "https"}
        and bool(parsed.netloc)
    )


class ResearchSources:
    """The one document and one request that a run is allowed to read."""

    def __init__(self, source_path: str, request: str, doc_type: DocumentType) -> None:
        self.source_path = source_path
        self.request = request.strip()
        self.doc_type = doc_type

    @cached_property
    def source_text(self) -> str:
        return extract_text(self.source_path)

    @cached_property
    def request_text(self) -> str:
        if is_url(self.request):
            return fetch_request(self.request)
        if len(self.request.split()) < self.doc_type.min_request_words:
            raise RequestError(
                f"That's too short for the {self.doc_type.request_label}. "
                "Paste the full text or a link to it."
            )
        return self.request[:_MAX_REQUEST_CHARS]


def build_research_tools(sources: ResearchSources) -> list[BaseTool]:
    @tool
    def read_source() -> str:
        """Read the source document and return it as plain text."""
        return sources.source_text

    @tool
    def read_request() -> str:
        """Read what the new document has to fit and return it as plain text."""
        return sources.request_text

    @tool
    def evidence_check(claim: str) -> str:
        """Check whether one requirement is backed up by wording in the source document."""
        return json.dumps(check_evidence(claim, sources.source_text))

    return [read_source, read_request, evidence_check]


def check_evidence(claim: str, source_text: str) -> dict:
    """Word-overlap check (not another LLM): supported, partial, or unsupported."""
    matched, coverage = match_terms(specific(claim) or claim, stems(source_text))
    if coverage >= 0.6:
        status = "supported"
    elif coverage >= 0.3:
        status = "partial"
    else:
        status = "unsupported"
    return {
        "claim": claim,
        "status": status,
        "matched_terms": matched[:20],
        "coverage": round(coverage, 3),
        "note": "Word overlap only. It does not prove the claim.",
    }


def fetch_request(url: str) -> str:
    """Download a public page and return its text."""
    try:
        page = _download(url)
    except httpx.HTTPStatusError as exc:
        raise RequestError(
            f"That site refused the request (HTTP {exc.response.status_code}). {_PASTE_HINT}"
        ) from exc
    except (httpx.HTTPError, httpx.InvalidURL, OSError) as exc:
        raise RequestError(f"I couldn't open that link. {_PASTE_HINT}") from exc

    text = text_from_html(page)
    if len(text.split()) < _MIN_PAGE_WORDS:
        raise RequestError(
            f"That page has no readable text, often because it needs JavaScript "
            f"or a login. {_PASTE_HINT}"
        )
    return text[:_MAX_REQUEST_CHARS]


def _download(url: str) -> str:
    with httpx.Client(timeout=20.0, headers={"User-Agent": _USER_AGENT}) as client:
        for _ in range(_MAX_REDIRECTS + 1):
            _require_public_host(url)
            with client.stream("GET", url) as response:
                if response.is_redirect:
                    url = urljoin(url, response.headers["location"])
                    continue
                response.raise_for_status()
                body = bytearray()
                for chunk in response.iter_bytes():
                    body.extend(chunk)
                    if len(body) > _MAX_DOWNLOAD_BYTES:
                        raise RequestError(f"That page is too large. {_PASTE_HINT}")
                return body.decode(response.encoding or "utf-8", errors="replace")
    raise RequestError(f"That link redirects too many times. {_PASTE_HINT}")


def _require_public_host(url: str) -> None:
    """Refuse links to this machine or a private network, including after a redirect."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise RequestError(f"That isn't a web link I can open. {_PASTE_HINT}")
    addresses = {info[4][0] for info in socket.getaddrinfo(parsed.hostname, None)}
    if not all(ipaddress.ip_address(a.split("%")[0]).is_global for a in addresses):
        raise RequestError(f"That link points to a private address. {_PASTE_HINT}")


def text_from_html(page: str) -> str:
    """Prefer a job posting's structured data, then fall back to visible text."""
    return _structured_posting(page) or _visible_text(page)


def _structured_posting(page: str) -> str:
    blocks = re.findall(
        r"(?is)<script[^>]*application/ld\+json[^>]*>(.*?)</script>", page
    )
    for block in blocks:
        try:
            data = json.loads(block, strict=False)
        except json.JSONDecodeError:
            continue
        items = data if isinstance(data, list) else data.get("@graph", [data]) if isinstance(data, dict) else []
        for item in items:
            if not isinstance(item, dict) or "JobPosting" not in str(item.get("@type")):
                continue
            company = item.get("hiringOrganization")
            company = company.get("name") if isinstance(company, dict) else company
            description = _visible_text(html.unescape(str(item.get("description") or "")))
            if description:
                heading = [str(part) for part in (item.get("title"), company) if part]
                return "\n".join([*heading, description])
    return ""


def _visible_text(page: str) -> str:
    text = re.sub(r"(?is)<(script|style|noscript|template)\b[^>]*>.*?</\1>", " ", page)
    text = re.sub(r"(?s)<!--.*?-->", " ", text)
    text = re.sub(r"(?i)<li\b[^>]*>", "\n- ", text)
    text = re.sub(r"(?i)<br\s*/?>|</?(p|div|h[1-6]|ul|ol|tr|section)\b[^>]*>", "\n", text)
    text = html.unescape(re.sub(r"(?s)<[^>]+>", " ", text))
    lines = (re.sub(r"\s+", " ", line).strip() for line in text.splitlines())
    return "\n".join(line for line in lines if line and line != "-")
