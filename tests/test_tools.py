import httpx
import pytest

from doc_agent import tools
from doc_agent.doctypes import RESUME, SUMMARY
from doc_agent.errors import RequestError
from doc_agent.tools import ResearchSources, build_research_tools, is_url, text_from_html

LONG = "Design and run backend services in Python with a friendly team. " * 6


def test_a_pasted_file_path_is_never_opened(tmp_path, resume_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP SECRET " * 40)
    with pytest.raises(RequestError):
        ResearchSources(str(resume_path), str(secret), RESUME).request_text


def test_the_model_cannot_choose_a_path_or_url(resume_path, job_text):
    built = build_research_tools(ResearchSources(str(resume_path), job_text, RESUME))
    assert {tool.name: sorted(tool.args) for tool in built} == {
        "read_source": [],
        "read_request": [],
        "evidence_check": ["claim"],
    }


@pytest.mark.parametrize(
    "url",
    ["http://127.0.0.1:8000/x", "http://169.254.169.254/latest/meta-data", "http://10.0.0.5", "http://[::1]/"],
)
def test_private_addresses_are_refused(url):
    with pytest.raises(RequestError, match="private address"):
        tools.fetch_request(url)


def _serve(monkeypatch, handler):
    real = httpx.Client
    monkeypatch.setattr(
        tools.httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(handler), **kw)
    )
    monkeypatch.setattr(
        tools.socket,
        "getaddrinfo",
        lambda host, port: [(0, 0, 0, "", ("127.0.0.1" if host == "internal.test" else "93.184.216.34", 0))],
    )


def test_redirect_to_a_private_address_is_refused(monkeypatch):
    _serve(monkeypatch, lambda r: httpx.Response(302, headers={"location": "http://internal.test/"}))
    with pytest.raises(RequestError, match="private address"):
        tools.fetch_request("https://jobs.example.com/1")


def test_a_failed_link_stops_the_run(monkeypatch):
    _serve(monkeypatch, lambda r: httpx.Response(403))
    with pytest.raises(RequestError, match="HTTP 403"):
        tools.fetch_request("https://jobs.example.com/1")


def test_an_empty_javascript_page_is_reported(monkeypatch):
    _serve(monkeypatch, lambda r: httpx.Response(200, text="<div id=root></div><script>app()</script>"))
    with pytest.raises(RequestError, match="no readable text"):
        tools.fetch_request("https://jobs.example.com/1")


def test_a_normal_posting_is_read(monkeypatch):
    _serve(monkeypatch, lambda r: httpx.Response(200, text=f"<h1>Engineer</h1><p>{LONG}</p>"))
    assert tools.fetch_request("https://jobs.example.com/1").startswith("Engineer\n")


def test_structured_job_data_is_preferred():
    page = (
        '<script type="application/ld+json">{"@graph":[{"@type":"JobPosting","title":"SWE",'
        '"hiringOrganization":{"name":"Acme"},"description":"&lt;p&gt;Build APIs &amp;amp; tools&lt;/p&gt;"}]}'
        "</script><nav>Cookie settings</nav>"
    )
    assert text_from_html(page) == "SWE\nAcme\nBuild APIs & tools"


def test_is_url():
    assert is_url(" https://example.com/jobs/1 ")
    assert not is_url("See https://example.com/jobs/1 for details")
    assert not is_url("C:\\Users\\me\\.env")


def test_how_short_a_request_may_be_depends_on_the_type(resume_path):
    request = "Summarize this for our executives."
    assert ResearchSources(str(resume_path), request, SUMMARY).request_text == request
    with pytest.raises(RequestError, match="too short for the job posting"):
        ResearchSources(str(resume_path), request, RESUME).request_text
