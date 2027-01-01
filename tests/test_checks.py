import pytest
from conftest import make_resume, skills

from doc_agent.doctypes import PROPOSAL, RESUME, SUMMARY
from doc_agent.guardrails import find_unsupported_claims, request_coverage
from doc_agent.header import extract_header
from doc_agent.models import Draft, Entry, RequestAnalysis, Section
from doc_agent.tools import check_evidence


def test_truthful_rewrite_passes(resume_text, job):
    assert find_unsupported_claims(resume_text, make_resume(), RESUME, job) == []


def _summary(text):
    return {"summary": Section(heading="Professional Summary", paragraphs=[text])}


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        (_summary("Engineer with 9 years of experience."), "number 9"),
        ({"skills": skills("Python", "Kubernetes")}, "Kubernetes"),
        ({"skills": skills("Cloud: AWS, Terraform")}, "Terraform"),
        (_summary("Runs Kubernetes in production."), "comes from the job posting"),
        (_summary("Engineer who led teams at Google."), "name “Google”"),
        (
            {"experience": Section(heading="Experience", entries=[Entry(lines=["Staff Engineer — Google, NYC"])])},
            "does not match anything",
        ),
        ({"projects": Section(heading="Projects", bullets=["Expense tracker with 5,000 users"])}, "number 5,000"),
    ],
)
def test_inventions_are_caught(resume_text, job, changes, expected):
    issues = find_unsupported_claims(resume_text, make_resume(**changes), RESUME, job)
    assert any(expected in issue for issue in issues), issues


PROFILE = "We build booking software. All data is stored in Canada. We have served 5 clinics."
WANTED = RequestAnalysis(
    title="Booking", organization="Maple Ridge", must_have=["ISO 27001 certification"], summary="Booking."
)


def _proposal_issues(heading, text):
    draft = Draft(title="Booking", sections=[Section(heading=heading, paragraphs=[text])])
    request_text = "Maple Ridge has 12 clinics and needs ISO 27001 certification."
    return find_unsupported_claims(PROFILE, draft, PROPOSAL, WANTED, request_text)


def test_facts_from_the_request_are_allowed_only_where_it_is_restated():
    assert _proposal_issues("Your needs", "You have 12 clinics and need ISO 27001.") == []
    assert _proposal_issues("Our approach", "We have served 12 clinics.")
    assert _proposal_issues("Our approach", "We hold ISO 27001 certification.")


def test_outside_facts_are_refused_even_where_the_request_is_restated():
    assert _proposal_issues("Your needs", "You have 40 clinics in Ontario.") == [
        "Your needs: the number 40 is not in the company profile.",
        "Your needs: the name “Ontario” is not in the company profile.",
    ]


def test_the_client_may_be_named_anywhere():
    assert _proposal_issues("Our approach", "We would build booking software for Maple Ridge.") == []


def test_a_client_name_the_model_made_up_is_not_trusted():
    draft = Draft(title="T", sections=[Section(heading="Summary", paragraphs=["Software for Acme."])])
    wanted = RequestAnalysis(title="Booking", organization="Acme", summary="Booking.")
    assert find_unsupported_claims(PROFILE, draft, PROPOSAL, wanted, "We need booking software.")


def test_numbers_are_reported_as_written():
    assert any("number 27001 " in issue for issue in _proposal_issues("Our approach", "We hold ISO 27001."))


@pytest.mark.parametrize(("request_text", "too_long"), [("Under 5 words.", True), ("Keep it short.", False)])
def test_a_word_limit_counts_only_if_the_request_gives_it(request_text, too_long):
    draft = Draft(title="T", sections=[Section(heading="In short", paragraphs=["we build booking software for clinics"])])
    wanted = RequestAnalysis(title="Summary", max_words=5, summary="Short.")
    issues = find_unsupported_claims(PROFILE, draft, SUMMARY, wanted, request_text)
    assert issues == (["It has 6 words. The limit is 5."] if too_long else [])


def test_java_is_not_supported_by_javascript():
    assert check_evidence("Java", "Built apps in JavaScript")["status"] == "unsupported"


def test_generic_words_do_not_support_a_missing_skill(resume_text):
    assert check_evidence("Kubernetes production experience", resume_text)["status"] == "unsupported"


@pytest.mark.parametrize(
    ("claim", "resume"),
    [
        ("Docker", "Shipped with Docker."),
        ("R", "Languages: R, Python"),
        ("C++", "Wrote C++ and C#."),
        ("CI/CD", "GitHub Actions CI/CD"),
        ("RESTful APIs", "Designed REST API endpoints"),
        ("Postgres", "Tuned PostgreSQL queries"),
        ("Node.js", "Built Node.js servers"),
    ],
)
def test_evidence_check_finds_real_skills(claim, resume):
    assert check_evidence(claim, resume)["status"] == "supported"


def test_coverage_counts_each_term_once(resume_text, job):
    covered, total = request_coverage(job, resume_text)
    assert total == 8
    assert covered == 6  # everything except Kubernetes and observability


def test_header_keeps_name_and_contact_line(resume_text):
    assert extract_header(resume_text) == [
        "Jordan Lee",
        "jordan.lee@email.com | (555) 010-4422 | LinkedIn: linkedin.com/in/jordanlee",
    ]


def test_header_from_pdf_style_lines_stops_at_the_summary():
    text = (
        "Sam Rivera\nBackend Developer\nToronto, ON\nsam@example.com\n416-555-0100\n"
        "Engineer who builds reliable services, with experience in payments and search.\n"
        "SKILLS\nPython\n"
    )
    assert extract_header(text) == [
        "Sam Rivera", "Backend Developer", "Toronto, ON", "sam@example.com", "416-555-0100",
    ]


def test_header_without_contact_details_is_just_the_name():
    assert extract_header("Sam Rivera\nEXPERIENCE\nShop") == ["Sam Rivera"]


def test_repeated_lines_are_dropped_from_a_section():
    section = Section(
        heading="In short",
        paragraphs=["It was down for 27 minutes."],
        entries=[
            Entry(lines=["It was down"], bullets=["It was down for 27 minutes"]),
            Entry(lines=["Lakeview, 2023"], bullets=["Trained 32 staff"]),
            Entry(lines=["Cedar Street, 2021"]),
        ],
        bullets=["it was down for 27 minutes", "No data was lost"],
    )
    cleaned = section.without_repeats()
    assert cleaned.texts() == ["It was down for 27 minutes.", "Trained 32 staff", "No data was lost"]
    assert [entry.lines for entry in cleaned.entries] == [["Lakeview, 2023"], ["Cedar Street, 2021"]]
