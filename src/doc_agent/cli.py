from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel

from doc_agent.doctypes import DOCUMENT_TYPES, get_document_type
from doc_agent.errors import RequestError
from doc_agent.graph import run_agent
from doc_agent.parsers import extract_text

app = typer.Typer(add_completion=False, help="Adapt a document to a request without inventing facts.")
console = Console()


@app.command()
def adapt(
    source: Path = typer.Argument(..., exists=True, dir_okay=False, help="Your document (.pdf, .docx, .txt, .md)"),
    doc_type: str = typer.Option("other", "--type", "-t", help=f"One of: {', '.join(DOCUMENT_TYPES)}"),
    request: Optional[Path] = typer.Option(
        None, "--request", "-r", exists=True, dir_okay=False, help="File with what it has to fit"
    ),
    request_url: Optional[str] = typer.Option(None, "--request-url", help="Link to what it has to fit"),
    request_text: Optional[str] = typer.Option(None, "--request-text", help="What it has to fit, as text"),
    output: Path = typer.Option(Path("output"), "--output", "-o", help="Folder for the PDF, Word and text files"),
    show: bool = typer.Option(True, "--show/--no-show", help="Print what the agent found and changed"),
) -> None:
    """Write a version of SOURCE that fits the request."""
    if doc_type not in DOCUMENT_TYPES:
        raise typer.BadParameter(f"Use one of: {', '.join(DOCUMENT_TYPES)}", param_hint="--type")
    if sum(bool(value) for value in (request, request_url, request_text)) != 1:
        raise typer.BadParameter("Give exactly one of --request, --request-url or --request-text")

    try:
        wanted = extract_text(request) if request else request_url or request_text or ""
        with console.status("[bold]Working..."):
            result = run_agent(str(source), wanted, doc_type, str(output))
    except RequestError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc

    if show:
        _print_summary(result)
    console.print(Panel.fit("\n".join(result["output_files"].values()), title="Done", border_style="green"))


def _print_summary(result: dict) -> None:
    def panel(text: str, title: str, color: str) -> None:
        console.print(Panel(text.replace("[", r"\["), title=title, border_style=color))

    gaps, coverage = result["gap_analysis"], result["coverage"]
    if result["evidence_notes"]:
        panel(result["evidence_notes"], "Evidence", "blue")
    panel(
        f"Match: {gaps.match_score}/100\nCovered: {', '.join(gaps.matched) or '—'}\n"
        f"Missing: {', '.join(gaps.missing) or '—'}\nPlan: {gaps.strategy}",
        "Gaps",
        "cyan",
    )
    panel("\n".join(f"- {change}" for change in result["draft"].changes_made) or "—", "Changes", "magenta")
    if result["unresolved_issues"]:
        panel("\n".join(f"- {issue}" for issue in result["unresolved_issues"]), "Check these before you use it", "red")
    else:
        console.print("[bold green]No invented claims found.[/bold green] Read it through before you use it.")
    if get_document_type(result["doc_type"]).keep_structure:
        console.print(f"Words from the request found: {coverage['before']} → {coverage['after']} of {coverage['total']}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
