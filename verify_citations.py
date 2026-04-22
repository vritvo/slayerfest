#!/usr/bin/env python3
"""
Citation verifier.

Grepping-only (no AI involvement). Given a paper markdown file, extract every
verbatim quote the UndergradResearchAssistantBot inserted and confirm it
appears character-for-character (modulo whitespace normalization) in at least
one sources/*.txt file. Any quote that cannot be located is flagged as a
hallucinated citation and causes a non-zero exit.

Scope of extracted quotes:
- Any double-quoted span (ASCII `"..."` or curly "...") of length >= 20
  characters that appears inside the ## Citations section of the paper.
- Any double-quoted span of length >= 20 characters in the paper body that is
  immediately followed by a Chicago author-date citation `(Author Year)`.

Short quotes are ignored to avoid false positives from Buffy dialogue that
happens to use a philosopher's last name.
"""

import json
import re
import sys
from pathlib import Path
from typing import List, Optional

import click
from rich.console import Console

console = Console()

SOURCES_DIR = Path(__file__).parent / "sources"
MIN_QUOTE_CHARS = 20


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _load_sources() -> dict[str, str]:
    out: dict[str, str] = {}
    for path in sorted(SOURCES_DIR.glob("*.txt")):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if not text.strip():
            continue
        out[path.name] = _normalize_ws(text)
    return out


def _strip_yaml_frontmatter(text: str) -> str:
    if text.startswith("---\n"):
        match = re.match(r"^---\n.*?\n---\n", text, flags=re.DOTALL)
        if match:
            return text[match.end():]
    return text


def _split_citations_section(text: str) -> tuple[str, str]:
    """Return (body_before, citations_text). citations_text is empty if no
    ## Citations section is present."""
    match = re.search(r"(^|\n)##\s+Citations\b", text)
    if not match:
        return text, ""
    split_idx = match.start()
    return text[:split_idx], text[split_idx:]


_QUOTE_PATTERNS = [
    re.compile(r'"([^"\n]{%d,}?)"' % MIN_QUOTE_CHARS, flags=re.DOTALL),
    re.compile(r'“([^”\n]{%d,}?)”' % MIN_QUOTE_CHARS, flags=re.DOTALL),
]

_CITATION_AFTER = re.compile(r'\s*\((?:[A-Z][A-Za-z\-]+)\s+\d{3,4}\)')


def _extract_quotes(body: str, citations: str) -> List[dict]:
    """Return [{quote, scope}] dedup'd preserving first occurrence."""
    seen: set[str] = set()
    out: List[dict] = []

    # Every long quote inside the citations block
    for pat in _QUOTE_PATTERNS:
        for m in pat.finditer(citations):
            q = m.group(1).strip()
            if len(q) < MIN_QUOTE_CHARS:
                continue
            if q in seen:
                continue
            seen.add(q)
            out.append({"quote": q, "scope": "citations_section"})

    # Long quotes in the body that are followed by a (Author Year) citation
    for pat in _QUOTE_PATTERNS:
        for m in pat.finditer(body):
            q = m.group(1).strip()
            if len(q) < MIN_QUOTE_CHARS:
                continue
            tail = body[m.end(): m.end() + 40]
            if not _CITATION_AFTER.match(tail):
                continue
            if q in seen:
                continue
            seen.add(q)
            out.append({"quote": q, "scope": "inline"})

    return out


def _find_in_sources(quote: str, sources: dict[str, str]) -> Optional[str]:
    needle = _normalize_ws(quote)
    if not needle:
        return None
    for name, content in sources.items():
        if needle in content:
            return name
    return None


def verify_paper(paper_path: Path) -> dict:
    text = paper_path.read_text(encoding="utf-8")
    text = _strip_yaml_frontmatter(text)
    body, citations = _split_citations_section(text)
    quotes = _extract_quotes(body, citations)
    sources = _load_sources()

    results = []
    for q in quotes:
        match = _find_in_sources(q["quote"], sources)
        results.append({
            "quote": q["quote"],
            "scope": q["scope"],
            "source": match,
            "ok": match is not None,
        })

    return {
        "paper": str(paper_path),
        "total": len(results),
        "passed": sum(1 for r in results if r["ok"]),
        "failed": sum(1 for r in results if not r["ok"]),
        "results": results,
    }


def _print_report(report: dict) -> None:
    console.print(f"\n[bold]{report['paper']}[/bold]")
    if report["total"] == 0:
        console.print("  [dim]No citations found to verify[/dim]")
        return
    for r in report["results"]:
        preview = r["quote"][:100] + ("…" if len(r["quote"]) > 100 else "")
        if r["ok"]:
            console.print(f"  [green]✓[/green] ({r['source']}) [dim]{preview}[/dim]")
        else:
            console.print(f"  [red]✗ HALLUCINATED[/red] [dim]({r['scope']})[/dim] {preview}")
    console.print(f"  [bold]{report['passed']}/{report['total']} verified[/bold]")


@click.command()
@click.argument("paths", nargs=-1, required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--json-output", is_flag=True, help="Emit JSON instead of human-readable report.")
def cli(paths: tuple[Path, ...], json_output: bool):
    """Verify citations in one or more paper markdown files (or folders).

    Exits non-zero if any citation cannot be located verbatim in sources/.
    """
    paper_files: List[Path] = []
    for p in paths:
        if p.is_dir():
            paper_files.extend(sorted(p.rglob("paper*.md")))
        else:
            paper_files.append(p)

    paper_files = [p for p in paper_files if not p.name.endswith("_for_pdf.md")]

    if not paper_files:
        console.print("[yellow]No paper*.md files found[/yellow]")
        sys.exit(1)

    reports = [verify_paper(p) for p in paper_files]

    if json_output:
        click.echo(json.dumps(reports, indent=2, ensure_ascii=False))
    else:
        for r in reports:
            _print_report(r)
        total = sum(r["total"] for r in reports)
        passed = sum(r["passed"] for r in reports)
        failed = sum(r["failed"] for r in reports)
        console.print(f"\n[bold]Summary: {passed}/{total} verified, {failed} failed[/bold]")

    if any(r["failed"] for r in reports):
        sys.exit(1)


if __name__ == "__main__":
    cli()
