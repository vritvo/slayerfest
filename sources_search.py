#!/usr/bin/env python3
"""
Source search helper.

Given keywords, phrases, or concepts, find matching passages in sources/*.txt
with enough surrounding context that a caller (human or LLM) can extract a
verbatim quote. No AI involvement — this is a plain grep-with-context tool.

Used by the UndergradResearchAssistantBot to "look up" passages the professor
bot "remembers" from having read the sources long ago, without loading the
entire sources (some >1 MB) into the LLM context.
"""

import json
import re
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional

import click
from rich.console import Console

console = Console()

SOURCES_DIR = Path(__file__).parent / "sources"
DEFAULT_CONTEXT_CHARS = 600


@dataclass
class Hit:
    source: str
    term: str
    char_start: int
    passage: str


def _load_sources(sources_dir: Path = SOURCES_DIR) -> dict[str, str]:
    """Load all non-empty .txt files under sources_dir as {filename: content}."""
    out: dict[str, str] = {}
    for path in sorted(sources_dir.glob("*.txt")):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if not text.strip():
            continue
        out[path.name] = text
    return out


def _expand_to_boundary(text: str, start: int, end: int) -> tuple[int, int]:
    """Expand [start, end] outward to the nearest sentence/paragraph boundaries.

    Grows left until hitting a paragraph break or sentence terminator followed
    by whitespace, and similarly to the right. Falls back to the raw window if
    no boundary is found within a reasonable distance.
    """
    max_extra = 300

    left = start
    left_limit = max(0, start - max_extra)
    while left > left_limit:
        ch = text[left - 1]
        if ch == "\n" and left - 2 >= 0 and text[left - 2] == "\n":
            break
        if ch in ".!?" and left < len(text) and text[left].isspace():
            break
        left -= 1

    right = end
    right_limit = min(len(text), end + max_extra)
    while right < right_limit:
        ch = text[right]
        if ch == "\n" and right + 1 < len(text) and text[right + 1] == "\n":
            break
        if ch in ".!?" and right + 1 < len(text) and text[right + 1].isspace():
            right += 1
            break
        right += 1

    return max(0, left), min(len(text), right)


def _dedupe_overlapping(hits: List[Hit]) -> List[Hit]:
    """Merge hits from the same source whose passages overlap."""
    by_source: dict[str, list[Hit]] = {}
    for h in hits:
        by_source.setdefault(h.source, []).append(h)

    merged: list[Hit] = []
    for source, source_hits in by_source.items():
        source_hits.sort(key=lambda h: h.char_start)
        current: Optional[Hit] = None
        for h in source_hits:
            if current is None:
                current = h
                continue
            current_end = current.char_start + len(current.passage)
            if h.char_start <= current_end:
                new_end = max(current_end, h.char_start + len(h.passage))
                combined_terms = current.term
                if h.term not in current.term.split(", "):
                    combined_terms = f"{current.term}, {h.term}"
                # Keep the earlier start; recompute passage span from the
                # underlying content so overlapping windows aren't
                # concatenated with duplication.
                current = Hit(
                    source=current.source,
                    term=combined_terms,
                    char_start=current.char_start,
                    passage=current.passage
                    + h.passage[current_end - h.char_start:]
                    if current_end - h.char_start < len(h.passage)
                    else current.passage,
                )
                # Update the passage length to match new_end
                current_len = new_end - current.char_start
                if len(current.passage) != current_len:
                    current = Hit(
                        source=current.source,
                        term=current.term,
                        char_start=current.char_start,
                        passage=current.passage[:current_len],
                    )
            else:
                merged.append(current)
                current = h
        if current is not None:
            merged.append(current)
    return merged


def search(
    terms: List[str],
    context_chars: int = DEFAULT_CONTEXT_CHARS,
    max_hits_per_term_per_source: int = 3,
    sources_dir: Path = SOURCES_DIR,
) -> List[Hit]:
    """Find passages in sources/ that contain any of the given terms.

    Matching is case-insensitive. Each hit includes a context window centered
    on the match, extended to nearby sentence/paragraph boundaries.
    """
    sources = _load_sources(sources_dir)
    hits: list[Hit] = []

    for term in terms:
        if not term or not term.strip():
            continue
        pattern = re.compile(re.escape(term), re.IGNORECASE)
        for source_name, content in sources.items():
            matches = list(pattern.finditer(content))
            for match in matches[:max_hits_per_term_per_source]:
                mid = (match.start() + match.end()) // 2
                window_start = max(0, mid - context_chars // 2)
                window_end = min(len(content), mid + context_chars // 2)
                start, end = _expand_to_boundary(content, window_start, window_end)
                passage = content[start:end].strip()
                if not passage:
                    continue
                hits.append(
                    Hit(
                        source=source_name,
                        term=term,
                        char_start=start,
                        passage=passage,
                    )
                )

    return _dedupe_overlapping(hits)


@click.command()
@click.option(
    "--terms",
    "-t",
    multiple=True,
    required=True,
    help="Search term (repeat for multiple). Case-insensitive.",
)
@click.option(
    "--context",
    default=DEFAULT_CONTEXT_CHARS,
    help=f"Context characters around each match (default: {DEFAULT_CONTEXT_CHARS}).",
)
@click.option(
    "--json-output",
    is_flag=True,
    help="Emit JSON (for programmatic consumers). Default is human-readable.",
)
@click.option(
    "--max-per-source",
    default=3,
    help="Max hits per term per source file (default: 3).",
)
def cli(terms: tuple[str, ...], context: int, json_output: bool, max_per_source: int):
    """Grep sources/*.txt for terms and return passages with context."""
    hits = search(list(terms), context_chars=context, max_hits_per_term_per_source=max_per_source)

    if json_output:
        click.echo(json.dumps([asdict(h) for h in hits], indent=2, ensure_ascii=False))
        return

    if not hits:
        console.print("[yellow]No matches found.[/yellow]")
        sys.exit(1)

    for i, h in enumerate(hits, start=1):
        console.print(f"[bold cyan]#{i} {h.source}[/bold cyan] [dim](term: {h.term}, @{h.char_start})[/dim]")
        console.print(h.passage)
        console.print()


if __name__ == "__main__":
    cli()
