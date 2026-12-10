"""
Step 2a: document parsing and chunking.

Reads every .md / .txt / .pdf file in the compliance document folder and splits
it into `DocumentChunk` objects that carry enough location info to cite later:
file name, chunk id, Markdown section path or PDF page, and character offsets.

Key invariant (relied on by the Step 4 faithfulness check):
    for Markdown/TXT chunks:  original_file_text[char_start:char_end] == chunk.text
    for PDF chunks:           offsets are relative to that page's extracted text

CLI:
    python -m src.ingest                  # parse docs, write data/index/chunks.jsonl, print stats
    python -m src.ingest --show           # also print every chunk (id, section, preview)
    python -m src.ingest --max-chars 800  # smaller chunks
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

from src.schemas import DocumentChunk

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOCS_DIR = ROOT / "data" / "compliance_docs"
DEFAULT_OUT = ROOT / "data" / "index" / "chunks.jsonl"
DEFAULT_MAX_CHARS = 1200
DEFAULT_MIN_CHARS = 400  # chunks shorter than this are merged with their neighbour (see _chunks_from_spans)
SUPPORTED_SUFFIXES = {".md", ".txt", ".pdf"}

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_PARAGRAPH_RE = re.compile(r"\S.*?(?=\n\s*\n|\Z)", re.DOTALL)

Span = tuple[int, int]  # (start, end) character offsets into a text


# --------------------------------------------------------------------------- #
# Span helpers (all work on offsets so chunk.text is always an exact slice)
# --------------------------------------------------------------------------- #
def _strip_span(text: str, start: int, end: int) -> Span:
    """Shrink (start, end) so the slice has no leading/trailing whitespace."""
    segment = text[start:end]
    left = len(segment) - len(segment.lstrip())
    right = len(segment) - len(segment.rstrip())
    return start + left, end - right


def _split_span(text: str, start: int, end: int, max_chars: int) -> list[Span]:
    """
    Split a span on blank lines into pieces of at most `max_chars` characters.
    A single paragraph longer than `max_chars` is kept whole (we never cut
    mid-paragraph, so quoted excerpts stay meaningful).
    """
    if end - start <= max_chars:
        return [(start, end)]
    paragraphs = [(start + m.start(), start + m.end()) for m in _PARAGRAPH_RE.finditer(text[start:end])]
    if not paragraphs:
        return [(start, end)]
    pieces: list[Span] = []
    cur_start, cur_end = paragraphs[0]
    for p_start, p_end in paragraphs[1:]:
        if p_end - cur_start <= max_chars:
            cur_end = p_end  # greedily merge paragraphs while they fit
        else:
            pieces.append((cur_start, cur_end))
            cur_start, cur_end = p_start, p_end
    pieces.append((cur_start, cur_end))
    return pieces


def _markdown_sections(text: str) -> list[tuple[int, int, str | None]]:
    """
    Split Markdown into sections at every heading.
    Returns (start, end, section_path) where section_path looks like
    "Master Services Agreement > 3. Fees". The heading line is part of its section.
    Text before the first heading gets section_path=None.
    """
    sections: list[tuple[int, int, str | None]] = []
    stack: list[tuple[int, str]] = []  # (heading level, title)
    cur_start, cur_path = 0, None
    in_fence, pos = False, 0

    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence  # ignore '#' lines inside code fences
        match = None if in_fence else _HEADING_RE.match(line.rstrip("\r\n"))
        if match:
            sections.append((cur_start, pos, cur_path))
            level, title = len(match.group(1)), match.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            cur_start, cur_path = pos, " > ".join(t for _, t in stack)
        pos += len(line)
    sections.append((cur_start, len(text), cur_path))
    return sections


# --------------------------------------------------------------------------- #
# Per-format parsers
# --------------------------------------------------------------------------- #
def _chunks_from_spans(
    doc_id: str,
    file_name: str,
    text: str,
    spans: list[tuple[int, int, str | None]],
    page: int | None,
    start_index: int,
    max_chars: int,
    min_chars: int = 0,
) -> list[DocumentChunk]:
    """
    Turn section spans into chunks. Sections shorter than `min_chars` (a bare title, a one-line "## 1. Parties")
    carry almost no evidence and would waste retrieval slots, so they are merged with the following section as
    long as the result stays within `max_chars`. A trailing short piece is folded into the previous chunk.
    A merged chunk keeps the first section's path plus a "(+N more sections)" note; its text still contains every
    heading, and the exact-slice invariant (text == file[start:end]) is preserved.
    """
    pieces: list[list] = []  # [start, end, section, extra_sections]
    for sec_start, sec_end, section in spans:
        for start, end in _split_span(text, sec_start, sec_end, max_chars):
            start, end = _strip_span(text, start, end)
            if end > start:
                pieces.append([start, end, section, 0])

    merged: list[list] = []
    for piece in pieces:
        prev = merged[-1] if merged else None
        if prev and prev[1] - prev[0] < min_chars and piece[1] - prev[0] <= max_chars:
            prev[3] += 1 if piece[2] != prev[2] else 0
            prev[1] = piece[1]
        else:
            merged.append(piece)
    if len(merged) > 1 and merged[-1][1] - merged[-1][0] < min_chars and merged[-1][1] - merged[-2][0] <= max_chars:
        last = merged.pop()
        merged[-1][3] += 1 if last[2] != merged[-1][2] else 0
        merged[-1][1] = last[1]

    chunks: list[DocumentChunk] = []
    for offset, (start, end, section, extra) in enumerate(merged):
        label = section if not extra or section is None else f"{section} (+{extra} more sections)"
        chunks.append(
            DocumentChunk(
                doc_id=doc_id,
                file_name=file_name,
                chunk_id=f"{doc_id}#c{start_index + offset}",
                text=text[start:end],
                page=page,
                section=label,
                char_start=start,
                char_end=end,
            )
        )
    return chunks


def parse_markdown(path: Path, max_chars: int = DEFAULT_MAX_CHARS, min_chars: int = DEFAULT_MIN_CHARS) -> list[DocumentChunk]:
    """Chunk a Markdown file by headings; every chunk keeps its heading path in `section`."""
    text = path.read_text(encoding="utf-8")
    return _chunks_from_spans(path.stem, path.name, text, _markdown_sections(text), None, 0, max_chars, min_chars)


def parse_text(path: Path, max_chars: int = DEFAULT_MAX_CHARS, min_chars: int = DEFAULT_MIN_CHARS) -> list[DocumentChunk]:
    """Chunk a plain-text file by paragraphs (plain text has no sections)."""
    text = path.read_text(encoding="utf-8")
    return _chunks_from_spans(path.stem, path.name, text, [(0, len(text), None)], None, 0, max_chars, min_chars)


def parse_pdf(path: Path, max_chars: int = DEFAULT_MAX_CHARS, min_chars: int = DEFAULT_MIN_CHARS) -> list[DocumentChunk]:
    """One or more chunks per page; `page` is 1-based. Scanned PDFs (no text layer) are not supported."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError("Reading PDFs requires pypdf: pip install pypdf") from exc

    chunks: list[DocumentChunk] = []
    for page_no, page in enumerate(PdfReader(str(path)).pages, start=1):
        page_text = page.extract_text() or ""
        if not page_text.strip():
            logger.warning("%s page %d has no extractable text (scanned?)", path.name, page_no)
            continue
        chunks.extend(
            _chunks_from_spans(
                path.stem, path.name, page_text, [(0, len(page_text), None)], page_no, len(chunks), max_chars, min_chars
            )
        )
    return chunks


_PARSERS = {".md": parse_markdown, ".txt": parse_text, ".pdf": parse_pdf}


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def build_chunks(
    docs_dir: Path = DEFAULT_DOCS_DIR, max_chars: int = DEFAULT_MAX_CHARS, min_chars: int = DEFAULT_MIN_CHARS
) -> list[DocumentChunk]:
    """Parse every supported file under `docs_dir` (sorted by name, so output is deterministic)."""
    docs_dir = Path(docs_dir)
    if not docs_dir.is_dir():
        raise FileNotFoundError(f"Documents folder not found: {docs_dir}")

    files = sorted(p for p in docs_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES)
    if not files:
        raise FileNotFoundError(f"No .md/.txt/.pdf files in {docs_dir}")

    stems = [p.stem for p in files]
    duplicates = {s for s in stems if stems.count(s) > 1}
    if duplicates:
        raise ValueError(f"doc_id collision (same file name with different extensions): {sorted(duplicates)}")

    chunks: list[DocumentChunk] = []
    for path in files:
        parsed = _PARSERS[path.suffix.lower()](path, max_chars, min_chars)
        logger.debug("%s -> %d chunks", path.name, len(parsed))
        chunks.extend(parsed)
    return chunks


def write_chunks_jsonl(chunks: list[DocumentChunk], out_path: Path) -> None:
    """Write chunks as JSON Lines (one chunk per line) for inspection or reuse."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(chunk.model_dump_json() + "\n")


def load_chunks_jsonl(path: Path) -> list[DocumentChunk]:
    """Inverse of write_chunks_jsonl."""
    with Path(path).open(encoding="utf-8") as fh:
        return [DocumentChunk.model_validate_json(line) for line in fh if line.strip()]


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    """CLI entry point: parse the documents, write the JSONL file and print chunk statistics."""
    parser = argparse.ArgumentParser(prog="python -m src.ingest", description="Parse and chunk compliance documents.")
    parser.add_argument("--docs-dir", type=Path, default=DEFAULT_DOCS_DIR, help="folder with .md/.txt/.pdf files")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="where to write chunks as JSON Lines")
    parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS, help="soft max characters per chunk")
    parser.add_argument("--min-chars", type=int, default=DEFAULT_MIN_CHARS, help="merge chunks shorter than this (0 disables)")
    parser.add_argument("--show", action="store_true", help="print every chunk")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(message)s")

    chunks = build_chunks(args.docs_dir, args.max_chars, args.min_chars)
    write_chunks_jsonl(chunks, args.out)

    n_docs = len({c.doc_id for c in chunks})
    lengths = [len(c.text) for c in chunks]
    print(f"Parsed {n_docs} documents into {len(chunks)} chunks "
          f"(chars per chunk: min={min(lengths)}, avg={sum(lengths) // len(lengths)}, max={max(lengths)})")
    print(f"Wrote {args.out}")

    if args.show:
        for c in chunks:
            where = f"p.{c.page}" if c.page else (c.section or "-")
            preview = " ".join(c.text.split())[:90]
            print(f"{c.chunk_id:<46} [{where}] {preview}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
