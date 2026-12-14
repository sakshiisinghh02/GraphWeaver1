"""Phase 1: ArXiv research paper ingestion, PDF text cleaning, and chunking.

Searches ArXiv for papers on LoRA and parameter-efficient fine-tuning,
downloads PDFs to data/raw/, extracts and cleans body text with PyMuPDF
(removing hyphenation line-break artifacts and stripping References /
Bibliography sections), splits text into overlapping word chunks, and writes
records to data/processed/chunks.jsonl.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import arxiv
import fitz  # PyMuPDF

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------

DEFAULT_QUERY = "LoRA and parameter-efficient fine-tuning"
DEFAULT_MAX_PAPERS = 15
DEFAULT_CHUNK_SIZE_WORDS = 600
DEFAULT_CHUNK_OVERLAP_WORDS = 100

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_OUTPUT_FILE = DEFAULT_PROCESSED_DIR / "chunks.jsonl"

# Matches standalone section headings such as:
# "References", "REFERENCES", "7 References", "7. References", "VIII. Bibliography"
REFERENCES_HEADING_PATTERN = re.compile(
    r"(?im)^[ \t]*(?:(?:\d+(?:\.\d+)*|[IVXLCDM]+)\.?\s+)?(?:references|bibliography)\s*$"
)

# Joins words broken across lines with a trailing hyphen (e.g., "param-\neter")
HYPHEN_LINEBREAK_PATTERN = re.compile(r"([A-Za-z])-\s*\n\s*([A-Za-z])")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PaperRecord:
    """Normalized metadata for a fetched ArXiv paper."""

    paper_id: str
    title: str
    published_year: int
    pdf_path: Path


@dataclass(frozen=True)
class TextChunk:
    """Single overlapping chunk serialized to chunks.jsonl."""

    paper_id: str
    title: str
    published_year: int
    chunk_id: str
    text: str


@dataclass
class IngestionSummary:
    """Counters collected across the ingestion run."""

    papers_found: int = 0
    papers_downloaded: int = 0
    papers_skipped_existing: int = 0
    papers_download_failed: int = 0
    papers_parsed: int = 0
    papers_parse_failed: int = 0
    total_chunks: int = 0
    avg_word_count: float = 0.0
    first_chunk_preview: str = ""


# ---------------------------------------------------------------------------
# Directory & Filename Utilities
# ---------------------------------------------------------------------------


def ensure_directories(raw_dir: Path, processed_dir: Path) -> None:
    """Create raw and processed data directories if they do not exist."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)


def sanitize_paper_id(short_id: str) -> str:
    """Convert an ArXiv short ID into a filesystem-safe identifier."""
    cleaned = short_id.strip().replace("/", "_")
    return re.sub(r"[^A-Za-z0-9._-]", "_", cleaned)


def normalize_title(title: str) -> str:
    """Collapse internal line breaks and repeated spaces in ArXiv titles."""
    return re.sub(r"\s+", " ", title).strip()


# ---------------------------------------------------------------------------
# ArXiv Search & PDF Download
# ---------------------------------------------------------------------------


def search_arxiv(query: str, max_results: int) -> list[arxiv.Result]:
    """Query ArXiv and return up to `max_results` matching papers."""
    logger.info("Searching ArXiv for %d papers on: %s", max_results, query)
    client = arxiv.Client(
        page_size=min(max_results, 100),
        delay_seconds=3.0,
        num_retries=3,
    )
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )

    results: list[arxiv.Result] = []
    try:
        for result in client.results(search):
            results.append(result)
    except Exception as exc:
        logger.error("ArXiv search interrupted after %d results: %s", len(results), exc)

    logger.info("Retrieved %d paper metadata entries from ArXiv.", len(results))
    return results


def download_pdf(result: arxiv.Result, raw_dir: Path) -> tuple[PaperRecord | None, str]:
    """Download a paper PDF into `raw_dir`, skipping files already on disk.

    Returns:
        A tuple of (PaperRecord or None, status) where status is one of
        "downloaded", "skipped", or "failed".
    """
    short_id = result.get_short_id()
    safe_id = sanitize_paper_id(short_id)
    filename = f"{safe_id}.pdf"
    pdf_path = (raw_dir / filename).resolve()

    # Guard against unexpected path escapes outside raw_dir
    raw_root = raw_dir.resolve()
    if raw_root not in pdf_path.parents:
        logger.error("Refusing to write PDF outside %s: %s", raw_root, pdf_path)
        return None, "failed"

    title = normalize_title(result.title)
    published_year = result.published.year if result.published else 0

    if pdf_path.exists() and pdf_path.stat().st_size > 0:
        logger.info("Skipping already downloaded PDF: %s", filename)
        return (
            PaperRecord(
                paper_id=short_id,
                title=title,
                published_year=published_year,
                pdf_path=pdf_path,
            ),
            "skipped",
        )

    try:
        logger.info("Downloading %s -> %s", short_id, filename)
        result.download_pdf(dirpath=str(raw_root), filename=filename)
        if not pdf_path.exists() or pdf_path.stat().st_size == 0:
            raise OSError(f"Downloaded file is empty or missing: {pdf_path}")
        return (
            PaperRecord(
                paper_id=short_id,
                title=title,
                published_year=published_year,
                pdf_path=pdf_path,
            ),
            "downloaded",
        )
    except Exception as exc:
        logger.warning("Failed to download PDF for %s (%s): %s", short_id, title, exc)
        if pdf_path.exists():
            try:
                pdf_path.unlink()
            except OSError:
                pass
        return None, "failed"


# ---------------------------------------------------------------------------
# PDF Text Extraction & Cleaning
# ---------------------------------------------------------------------------


def strip_references_section(text: str) -> str:
    """Remove everything from the References or Bibliography heading onward.

    To avoid truncating early on a Table of Contents entry near the start of a
    paper, this selects the last matching heading occurring after the first 25%
    of the document (falling back to the last match overall if needed).
    """
    matches = list(REFERENCES_HEADING_PATTERN.finditer(text))
    if not matches:
        return text

    min_body_offset = int(len(text) * 0.25)
    body_matches = [m for m in matches if m.start() >= min_body_offset]
    cutoff_match = body_matches[-1] if body_matches else matches[-1]
    return text[: cutoff_match.start()].rstrip()


def clean_extracted_text(raw_text: str) -> str:
    """Clean PyMuPDF text by stripping citations, fixing hyphenation, and normalizing whitespace."""
    # Normalize line endings and remove invisible soft hyphens / null bytes
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00ad", "").replace("\x00", "")

    # Strip References / Bibliography before collapsing newlines so headings remain detectable
    text = strip_references_section(text)

    # Remove line-break hyphenation artifacts (e.g., "adapta-\ntion" -> "adaptation")
    text = HYPHEN_LINEBREAK_PATTERN.sub(r"\1\2", text)

    # Collapse remaining whitespace into clean single spaces
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n+", " ", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text


def extract_clean_text(pdf_path: Path) -> str | None:
    """Extract and clean body text from a PDF file using PyMuPDF."""
    try:
        with fitz.open(pdf_path) as document:
            if document.is_encrypted:
                logger.warning("Skipping encrypted PDF: %s", pdf_path.name)
                return None
            if document.page_count == 0:
                logger.warning("Skipping empty PDF (0 pages): %s", pdf_path.name)
                return None

            pages_text: list[str] = []
            for page_index in range(document.page_count):
                page = document.load_page(page_index)
                page_text = page.get_text("text", sort=True)
                if page_text:
                    pages_text.append(page_text)

        raw_text = "\n".join(pages_text)
        cleaned = clean_extracted_text(raw_text)
        if not cleaned:
            logger.warning("No extractable text found in PDF: %s", pdf_path.name)
            return None
        return cleaned
    except (fitz.FileDataError, RuntimeError, OSError, ValueError) as exc:
        logger.warning("Unreadable or corrupted PDF %s: %s", pdf_path.name, exc)
        return None


# ---------------------------------------------------------------------------
# Chunking & JSONL Serialization
# ---------------------------------------------------------------------------


def chunk_paper_text(
    paper: PaperRecord,
    text: str,
    chunk_size_words: int = DEFAULT_CHUNK_SIZE_WORDS,
    overlap_words: int = DEFAULT_CHUNK_OVERLAP_WORDS,
) -> list[TextChunk]:
    """Split text into overlapping word-window chunks."""
    if chunk_size_words <= 0:
        raise ValueError("chunk_size_words must be positive.")
    if overlap_words < 0 or overlap_words >= chunk_size_words:
        raise ValueError("overlap_words must be >= 0 and strictly less than chunk_size_words.")

    words = text.split()
    if not words:
        return []

    step = chunk_size_words - overlap_words
    chunks: list[TextChunk] = []
    chunk_index = 1

    for start in range(0, len(words), step):
        end = start + chunk_size_words
        window = words[start:end]
        if not window:
            break

        chunks.append(
            TextChunk(
                paper_id=paper.paper_id,
                title=paper.title,
                published_year=paper.published_year,
                chunk_id=f"{sanitize_paper_id(paper.paper_id)}_chunk_{chunk_index:04d}",
                text=" ".join(window),
            )
        )
        chunk_index += 1

        # Stop once we have reached the end of the document to avoid redundant tail shards
        if end >= len(words):
            break

    return chunks


def write_chunks_jsonl(chunks: Iterable[TextChunk], output_path: Path) -> int:
    """Persist chunks as newline-delimited JSON (JSONL)."""
    count = 0
    with output_path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
            count += 1
    return count


# ---------------------------------------------------------------------------
# Pipeline Orchestration & Verification Output
# ---------------------------------------------------------------------------


def run_ingestion_pipeline(
    query: str = DEFAULT_QUERY,
    max_papers: int = DEFAULT_MAX_PAPERS,
    raw_dir: Path = DEFAULT_RAW_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    output_file: Path = DEFAULT_OUTPUT_FILE,
    chunk_size_words: int = DEFAULT_CHUNK_SIZE_WORDS,
    overlap_words: int = DEFAULT_CHUNK_OVERLAP_WORDS,
) -> IngestionSummary:
    """Execute Phase 1 end-to-end ingestion and return verification stats."""
    ensure_directories(raw_dir, processed_dir)
    summary = IngestionSummary()

    results = search_arxiv(query=query, max_results=max_papers)
    summary.papers_found = len(results)

    available_papers: list[PaperRecord] = []
    for result in results:
        paper_record, status = download_pdf(result, raw_dir)
        if status == "downloaded" and paper_record is not None:
            summary.papers_downloaded += 1
            available_papers.append(paper_record)
        elif status == "skipped" and paper_record is not None:
            summary.papers_skipped_existing += 1
            available_papers.append(paper_record)
        else:
            summary.papers_download_failed += 1

    all_chunks: list[TextChunk] = []
    for paper in available_papers:
        cleaned_text = extract_clean_text(paper.pdf_path)
        if cleaned_text is None:
            summary.papers_parse_failed += 1
            continue

        paper_chunks = chunk_paper_text(
            paper=paper,
            text=cleaned_text,
            chunk_size_words=chunk_size_words,
            overlap_words=overlap_words,
        )
        if not paper_chunks:
            summary.papers_parse_failed += 1
            continue

        summary.papers_parsed += 1
        all_chunks.extend(paper_chunks)

    summary.total_chunks = write_chunks_jsonl(all_chunks, output_file)

    if all_chunks:
        total_words = sum(len(chunk.text.split()) for chunk in all_chunks)
        summary.avg_word_count = total_words / len(all_chunks)
        summary.first_chunk_preview = all_chunks[0].text[:300]

    return summary


def print_verification_summary(summary: IngestionSummary, output_file: Path) -> None:
    """Display final verification metrics for Phase 1 ingestion."""
    total_ready = summary.papers_downloaded + summary.papers_skipped_existing
    separator = "=" * 72
    print(f"\n{separator}")
    print("Phase 1 Ingestion Verification Summary")
    print(separator)
    print(f"Total papers downloaded (new)  : {summary.papers_downloaded}")
    print(f"Existing PDFs reused (skipped) : {summary.papers_skipped_existing}")
    print(f"Total PDFs ready on disk       : {total_ready}")
    print(f"Failed downloads               : {summary.papers_download_failed}")
    print(f"Papers parsed successfully     : {summary.papers_parsed}")
    print(f"Unreadable / skipped PDFs      : {summary.papers_parse_failed}")
    print(f"Total chunks created           : {summary.total_chunks}")
    print(f"Average word count per chunk   : {summary.avg_word_count:.1f}")
    print(f"Output JSONL path              : {output_file}")
    print("-" * 72)
    print("First 300 characters of Chunk #1:")
    print(summary.first_chunk_preview if summary.first_chunk_preview else "<no chunks created>")
    print(f"{separator}\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse optional CLI overrides while defaulting to Phase 1 specifications."""
    parser = argparse.ArgumentParser(
        description="Phase 1 GraphRAG data ingestion: ArXiv PDF download, cleaning, and chunking."
    )
    parser.add_argument("--query", type=str, default=DEFAULT_QUERY, help="ArXiv search query.")
    parser.add_argument("--max-papers", type=int, default=DEFAULT_MAX_PAPERS, help="Number of papers to fetch.")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE_WORDS, help="Target words per chunk.")
    parser.add_argument("--overlap", type=int, default=DEFAULT_CHUNK_OVERLAP_WORDS, help="Overlap words between chunks.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR, help="Directory for downloaded PDFs.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_FILE,
        help="Destination path for processed chunks JSONL.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    output_file: Path = args.output
    summary = run_ingestion_pipeline(
        query=args.query,
        max_papers=args.max_papers,
        raw_dir=args.raw_dir,
        processed_dir=output_file.parent,
        output_file=output_file,
        chunk_size_words=args.chunk_size,
        overlap_words=args.overlap,
    )
    print_verification_summary(summary, output_file)
    return 0 if summary.total_chunks > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
