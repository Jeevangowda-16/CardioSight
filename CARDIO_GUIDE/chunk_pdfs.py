"""Prepare page-attributed evidence chunks from extracted PDF text."""

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path


PROJECT_FOLDER = Path(__file__).resolve().parent
INPUT_FILE = PROJECT_FOLDER / "cardiac_pdf_text.jsonl"
OUTPUT_FILE = PROJECT_FOLDER / "cardiac_pdf_chunks.jsonl"

TARGET_WORDS = 500
OVERLAP_WORDS = 100
MAX_PARAGRAPH_WORDS = 150
EXCLUDED_SOURCE = "NPCDCS EXTRACT ONLY CARDIAC.pdf"
EXCLUDED_PAGES = {81, 82, 83, 84, 85, 86, 87}
WORD_PATTERN = re.compile(r"\S+")
PARAGRAPH_BREAK = re.compile(r"\n\s*\n+")
SENTENCE_BREAK = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9“"(\[])')


def word_count(text: str) -> int:
    return len(WORD_PATTERN.findall(text))


def split_long_paragraph(text: str) -> list[str]:
    """Split long paragraphs at sentence boundaries, then at word boundaries."""
    sentences = [part.strip() for part in SENTENCE_BREAK.split(text) if part.strip()]
    if not sentences:
        sentences = [text]

    pieces: list[str] = []
    current: list[str] = []
    current_words = 0

    for sentence in sentences:
        sentence_words = sentence.split()
        if len(sentence_words) > MAX_PARAGRAPH_WORDS:
            if current:
                pieces.append(" ".join(current))
                current = []
                current_words = 0
            for start in range(0, len(sentence_words), MAX_PARAGRAPH_WORDS):
                pieces.append(" ".join(sentence_words[start : start + MAX_PARAGRAPH_WORDS]))
            continue

        if current and current_words + len(sentence_words) > MAX_PARAGRAPH_WORDS:
            pieces.append(" ".join(current))
            current = []
            current_words = 0
        current.append(sentence)
        current_words += len(sentence_words)

    if current:
        pieces.append(" ".join(current))
    return pieces


def prepare_page(text: str, page_number: int) -> list[dict[str, int | str]]:
    """Normalize whitespace and keep paragraph or sentence-sized source units."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = PARAGRAPH_BREAK.split(text.strip())
    segments: list[dict[str, int | str]] = []

    for paragraph in paragraphs:
        cleaned = " ".join(paragraph.split())
        if not cleaned:
            continue
        pieces = (
            split_long_paragraph(cleaned)
            if word_count(cleaned) > MAX_PARAGRAPH_WORDS
            else [cleaned]
        )
        for piece in pieces:
            if piece.strip():
                segments.append({"text": piece.strip(), "page_number": page_number})
    return segments


def read_pages() -> tuple[
    dict[str, list[dict[str, int | str]]],
    dict[str, int],
    list[int],
    list[int],
]:
    pages_by_source: dict[str, list[dict[str, int | str]]] = {}
    input_counts = {"malformed": 0, "empty": 0, "excluded": 0, "skipped": 0}
    malformed_lines: list[int] = []
    excluded_pages_found: set[int] = set()

    with INPUT_FILE.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                input_counts["malformed"] += 1
                input_counts["skipped"] += 1
                malformed_lines.append(line_number)
                continue

            if not isinstance(record, dict):
                input_counts["malformed"] += 1
                input_counts["skipped"] += 1
                malformed_lines.append(line_number)
                continue

            source = record.get("source_pdf")
            page_number = record.get("page_number")
            text = record.get("text")
            if (
                not isinstance(source, str)
                or not source.strip()
                or isinstance(page_number, bool)
                or not isinstance(page_number, int)
                or page_number < 1
                or not isinstance(text, str)
            ):
                input_counts["malformed"] += 1
                input_counts["skipped"] += 1
                malformed_lines.append(line_number)
                continue

            source = source.strip()
            if source == EXCLUDED_SOURCE and page_number in EXCLUDED_PAGES:
                input_counts["excluded"] += 1
                excluded_pages_found.add(page_number)
                continue

            segments = prepare_page(text, page_number)
            if not segments:
                input_counts["empty"] += 1
                input_counts["skipped"] += 1
                continue
            pages_by_source.setdefault(source, []).extend(segments)

    # Page order is authoritative within each source, even if JSONL rows were shuffled.
    for segments in pages_by_source.values():
        segments.sort(key=lambda segment: int(segment["page_number"]))
    return pages_by_source, input_counts, malformed_lines, sorted(excluded_pages_found)


def make_chunks(
    source: str, segments: list[dict[str, int | str]]
) -> list[dict[str, object]]:
    chunks: list[dict[str, object]] = []
    start = 0

    while start < len(segments):
        end = start
        current_words = 0

        while end < len(segments):
            next_words = word_count(str(segments[end]["text"]))
            if current_words and current_words >= TARGET_WORDS - OVERLAP_WORDS:
                if current_words + next_words > TARGET_WORDS:
                    break
            current_words += next_words
            end += 1
            if current_words >= TARGET_WORDS:
                break

        selected = segments[start:end]
        text = "\n\n".join(str(segment["text"]) for segment in selected)
        page_numbers = sorted({int(segment["page_number"]) for segment in selected})
        chunk_number = len(chunks) + 1
        source_hash = hashlib.sha1(source.encode("utf-8")).hexdigest()[:10]
        chunks.append(
            {
                "chunk_id": f"{source_hash}-{chunk_number:04d}",
                "source_pdf": source,
                "start_page": page_numbers[0],
                "end_page": page_numbers[-1],
                "page_numbers": page_numbers,
                "text": text,
                "word_count": word_count(text),
            }
        )

        if end >= len(segments):
            break

        overlap_start = end
        overlap_count = 0
        while overlap_start > start and overlap_count < OVERLAP_WORDS:
            overlap_start -= 1
            overlap_count += word_count(str(segments[overlap_start]["text"]))
        start = overlap_start if overlap_start > start else end

    return chunks


def validate_output(
    expected_pages_by_source: dict[str, set[int]],
    input_counts: dict[str, int],
) -> list[str]:
    warnings: list[str] = []
    chunk_ids: set[str] = set()
    text_hashes: dict[str, str] = {}
    source_chunk_counts: Counter[str] = Counter()
    output_pages_by_source: dict[str, set[int]] = {}
    excluded_contributions = 0

    try:
        with OUTPUT_FILE.open("r", encoding="utf-8") as output_file:
            for line_number, line in enumerate(output_file, start=1):
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    warnings.append(f"Output line {line_number} is not valid JSON.")
                    continue
                if not isinstance(chunk, dict):
                    warnings.append(f"Output line {line_number} is not a JSON object.")
                    continue

                required = {
                    "chunk_id", "source_pdf", "start_page", "end_page",
                    "page_numbers", "text", "word_count",
                }
                if not required.issubset(chunk):
                    warnings.append(f"Output line {line_number} is missing required fields.")
                    continue
                if not all(
                    isinstance(chunk[key], str) and chunk[key].strip()
                    for key in ("chunk_id", "source_pdf", "text")
                ):
                    warnings.append(f"Output line {line_number} has empty ID, source, or text.")
                    continue
                if chunk["chunk_id"] in chunk_ids:
                    warnings.append(f"Duplicate chunk ID: {chunk['chunk_id']}")
                chunk_ids.add(chunk["chunk_id"])

                pages = chunk["page_numbers"]
                if (
                    not isinstance(pages, list)
                    or not pages
                    or any(isinstance(page, bool) or not isinstance(page, int) or page < 1 for page in pages)
                    or pages != sorted(set(pages))
                ):
                    warnings.append(f"Output line {line_number} has invalid page numbers.")
                    continue
                if chunk["start_page"] != pages[0] or chunk["end_page"] != pages[-1]:
                    warnings.append(f"Output line {line_number} start/end pages do not match page_numbers.")
                if chunk["source_pdf"] not in expected_pages_by_source:
                    warnings.append(f"Output line {line_number} has an unexpected source PDF.")
                if chunk["source_pdf"] == EXCLUDED_SOURCE and set(pages) & EXCLUDED_PAGES:
                    excluded_contributions += 1
                output_pages_by_source.setdefault(str(chunk["source_pdf"]), set()).update(pages)
                if chunk["word_count"] != word_count(chunk["text"]):
                    warnings.append(f"Output line {line_number} has an incorrect word count.")

                normalized_text = " ".join(chunk["text"].split()).casefold()
                digest = hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()
                if digest in text_hashes:
                    warnings.append(
                        f"Duplicate chunk text in {text_hashes[digest]} and {chunk['chunk_id']}."
                    )
                else:
                    text_hashes[digest] = str(chunk["chunk_id"])
                source_chunk_counts[str(chunk["source_pdf"])] += 1
    except OSError as error:
        warnings.append(f"Could not read generated output for validation: {error}")

    if excluded_contributions:
        warnings.append(f"{excluded_contributions} chunks contain excluded NPCDCS page attribution.")
    if input_counts["excluded"] != len(EXCLUDED_PAGES):
        warnings.append(
            f"Expected {len(EXCLUDED_PAGES)} excluded page records; "
            f"found {input_counts['excluded']}."
        )
    if source_chunk_counts and set(source_chunk_counts) != set(expected_pages_by_source):
        warnings.append("Chunk source list does not match the non-empty input source list.")
    for source, expected_pages in expected_pages_by_source.items():
        missing_pages = expected_pages - output_pages_by_source.get(source, set())
        if missing_pages:
            warnings.append(
                f"Pages missing from chunks for {source}: {sorted(missing_pages)}"
            )
    return warnings


def main() -> int:
    if not INPUT_FILE.is_file():
        print(f"Input file not found: {INPUT_FILE}", file=sys.stderr)
        return 1

    try:
        pages_by_source, input_counts, malformed_lines, excluded_pages = read_pages()
        chunks: list[dict[str, object]] = []
        for source, segments in pages_by_source.items():
            chunks.extend(make_chunks(source, segments))

        with OUTPUT_FILE.open("w", encoding="utf-8", newline="\n") as output_file:
            for chunk in chunks:
                output_file.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    except (OSError, UnicodeError) as error:
        print(f"Could not process PDF extraction data: {error}", file=sys.stderr)
        return 1

    expected_pages_by_source = {
        source: {int(segment["page_number"]) for segment in segments}
        for source, segments in pages_by_source.items()
    }
    warnings = validate_output(expected_pages_by_source, input_counts)
    duplicates = [warning for warning in warnings if warning.startswith("Duplicate chunk text")]

    print("PDF chunking summary")
    print(f"Input records malformed: {input_counts['malformed']}")
    if malformed_lines:
        print(f"Malformed input line numbers: {', '.join(map(str, malformed_lines))}")
    print(f"Empty or skipped records: {input_counts['skipped']}")
    print(f"Excluded NPCDCS pages: {len(EXCLUDED_PAGES)}")
    print(f"Excluded page records found: {input_counts['excluded']}")
    print(f"Excluded page numbers found: {excluded_pages}")
    print(f"Total chunks: {len(chunks)}")
    print("Chunks per source PDF:")
    for source in pages_by_source:
        count = sum(1 for chunk in chunks if chunk["source_pdf"] == source)
        print(f"  {source}: {count}")
    average_words = (
        sum(int(chunk["word_count"]) for chunk in chunks) / len(chunks)
        if chunks
        else 0
    )
    print(f"Average chunk word count: {average_words:.1f}")
    print(f"Duplicate chunks detected: {len(duplicates)}")
    print(f"Validation warnings: {len(warnings)}")
    for warning in warnings:
        print(f"  WARNING: {warning}")
    print(f"Output: {OUTPUT_FILE}")

    if chunks:
        print("\nSample chunks")
        for chunk in (chunks[0], chunks[len(chunks) // 2], chunks[-1]):
            print(
                f"\n[{chunk['chunk_id']}] {chunk['source_pdf']} "
                f"| pages {chunk['start_page']}-{chunk['end_page']} "
                f"| page_numbers={chunk['page_numbers']} "
                f"| {chunk['word_count']} words"
            )
            sample_text = str(chunk["text"])
            print(sample_text[:1200] + ("..." if len(sample_text) > 1200 else ""))

    return 1 if warnings else 0


if __name__ == "__main__":
    raise SystemExit(main())
