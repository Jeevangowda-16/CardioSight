"""Review random extracted pages and short-text pages from the PDF JSONL file."""

import json
import random
import sys
from collections import defaultdict
from pathlib import Path


INPUT_FILE = Path(__file__).resolve().parent / "cardiac_pdf_text.jsonl"
SHORT_TEXT_LIMIT = 100
SAMPLES_PER_PDF = 2


def main() -> None:
    # Keep console output working when a Windows code page lacks a PDF character.
    sys.stdout.reconfigure(errors="backslashreplace")
    pages_by_pdf = defaultdict(list)

    with INPUT_FILE.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            try:
                page = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number}") from error
            pages_by_pdf[page["source_pdf"]].append(page)

    if not pages_by_pdf:
        print(f"No extracted pages found in {INPUT_FILE.name}")
        return

    for source_pdf in sorted(pages_by_pdf):
        pages = pages_by_pdf[source_pdf]
        print(f"\n{'=' * 80}\n{source_pdf}\nTotal records: {len(pages)}")

        print(f"\nRandom sample ({min(SAMPLES_PER_PDF, len(pages))} page(s)):")
        for page in random.sample(pages, min(SAMPLES_PER_PDF, len(pages))):
            print(f"\n--- {source_pdf} | Page {page['page_number']} ---")
            print(page["text"])

    print(f"\n{'=' * 80}\nPages with fewer than {SHORT_TEXT_LIMIT} characters:")
    short_page_count = 0
    for source_pdf in sorted(pages_by_pdf):
        for page in pages_by_pdf[source_pdf]:
            character_count = len(page["text"].strip())
            if character_count < SHORT_TEXT_LIMIT:
                print(
                    f"{source_pdf} | Page {page['page_number']} "
                    f"| {character_count} characters"
                )
                short_page_count += 1

    if short_page_count == 0:
        print("None")
    print(f"Total short-text pages: {short_page_count}")


if __name__ == "__main__":
    main()
