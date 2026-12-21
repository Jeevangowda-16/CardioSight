"""Extract text from the CardioGuide PDF folders into page-level JSON Lines."""

import json
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError


PROJECT_FOLDER = Path(__file__).resolve().parent
PDF_FOLDERS = (
    "guidelines",
    "indian data(cardiac only should be extracted)",
    "prevention and improvement",
)
OUTPUT_FILE = PROJECT_FOLDER / "cardiac_pdf_text.jsonl"


def main() -> None:
    pdf_files = []
    for folder_name in PDF_FOLDERS:
        folder = PROJECT_FOLDER / folder_name
        if not folder.is_dir():
            print(f"Folder not found, skipping: {folder}")
            continue
        pdf_files.extend(sorted(folder.rglob("*.pdf")))

    pdfs_processed = 0
    pdfs_failed = 0
    pages_extracted = 0
    pages_without_text = 0

    with OUTPUT_FILE.open("w", encoding="utf-8") as output:
        for pdf_path in pdf_files:
            print(f"Processing: {pdf_path.name}")
            try:
                reader = PdfReader(str(pdf_path))
                if reader.is_encrypted and not reader.decrypt(""):
                    print(f"  Skipped encrypted PDF: {pdf_path.name}")
                    pdfs_failed += 1
                    continue
            except (OSError, PdfReadError) as error:
                print(f"  Could not read {pdf_path.name}: {error}")
                pdfs_failed += 1
                continue

            pdfs_processed += 1
            for page_number, page in enumerate(reader.pages, start=1):
                try:
                    text = page.extract_text() or ""
                except (PdfReadError, ValueError) as error:
                    print(f"  Could not extract page {page_number}: {error}")
                    pages_without_text += 1
                    continue

                if not text.strip():
                    print(f"  No extractable text on page {page_number}")
                    pages_without_text += 1
                    continue

                record = {
                    "source_pdf": pdf_path.name,
                    "page_number": page_number,
                    "text": text,
                }
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                pages_extracted += 1

    print("\nPDF processing summary")
    print(f"PDF files found: {len(pdf_files)}")
    print(f"PDFs processed: {pdfs_processed}")
    print(f"PDFs that could not be processed: {pdfs_failed}")
    print(f"Pages extracted: {pages_extracted}")
    print(f"Pages with no extractable text: {pages_without_text}")
    print(f"Output file: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
