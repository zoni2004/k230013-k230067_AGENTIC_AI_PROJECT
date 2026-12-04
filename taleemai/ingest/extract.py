"""PDF text extraction and cleanup."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any


def normalize_urdu(text: str) -> str:
    """Normalize common Urdu/Arabic Unicode variants without changing meaning."""
    return (
        unicodedata.normalize("NFC", text)
        .replace("\u064a", "\u06cc")
        .replace("\u0649", "\u06cc")
        .replace("\u0643", "\u06a9")
        .replace("\u0640", "")
    )


def clean_page_text(text: str) -> str:
    """Normalize page text, whitespace, and words hyphenated across lines."""
    text = normalize_urdu(text)
    text = re.sub(r"(?<=\w)-[ \t]*\r?\n[ \t]*(?=\w)", "", text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def clean_repeated_headers(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove repeated first/last lines and printed page numbers."""
    if not pages:
        return pages

    seen_on_pages: dict[str, set[int]] = {}
    for index, page in enumerate(pages):
        lines = page["text"].splitlines()
        if lines:
            for line in (lines[0].casefold(), lines[-1].casefold()):
                if line:
                    seen_on_pages.setdefault(line, set()).add(index)
    repeated = {
        line for line, page_indexes in seen_on_pages.items() if len(page_indexes) >= 2
    }

    for page in pages:
        kept = []
        for line in page["text"].splitlines():
            folded = line.casefold()
            if folded in repeated or re.fullmatch(r"(?:page\s*)?\d+", folded):
                continue
            kept.append(line)
        page["text"] = "\n".join(kept).strip()
    return pages


def _extract_pymupdf(path: Path) -> list[dict[str, Any]]:
    import fitz

    with fitz.open(path) as document:
        return [
            {"page": number, "text": page.get_text("text") or ""}
            for number, page in enumerate(document, start=1)
        ]


def _extract_pdfplumber(path: Path) -> list[dict[str, Any]]:
    import pdfplumber

    with pdfplumber.open(path) as document:
        return [
            {"page": number, "text": page.extract_text() or ""}
            for number, page in enumerate(document.pages, start=1)
        ]


def extract_pdf(path: str | Path) -> tuple[list[dict[str, Any]], list[int]]:
    """Extract page text, preferring PyMuPDF and flagging pages that need OCR."""
    pdf_path = Path(path)
    errors = []
    pages = None
    for extractor in (_extract_pymupdf, _extract_pdfplumber):
        try:
            pages = extractor(pdf_path)
            break
        except Exception as exc:
            errors.append(f"{extractor.__name__}: {exc}")

    if pages is None:
        raise RuntimeError(
            f"Could not extract PDF {pdf_path}: {'; '.join(errors)}"
        )

    for page in pages:
        page["text"] = clean_page_text(page["text"])
    clean_repeated_headers(pages)
    ocr_pages = [page["page"] for page in pages if not page["text"].strip()]
    return pages, ocr_pages
