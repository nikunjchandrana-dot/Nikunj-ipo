"""Evidence-first text extraction for Indian IPO RHP PDFs.

Patterns are deliberately conservative. A missed field is safer than a
seemingly precise value from an unrelated financial table.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import io
import re
from typing import Any

import fitz

MAX_FILE_BYTES = 55 * 1024 * 1024
MAX_PAGES = 1500

@dataclass
class Evidence:
    value: Any = None
    page: int | None = None
    excerpt: str = ""
    confidence: str = "not found"

    def to_dict(self) -> dict:
        return asdict(self)


def _one_line(text: str, limit: int = 330) -> str:
    return re.sub(r"\s+", " ", text).strip()[:limit]


def _amount_to_crore(amount: str, unit: str) -> float:
    value = float(amount.replace(",", ""))
    unit = unit.lower()
    if unit.startswith("million"):
        return value / 10
    if unit.startswith("billion"):
        return value * 100
    if unit.startswith("lakh"):
        return value / 100
    return value


def _extract_page_text(doc: fitz.Document) -> tuple[list[str], list[int]]:
    pages: list[str] = []
    ocr_pages: list[int] = []
    # Extract every page: RHP financial and valuation disclosures can be late.
    for i in range(len(doc)):
        page = doc[i]
        text = page.get_text("text", sort=True) or ""
        if len(text.strip()) < 60 and i < 15:
            # OCR only early pages that lack text. Later scanned financial pages
            # are not silently interpreted as structured evidence.
            try:
                import pytesseract
                from PIL import Image
                pix = page.get_pixmap(matrix=fitz.Matrix(1.6, 1.6), alpha=False)
                image = Image.open(io.BytesIO(pix.tobytes("png")))
                ocr = pytesseract.image_to_string(image, config="--psm 6")
                if len(ocr.strip()) > len(text.strip()):
                    text = ocr
                    ocr_pages.append(i + 1)
            except (ImportError, RuntimeError, OSError):
                pass
        pages.append(text[:100_000])
    return pages, ocr_pages


def _match(pages: list[str], patterns: list[str], value_fn,
           first_pages: int | None = None) -> Evidence:
    order = list(range(min(len(pages), first_pages or len(pages))))
    if first_pages is not None:
        order += list(range(first_pages, len(pages)))
    for pat in patterns:
        regex = re.compile(pat, re.I | re.S)
        for i in order:
            text = pages[i]
            found = regex.search(text)
            if found:
                try:
                    value = value_fn(found)
                except (ValueError, TypeError, OverflowError):
                    continue
                start, end = found.span()
                return Evidence(value=value, page=i + 1,
                                excerpt=_one_line(text[max(0, start - 60):min(len(text), end + 90)]),
                                confidence="review required")
    return Evidence()


_NUMBER = r"([\d,]+(?:\.\d+)?)"
_MONEY = r"(?:₹|Rs\.?|INR|Rupees?)\s*"
_UNITS = r"(crores?|million|billions?|lakhs?)"


def extract_rhp(pdf: bytes) -> dict:
    """Return source-linked candidate fields and sections (no forecast)."""
    if not pdf.startswith(b"%PDF-"):
        raise ValueError("Upload a valid PDF file.")
    if len(pdf) > MAX_FILE_BYTES:
        raise ValueError("This PDF exceeds the 55 MB upload limit.")
    try:
        doc = fitz.open(stream=pdf, filetype="pdf")
    except Exception as exc:
        raise ValueError(f"Unable to open PDF: {exc}") from exc
    try:
        if doc.needs_pass:
            raise ValueError("Encrypted PDFs require an unlocked copy.")
        if len(doc) > MAX_PAGES:
            raise ValueError(f"PDF has more than {MAX_PAGES} pages; use a smaller copy.")
        pages, ocr_pages = _extract_page_text(doc)
    finally:
        doc.close()
    if sum(len(x.strip()) for x in pages) < 150:
        raise ValueError("No readable text could be extracted. Try an OCR-searchable PDF.")

    fields: dict[str, Evidence] = {}
    fields["company"] = _match(pages[:12], [
        r"(?:^|\n)\s*([A-Z][A-Z0-9 &,.()'/-]{5,70}\s+(?:LIMITED|LTD\.?))\s*(?:\n|\r)",
        r"(?:issuer|company)\s*[:\-]\s*([A-Za-z][A-Za-z0-9 &,.()'/-]{5,90}(?:Limited|Ltd\.?))",
    ], lambda m: _one_line(m.group(1), 96), first_pages=12)
    fields["price_low"] = _match(pages, [
        rf"price\s+band\s*(?:is|of|:|-)?\s*{_MONEY}{_NUMBER}\s*(?:to|and|\-|–)\s*(?:{_MONEY})?{_NUMBER}",
    ], lambda m: float(m.group(1).replace(",", "")), first_pages=20)
    fields["price_high"] = _match(pages, [
        rf"price\s+band\s*(?:is|of|:|-)?\s*{_MONEY}{_NUMBER}\s*(?:to|and|\-|–)\s*(?:{_MONEY})?{_NUMBER}",
        rf"(?:upper\s+end|upper\s+price|cap\s+price)\s*(?:of|is|:|-)?\s*{_MONEY}{_NUMBER}",
        rf"(?:issue|offer)\s+price\s*(?:is|of|:|at|-)\s*{_MONEY}{_NUMBER}\s+per\s+(?:equity\s+)?share",
    ], lambda m: float(m.group(m.lastindex).replace(",", "")), first_pages=20)
    fields["issue_size_cr"] = _match(pages, [
        rf"(?:total\s+)?(?:issue|offer)\s+size\s*(?::|of|is|-)?\s*{_MONEY}{_NUMBER}\s*{_UNITS}",
        rf"(?:public\s+)?(?:issue|offer)\s+aggregating\s+(?:up\s+to\s+)?{_MONEY}{_NUMBER}\s*{_UNITS}",
    ], lambda m: _amount_to_crore(m.group(1), m.group(2)), first_pages=25)
    fields["fresh_cr"] = _match(pages, [
        rf"fresh\s+issue\s*(?:(?:of|aggregating|amounting\s+to|up\s+to|:|-)\s*)*{_MONEY}{_NUMBER}\s*{_UNITS}",
    ], lambda m: _amount_to_crore(m.group(1), m.group(2)), first_pages=35)
    fields["ofs_cr"] = _match(pages, [
        rf"offer\s+for\s+sale\s*(?:(?:of|aggregating|amounting\s+to|up\s+to|:|-)\s*)*{_MONEY}{_NUMBER}\s*{_UNITS}",
    ], lambda m: _amount_to_crore(m.group(1), m.group(2)), first_pages=35)
    fields["lot_size"] = _match(pages, [
        r"(?:minimum\s+)?(?:bid|application|market)\s+lot\s*(?:size|of|is|:|-)?\s*([\d,]+)\s+(?:equity\s+)?shares?",
        r"lot\s+size\s*(?:of|is|:|-)?\s*([\d,]+)\s+(?:equity\s+)?shares?",
    ], lambda m: int(m.group(1).replace(",", "")), first_pages=30)
    fields["post_issue_eps"] = _match(pages, [
        rf"post[ -]issue\s+(?:diluted\s+)?(?:earnings\s+per\s+share|EPS)\s*(?:of|is|:|-)?\s*{_MONEY}{_NUMBER}",
    ], lambda m: float(m.group(1).replace(",", "")))
    fields["ipo_pe"] = _match(pages, [
        r"(?:price\s*(?:to|/)\s*earnings|P/E)\s*(?:ratio|multiple)?\s*(?:at\s+the\s+(?:upper\s+end|cap\s+price))?\s*(?:of|is|:|-)\s*([\d,]+(?:\.\d+)?)\s*(?:times|x)?",
    ], lambda m: float(m.group(1).replace(",", "")))

    headings = {
        "Risk factors": ["risk factors", "principal risks"],
        "Objects of the issue": ["objects of the offer", "objects of the issue"],
        "Basis for issue price": ["basis for issue price", "basis for offer price"],
        "Financial statements": ["restated financial information", "financial statements"],
        "Capital structure": ["capital structure"],
    }
    sections = {}
    for name, terms in headings.items():
        entries = []
        for i, text in enumerate(pages):
            for term in terms:
                for m in list(re.finditer(re.escape(term), text, flags=re.I))[:2]:
                    # Skip table-of-contents entries where the term is followed by page numbers.
                    snippet = _one_line(text[m.start():m.start()+650], 540)
                    if len(snippet) > 130 and not re.match(r".{0,80}\.{3,}\s*\d+", snippet):
                        entries.append({"page": i + 1, "excerpt": snippet})
                if entries:
                    break
            if len(entries) >= 2:
                break
        sections[name] = entries[:2]

    return {
        "page_count": len(pages),
        "ocr_pages": ocr_pages,
        "text_pages": sum(bool(p.strip()) for p in pages),
        "fields": {k: v.to_dict() for k, v in fields.items()},
        "sections": sections,
        "warning": "PDF extraction proposes values only; inspect the cited page and verify every field.",
    }
