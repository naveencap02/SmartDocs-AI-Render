"""Comprehensive unit and end-to-end integration tests for SmartDocs AI."""

from __future__ import annotations

import io
from pathlib import Path

import docx
try:
    import pymupdf as fitz
except ImportError:
    import fitz
import pytest

from utils.classifier import DocumentClassifier
from utils.config import CATEGORIES, CATEGORY_FOLDER_MAP, NEEDS_REVIEW_LABEL
from utils.extractor import extract_text_from_bytes
from utils.organizer import (
    ensure_category_folders,
    record_classification_result,
    sanitize_filename,
    save_document_to_category,
)
from utils.preprocessing import detect_language, preprocess_text, preprocess_with_stats


def _make_pdf_bytes(text_lines: list[str]) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    y = 60
    for line in text_lines:
        page.insert_text((50, y), line, fontsize=11)
        y += 18
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _make_docx_bytes(paragraphs: list[str], table_rows: list[tuple[str, str]] | None = None) -> bytes:
    d = docx.Document()
    for p in paragraphs:
        d.add_paragraph(p)
    if table_rows:
        tbl = d.add_table(rows=len(table_rows), cols=2)
        for idx, (k, v) in enumerate(table_rows):
            tbl.cell(idx, 0).text = k
            tbl.cell(idx, 1).text = v
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def test_unicode_tamil_and_english_preprocessing() -> None:
    mixed = "Patient Report மருத்துவ அறிக்கை https://example.com test@example.com 2026"
    prep = preprocess_with_stats(mixed)
    assert prep.language == "ta-en"
    assert "மருத்துவ" in prep.tokens
    assert "அறிக்கை" in prep.tokens
    assert "patient" in prep.tokens
    assert "https" not in prep.cleaned_text
    assert "example" not in prep.cleaned_text

    assert detect_language("மருத்துவ அறிக்கை நோயாளி மருந்து") == "ta"
    assert detect_language("Standard English Invoice Document") == "en"


def test_extraction_pdf_docx_txt_and_error_cases() -> None:
    # Valid PDF
    pdf_bytes = _make_pdf_bytes(["Patient Name: Arjun", "Hemoglobin 13.4 g/dL WBC 12000 Prescription Tab Paracetamol"])
    res_pdf = extract_text_from_bytes(pdf_bytes, "Patient_Report.pdf", enable_ocr=False)
    assert res_pdf.success
    assert "Hemoglobin" in res_pdf.text

    # Valid DOCX with table
    docx_bytes = _make_docx_bytes(
        ["Professional Summary"],
        table_rows=[("Skills", "Python, Scikit-learn, NLP, FastAPI")],
    )
    res_docx = extract_text_from_bytes(docx_bytes, "Resume.docx")
    assert res_docx.success
    assert "Scikit-learn" in res_docx.text

    # Valid TXT
    res_txt = extract_text_from_bytes(b"Tax Invoice #102 Subtotal 500 Total Payable 590", "bill.txt")
    assert res_txt.success

    # Error: corrupted PDF
    bad_pdf = extract_text_from_bytes(b"%PDF-1.4 corrupted garbage bytes", "broken.pdf", enable_ocr=False)
    assert not bad_pdf.success
    assert bad_pdf.error_message is not None

    # Error: empty file
    empty_res = extract_text_from_bytes(b"", "empty.txt")
    assert not empty_res.success

    # Error: unsupported format
    bad_ext = extract_text_from_bytes(b"hello", "malware.exe")
    assert not bad_ext.success

    # Error: binary disguised as txt
    bin_txt = extract_text_from_bytes(b"\x00\x01\x02\x03binary", "fake.txt")
    assert not bin_txt.success


def test_filename_sanitization_and_duplicate_handling(tmp_path: Path) -> None:
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename(r"C:\evil\folder\Patient_Report.pdf") == "Patient_Report.pdf"
    assert sanitize_filename('bad<>:"|?*name.pdf') == "bad_______name.pdf"
    assert sanitize_filename("CON.txt") == "CON_file.txt"

    ensure_category_folders(tmp_path)
    for cat in CATEGORIES:
        assert (tmp_path / CATEGORY_FOLDER_MAP[cat]).is_dir()

    payload1 = b"first pdf content"
    payload2 = b"second pdf content with same name"
    save1 = save_document_to_category(payload1, "Patient_Report.pdf", "Medical", base_classified_dir=tmp_path)
    save2 = save_document_to_category(payload2, "Patient_Report.pdf", "Medical", base_classified_dir=tmp_path)

    assert save1.saved_filename == "Patient_Report.pdf"
    assert not save1.was_duplicate_renamed
    assert save2.saved_filename == "Patient_Report (1).pdf"
    assert save2.was_duplicate_renamed

    # Original files must remain completely unmodified
    assert save1.saved_path.read_bytes() == payload1
    assert save2.saved_path.read_bytes() == payload2


def test_classifier_content_over_filename_and_review_routing() -> None:
    clf = DocumentClassifier()

    # Content is clearly an Invoice even though filename looks like a Resume
    invoice_text = (
        "Tax Invoice #INV-9921. Bill To: Acme Corp. Item: Cloud Server Hosting. "
        "Subtotal: 1000.00 USD. GST 18%: 180.00 USD. Grand Total Payable: 1180.00 USD. Net 15 Days."
    )
    res_inv = clf.predict(invoice_text)
    assert res_inv.folder_category == "Invoice"
    assert res_inv.confidence_available
    assert res_inv.confidence is not None and res_inv.confidence >= 0.42

    # Insufficient text -> Others / Needs Review
    res_short = clf.predict("ok")
    assert res_short.folder_category == "Others"
    assert res_short.display_category == NEEDS_REVIEW_LABEL
    assert res_short.needs_review

    # Pure Tamil -> Honest Others / Needs Review when model trained only on English
    res_ta = clf.predict("மருத்துவ அறிக்கை நோயாளி பெயர் அருண் இரத்த அழுத்தம் சர்க்கரை அளவு சாதாரணம்")
    assert res_ta.folder_category == "Others"
    assert res_ta.display_category == NEEDS_REVIEW_LABEL
    assert res_ta.needs_review
    assert not res_ta.confidence_available


def test_end_to_end_pdf_classification_and_folder_save(tmp_path: Path) -> None:
    pdf_bytes = _make_pdf_bytes(
        [
            "APOLLO DIAGNOSTIC CLINIC - MEDICAL REPORT",
            "Patient Name: Meera | Age/Sex: 29Y/Female",
            "Hemoglobin 12.8 g/dL, WBC Count 14,100 cells/cumm, Chest X-ray mild infiltrate.",
            "Clinical Impression: Acute respiratory infection.",
            "Rx: Tab Azithromycin 500mg OD x 5 days, Tab Paracetamol 650mg SOS.",
        ]
    )

    ext = extract_text_from_bytes(pdf_bytes, "Patient_Report.pdf", enable_ocr=False)
    assert ext.success

    clf = DocumentClassifier()
    pred = clf.predict(ext.text)
    assert pred.folder_category == "Medical"
    assert pred.display_category == "Medical"

    save_res = save_document_to_category(
        file_bytes=pdf_bytes,
        original_filename="Patient_Report.pdf",
        category=pred.folder_category,
        base_classified_dir=tmp_path,
    )
    expected_file = tmp_path / "Medical" / "Patient_Report.pdf"
    assert save_res.saved_path == expected_file
    assert expected_file.is_file()
    assert expected_file.read_bytes() == pdf_bytes

    csv_path = tmp_path / "results.csv"
    row = record_classification_result(
        original_filename="Patient_Report.pdf",
        save_result=save_res,
        display_category=pred.display_category,
        confidence=pred.confidence,
        needs_review=pred.needs_review,
        language=pred.language_detected,
        extraction_method=ext.extraction_method,
        file_size_bytes=len(pdf_bytes),
        extracted_text=ext.text,
        results_csv_path=csv_path,
    )
    assert row["folder_name"] == "Medical"
    assert csv_path.is_file()
