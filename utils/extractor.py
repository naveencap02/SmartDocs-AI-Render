"""Document text extraction for PDF (PyMuPDF + optional local Tesseract OCR), DOCX, and TXT."""

from __future__ import annotations

import io
import os
import shutil
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import docx
from docx.opc.exceptions import PackageNotFoundError
try:
    import pymupdf as fitz  # PyMuPDF modern import
except ImportError:  # pragma: no cover
    import fitz
from PIL import Image
import pytesseract

from utils.config import (
    ALLOWED_EXTENSIONS,
    DEFAULT_OCR_LANGUAGE,
    MAX_FILE_SIZE_BYTES,
    MAX_FILE_SIZE_MB,
    MIN_PDF_TEXT_CHARS,
    OCR_DPI,
)
from utils.preprocessing import detect_language


TESSERACT_INSTALL_GUIDE = (
    "Scanned PDF detected (no selectable embedded text). "
    "OCR is optional and requires the Tesseract binary:\n\n"
    "**On Linux / Cloud (Docker or Debian/Ubuntu):**\n"
    "Install `tesseract-ocr` (and `tesseract-ocr-tam` for Tamil support) using `apt-get install -y tesseract-ocr`.\n\n"
    "**On Windows (Local):**\n"
    "1. Download the free open-source Tesseract OCR Windows installer (UB Mannheim build).\n"
    "2. Run the installer (select 'Additional language data -> Tamil' if Tamil OCR is needed).\n"
    "3. Add `C:\\Program Files\\Tesseract-OCR` to your Windows System PATH.\n"
    "4. Restart the terminal and Streamlit app."
)


@dataclass
class ExtractionResult:
    """Result returned by document extraction routines."""

    success: bool
    text: str = ""
    filename: str = ""
    file_extension: str = ""
    file_size_bytes: int = 0
    page_count: int = 0
    extraction_method: str = ""
    is_scanned: bool = False
    ocr_used: bool = False
    ocr_available: bool = False
    language_detected: str = "unknown"
    warnings: List[str] = field(default_factory=list)
    error_message: Optional[str] = None


def find_tesseract_executable() -> Optional[str]:
    """Locate local Tesseract OCR binary on Windows/PATH without external network calls."""
    which_path = shutil.which("tesseract")
    if which_path:
        return which_path

    candidate_paths = [
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Tesseract-OCR" / "tesseract.exe",
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Tesseract-OCR" / "tesseract.exe",
        Path.home() / "AppData" / "Local" / "Programs" / "Tesseract-OCR" / "tesseract.exe",
        Path.home() / "AppData" / "Local" / "Tesseract-OCR" / "tesseract.exe",
    ]
    for path in candidate_paths:
        if path.is_file():
            return str(path)
    return None


def get_available_ocr_languages() -> List[str]:
    """Return locally installed Tesseract languages if Tesseract is present."""
    exe = find_tesseract_executable()
    if not exe:
        return []
    pytesseract.pytesseract.tesseract_cmd = exe
    try:
        return sorted(pytesseract.get_languages(config=""))
    except Exception:
        return []


def _resolve_ocr_language(requested_lang: str, available_langs: List[str]) -> tuple[str, Optional[str]]:
    """Resolve requested OCR language against installed Tesseract traineddata packs."""
    if not available_langs:
        return requested_lang, None

    requested_parts = [part.strip() for part in requested_lang.split("+") if part.strip()]
    valid_parts = [part for part in requested_parts if part in available_langs]
    missing_parts = [part for part in requested_parts if part not in available_langs]

    if valid_parts:
        resolved = "+".join(valid_parts)
        warning = None
        if missing_parts:
            warning = (
                f"Tesseract language pack(s) {missing_parts} not installed locally; "
                f"fell back to '{resolved}'."
            )
        return resolved, warning

    if "eng" in available_langs:
        return "eng", (
            f"Requested OCR language '{requested_lang}' is not installed locally; "
            "fell back to 'eng'."
        )
    return available_langs[0], (
        f"Requested OCR language '{requested_lang}' is not installed locally; "
        f"fell back to '{available_langs[0]}'."
    )


def _extract_pdf_bytes(
    file_bytes: bytes,
    filename: str,
    enable_ocr: bool = True,
    ocr_lang: str = DEFAULT_OCR_LANGUAGE,
) -> ExtractionResult:
    """Extract text from PDF bytes using PyMuPDF, with optional local Tesseract OCR fallback."""
    warnings: List[str] = []
    tesseract_exe = find_tesseract_executable()
    ocr_available = tesseract_exe is not None

    if b"%PDF" not in file_bytes[:1024]:
        return ExtractionResult(
            success=False,
            filename=filename,
            file_extension=".pdf",
            file_size_bytes=len(file_bytes),
            ocr_available=ocr_available,
            error_message="Invalid or corrupted PDF file (missing %PDF header).",
        )

    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        return ExtractionResult(
            success=False,
            filename=filename,
            file_extension=".pdf",
            file_size_bytes=len(file_bytes),
            ocr_available=ocr_available,
            error_message=f"Could not open PDF (the file may be corrupted): {exc}",
        )

    try:
        if doc.is_encrypted:
            # Try empty password for owner-restricted PDFs without user password
            if not doc.authenticate(""):
                return ExtractionResult(
                    success=False,
                    filename=filename,
                    file_extension=".pdf",
                    file_size_bytes=len(file_bytes),
                    page_count=len(doc),
                    ocr_available=ocr_available,
                    error_message="PDF is password-protected. Please upload an unlocked PDF.",
                )

        page_count = len(doc)
        if page_count == 0:
            return ExtractionResult(
                success=False,
                filename=filename,
                file_extension=".pdf",
                file_size_bytes=len(file_bytes),
                page_count=0,
                ocr_available=ocr_available,
                error_message="The PDF contains zero pages.",
            )

        page_texts: List[str] = []
        total_images = 0
        for page in doc:
            page_texts.append(page.get_text("text") or "")
            total_images += len(page.get_images())

        combined_text = "\n".join(page_texts).strip()
        if len(combined_text) >= MIN_PDF_TEXT_CHARS:
            return ExtractionResult(
                success=True,
                text=combined_text,
                filename=filename,
                file_extension=".pdf",
                file_size_bytes=len(file_bytes),
                page_count=page_count,
                extraction_method="PyMuPDF (Direct Text)",
                is_scanned=False,
                ocr_used=False,
                ocr_available=ocr_available,
                language_detected=detect_language(combined_text),
                warnings=warnings,
            )

        # Little or no selectable text found: treat as scanned/image PDF
        is_scanned = total_images > 0 or len(combined_text) < MIN_PDF_TEXT_CHARS
        if not enable_ocr:
            if combined_text:
                warnings.append("PDF has minimal selectable text and OCR is disabled.")
                return ExtractionResult(
                    success=True,
                    text=combined_text,
                    filename=filename,
                    file_extension=".pdf",
                    file_size_bytes=len(file_bytes),
                    page_count=page_count,
                    extraction_method="PyMuPDF (Minimal Text, OCR Disabled)",
                    is_scanned=is_scanned,
                    ocr_used=False,
                    ocr_available=ocr_available,
                    language_detected=detect_language(combined_text),
                    warnings=warnings,
                )
            return ExtractionResult(
                success=False,
                filename=filename,
                file_extension=".pdf",
                file_size_bytes=len(file_bytes),
                page_count=page_count,
                is_scanned=True,
                ocr_used=False,
                ocr_available=ocr_available,
                error_message="No selectable text found in PDF and OCR is disabled.",
            )

        if not tesseract_exe:
            if combined_text:
                warnings.append(
                    "Minimal selectable text found and local Tesseract OCR is not installed."
                )
                return ExtractionResult(
                    success=True,
                    text=combined_text,
                    filename=filename,
                    file_extension=".pdf",
                    file_size_bytes=len(file_bytes),
                    page_count=page_count,
                    extraction_method="PyMuPDF (Partial Text)",
                    is_scanned=True,
                    ocr_used=False,
                    ocr_available=False,
                    language_detected=detect_language(combined_text),
                    warnings=warnings,
                )
            return ExtractionResult(
                success=False,
                filename=filename,
                file_extension=".pdf",
                file_size_bytes=len(file_bytes),
                page_count=page_count,
                is_scanned=True,
                ocr_used=False,
                ocr_available=False,
                error_message=TESSERACT_INSTALL_GUIDE,
            )

        # Run local Tesseract OCR on rendered pages
        pytesseract.pytesseract.tesseract_cmd = tesseract_exe
        available_langs = get_available_ocr_languages()
        resolved_lang, lang_warn = _resolve_ocr_language(ocr_lang, available_langs)
        if lang_warn:
            warnings.append(lang_warn)

        ocr_pages: List[str] = []
        for idx, page in enumerate(doc):
            try:
                pix = page.get_pixmap(dpi=OCR_DPI)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                ocr_text = pytesseract.image_to_string(img, lang=resolved_lang)
                if ocr_text.strip():
                    ocr_pages.append(ocr_text.strip())
            except Exception as ocr_exc:
                warnings.append(f"OCR warning on page {idx + 1}: {ocr_exc}")

        final_ocr_text = "\n\n".join(ocr_pages).strip()
        if not final_ocr_text:
            if combined_text:
                return ExtractionResult(
                    success=True,
                    text=combined_text,
                    filename=filename,
                    file_extension=".pdf",
                    file_size_bytes=len(file_bytes),
                    page_count=page_count,
                    extraction_method="PyMuPDF (Fallback Minimal Text)",
                    is_scanned=True,
                    ocr_used=True,
                    ocr_available=True,
                    language_detected=detect_language(combined_text),
                    warnings=warnings,
                )
            return ExtractionResult(
                success=False,
                filename=filename,
                file_extension=".pdf",
                file_size_bytes=len(file_bytes),
                page_count=page_count,
                is_scanned=True,
                ocr_used=True,
                ocr_available=True,
                warnings=warnings,
                error_message="Scanned PDF could not be read: OCR produced no text.",
            )

        return ExtractionResult(
            success=True,
            text=final_ocr_text,
            filename=filename,
            file_extension=".pdf",
            file_size_bytes=len(file_bytes),
            page_count=page_count,
            extraction_method=f"PyMuPDF + Tesseract OCR ({resolved_lang})",
            is_scanned=True,
            ocr_used=True,
            ocr_available=True,
            language_detected=detect_language(final_ocr_text),
            warnings=warnings,
        )
    finally:
        doc.close()


def _extract_docx_bytes(file_bytes: bytes, filename: str) -> ExtractionResult:
    """Extract paragraphs, tables, and headers/footers from DOCX bytes."""
    if not file_bytes.startswith(b"PK\x03\x04"):
        return ExtractionResult(
            success=False,
            filename=filename,
            file_extension=".docx",
            file_size_bytes=len(file_bytes),
            error_message="Invalid or corrupted DOCX file (not a valid OOXML archive).",
        )

    try:
        document = docx.Document(io.BytesIO(file_bytes))
    except (PackageNotFoundError, zipfile.BadZipFile, ValueError, KeyError) as exc:
        return ExtractionResult(
            success=False,
            filename=filename,
            file_extension=".docx",
            file_size_bytes=len(file_bytes),
            error_message=f"Could not parse DOCX file: {exc}",
        )
    except Exception as exc:
        return ExtractionResult(
            success=False,
            filename=filename,
            file_extension=".docx",
            file_size_bytes=len(file_bytes),
            error_message=f"Unexpected DOCX extraction error: {exc}",
        )

    chunks: List[str] = []

    for section in document.sections:
        for hdr_para in section.header.paragraphs:
            if hdr_para.text.strip():
                chunks.append(hdr_para.text.strip())

    for para in document.paragraphs:
        if para.text.strip():
            chunks.append(para.text.strip())

    for table in document.tables:
        for row in table.rows:
            row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_cells:
                # Preserve row structure cleanly without duplicate merged-cell text runs
                deduped = list(dict.fromkeys(row_cells))
                chunks.append(" | ".join(deduped))

    for section in document.sections:
        for ftr_para in section.footer.paragraphs:
            if ftr_para.text.strip():
                chunks.append(ftr_para.text.strip())

    extracted = "\n".join(chunks).strip()
    if not extracted:
        return ExtractionResult(
            success=False,
            filename=filename,
            file_extension=".docx",
            file_size_bytes=len(file_bytes),
            page_count=1,
            extraction_method="python-docx",
            error_message="The DOCX document contains no readable text.",
        )

    return ExtractionResult(
        success=True,
        text=extracted,
        filename=filename,
        file_extension=".docx",
        file_size_bytes=len(file_bytes),
        page_count=max(1, len(document.sections)),
        extraction_method="python-docx (Paragraphs & Tables)",
        language_detected=detect_language(extracted),
    )


def _extract_txt_bytes(file_bytes: bytes, filename: str) -> ExtractionResult:
    """Extract text from TXT bytes safely using UTF-8 with local encoding fallbacks."""
    # Reject raw binary payloads disguised as .txt (unless UTF-16 BOM is present)
    has_utf16_bom = file_bytes.startswith((b"\xff\xfe", b"\xfe\xff"))
    if b"\x00" in file_bytes[:2048] and not has_utf16_bom:
        return ExtractionResult(
            success=False,
            filename=filename,
            file_extension=".txt",
            file_size_bytes=len(file_bytes),
            error_message="File appears to contain binary data rather than plain text.",
        )

    encodings = ["utf-8-sig", "utf-8", "utf-16", "cp1252", "latin-1"]
    decoded_text = None
    used_encoding = ""

    for enc in encodings:
        try:
            decoded_text = file_bytes.decode(enc)
            used_encoding = enc
            break
        except UnicodeDecodeError:
            continue

    if decoded_text is None:
        return ExtractionResult(
            success=False,
            filename=filename,
            file_extension=".txt",
            file_size_bytes=len(file_bytes),
            error_message="Unable to decode text file with supported character encodings.",
        )

    stripped = decoded_text.strip()
    if not stripped:
        return ExtractionResult(
            success=False,
            filename=filename,
            file_extension=".txt",
            file_size_bytes=len(file_bytes),
            extraction_method=f"Python Text Reader ({used_encoding})",
            error_message="The text file is empty.",
        )

    return ExtractionResult(
        success=True,
        text=stripped,
        filename=filename,
        file_extension=".txt",
        file_size_bytes=len(file_bytes),
        page_count=1,
        extraction_method=f"Python Text Reader ({used_encoding})",
        language_detected=detect_language(stripped),
    )


def extract_text_from_bytes(
    file_bytes: bytes,
    filename: str,
    enable_ocr: bool = True,
    ocr_lang: str = DEFAULT_OCR_LANGUAGE,
) -> ExtractionResult:
    """Validate file extension/size and extract text from uploaded bytes."""
    ext = Path(filename).suffix.lower()
    size_bytes = len(file_bytes or b"")

    if ext not in ALLOWED_EXTENSIONS:
        return ExtractionResult(
            success=False,
            filename=filename,
            file_extension=ext,
            file_size_bytes=size_bytes,
            error_message=(
                f"Unsupported file format '{ext or 'unknown'}'. "
                f"Allowed formats: {', '.join(sorted(ALLOWED_EXTENSIONS))}."
            ),
        )

    if size_bytes == 0:
        return ExtractionResult(
            success=False,
            filename=filename,
            file_extension=ext,
            file_size_bytes=0,
            error_message="The uploaded file is empty (0 bytes).",
        )

    if size_bytes > MAX_FILE_SIZE_BYTES:
        return ExtractionResult(
            success=False,
            filename=filename,
            file_extension=ext,
            file_size_bytes=size_bytes,
            error_message=(
                f"File exceeds the maximum allowed size of {MAX_FILE_SIZE_MB} MB "
                f"({size_bytes / (1024 * 1024):.2f} MB uploaded)."
            ),
        )

    if ext == ".pdf":
        return _extract_pdf_bytes(file_bytes, filename, enable_ocr=enable_ocr, ocr_lang=ocr_lang)
    if ext == ".docx":
        return _extract_docx_bytes(file_bytes, filename)
    return _extract_txt_bytes(file_bytes, filename)


def extract_text_from_file(
    file_path: str | Path,
    enable_ocr: bool = True,
    ocr_lang: str = DEFAULT_OCR_LANGUAGE,
) -> ExtractionResult:
    """Read a local file safely and extract its text."""
    path = Path(file_path)
    if not path.is_file():
        return ExtractionResult(
            success=False,
            filename=path.name,
            file_extension=path.suffix.lower(),
            error_message=f"File not found: {path}",
        )

    try:
        file_bytes = path.read_bytes()
    except OSError as exc:
        return ExtractionResult(
            success=False,
            filename=path.name,
            file_extension=path.suffix.lower(),
            error_message=f"Failed to read file: {exc}",
        )

    return extract_text_from_bytes(
        file_bytes=file_bytes,
        filename=path.name,
        enable_ocr=enable_ocr,
        ocr_lang=ocr_lang,
    )
