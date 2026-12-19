"""Safe filename sanitization, folder creation, and automatic document organization."""

from __future__ import annotations

import csv
import hashlib
import os
import re
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from utils.config import (
    BASE_DIR,
    CATEGORIES,
    CATEGORY_FOLDER_MAP,
    CLASSIFIED_DIR,
    FOLDER_TO_CATEGORY_MAP,
    RESULTS_CSV_PATH,
    RESULTS_DIR,
    UPLOADS_DIR,
    UPLOADS_LOG_PATH,
)

WINDOWS_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
}

INVALID_FILENAME_CHARS_REGEX = re.compile(r'[<>:"/\\|?*\x00-\x1f]')

RESULTS_COLUMNS = [
    "id",
    "original_filename",
    "saved_filename",
    "predicted_category",
    "display_category",
    "folder_name",
    "confidence",
    "needs_review",
    "language",
    "extraction_method",
    "file_size_bytes",
    "file_sha256",
    "saved_path",
    "relative_path",
    "text_snippet",
    "timestamp",
]

UPLOADS_COLUMNS = [
    "upload_id",
    "original_filename",
    "staged_filename",
    "staged_path",
    "file_size_bytes",
    "file_sha256",
    "timestamp",
]


@dataclass
class SaveResult:
    """Metadata returned when saving a document into its target category folder."""

    saved_path: Path
    relative_path: str
    saved_filename: str
    category: str
    folder_name: str
    was_duplicate_renamed: bool
    file_sha256: str


def sanitize_filename(filename: str, max_stem_length: int = 160) -> str:
    """Sanitize an uploaded filename to prevent path traversal and invalid OS characters.

    Preserves safe original Unicode characters (including Tamil, spaces, hyphens, parentheses)
    while stripping directory components, control chars, and Windows reserved device names.
    """
    raw_name = Path(filename or "document").name
    raw_name = raw_name.replace("\x00", "")

    stem = Path(raw_name).stem
    suffix = Path(raw_name).suffix.lower()

    # Strip invalid filesystem characters from stem and suffix
    clean_stem = INVALID_FILENAME_CHARS_REGEX.sub("_", stem).strip(" .")
    clean_suffix = INVALID_FILENAME_CHARS_REGEX.sub("", suffix)

    if not clean_stem:
        clean_stem = "document"

    if clean_stem.upper() in WINDOWS_RESERVED_NAMES:
        clean_stem = f"{clean_stem}_file"

    if len(clean_stem) > max_stem_length:
        clean_stem = clean_stem[:max_stem_length].rstrip(" .")

    return f"{clean_stem}{clean_suffix}"


def ensure_category_folders(base_classified_dir: Path = CLASSIFIED_DIR) -> Dict[str, Path]:
    """Create Classified_Documents/ and all category subfolders if they do not exist."""
    base_classified_dir.mkdir(parents=True, exist_ok=True)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    folder_paths: Dict[str, Path] = {}
    for category in CATEGORIES:
        folder_name = CATEGORY_FOLDER_MAP[category]
        target_dir = base_classified_dir / folder_name
        target_dir.mkdir(parents=True, exist_ok=True)
        folder_paths[category] = target_dir
    return folder_paths


def get_unique_target_path(target_dir: Path, sanitized_filename: str) -> tuple[Path, bool]:
    """Return a non-overwriting path inside target_dir, adding ' (1)', ' (2)', etc. on collision."""
    candidate = target_dir / sanitized_filename
    if not candidate.exists():
        return candidate, False

    stem = Path(sanitized_filename).stem
    suffix = Path(sanitized_filename).suffix
    counter = 1
    while True:
        numbered_name = f"{stem} ({counter}){suffix}"
        candidate = target_dir / numbered_name
        if not candidate.exists():
            return candidate, True
        counter += 1


def compute_sha256(file_bytes: bytes) -> str:
    """Compute SHA-256 hex digest of raw document bytes."""
    return hashlib.sha256(file_bytes).hexdigest()


def stage_uploaded_file(file_bytes: bytes, original_filename: str) -> tuple[Path, str]:
    """Save an unmodified copy of an uploaded file into uploads/ without overwriting."""
    ensure_category_folders()
    safe_name = sanitize_filename(original_filename)
    target_path, _ = get_unique_target_path(UPLOADS_DIR, safe_name)
    target_path.write_bytes(file_bytes)
    sha256 = compute_sha256(file_bytes)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    upload_id = f"UPL-{datetime.now().strftime('%Y%m%d%H%M%S')}-{sha256[:8]}"

    file_exists = UPLOADS_LOG_PATH.is_file() and UPLOADS_LOG_PATH.stat().st_size > 0
    with open(UPLOADS_LOG_PATH, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=UPLOADS_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(
            {
                "upload_id": upload_id,
                "original_filename": Path(original_filename).name,
                "staged_filename": target_path.name,
                "staged_path": str(target_path),
                "file_size_bytes": len(file_bytes),
                "file_sha256": sha256,
                "timestamp": timestamp,
            }
        )

    return target_path, upload_id


def save_document_to_category(
    file_bytes: bytes,
    original_filename: str,
    category: str,
    base_classified_dir: Path = CLASSIFIED_DIR,
) -> SaveResult:
    """Save original uploaded document bytes unchanged into Classified_Documents/<Category>/."""
    ensure_category_folders(base_classified_dir)

    canonical_category = category if category in CATEGORY_FOLDER_MAP else "Others"
    folder_name = CATEGORY_FOLDER_MAP[canonical_category]
    target_dir = base_classified_dir / folder_name
    target_dir.mkdir(parents=True, exist_ok=True)

    safe_name = sanitize_filename(original_filename)
    target_path, was_renamed = get_unique_target_path(target_dir, safe_name)

    # Atomic-friendly write: write exact original bytes unchanged
    target_path.write_bytes(file_bytes)

    try:
        rel_path = str(target_path.relative_to(BASE_DIR)).replace("\\", "/")
    except ValueError:
        rel_path = str(target_path).replace("\\", "/")

    return SaveResult(
        saved_path=target_path,
        relative_path=rel_path,
        saved_filename=target_path.name,
        category=canonical_category,
        folder_name=folder_name,
        was_duplicate_renamed=was_renamed,
        file_sha256=compute_sha256(file_bytes),
    )


def record_classification_result(
    original_filename: str,
    save_result: SaveResult,
    display_category: str,
    confidence: Optional[float],
    needs_review: bool,
    language: str,
    extraction_method: str,
    file_size_bytes: int,
    extracted_text: str,
    results_csv_path: Path = RESULTS_CSV_PATH,
) -> Dict[str, object]:
    """Append a single classification record to results/classification_results.csv."""
    results_csv_path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    record_id = f"DOC-{datetime.now().strftime('%Y%m%d%H%M%S')}-{save_result.file_sha256[:8]}"

    # Keep a searchable plain-text snippet (up to 1500 chars, single-line normalized)
    snippet = re.sub(r"\s+", " ", (extracted_text or "")).strip()[:1500]

    row = {
        "id": record_id,
        "original_filename": Path(original_filename).name,
        "saved_filename": save_result.saved_filename,
        "predicted_category": save_result.category,
        "display_category": display_category,
        "folder_name": save_result.folder_name,
        "confidence": "" if confidence is None else round(float(confidence), 6),
        "needs_review": bool(needs_review),
        "language": language,
        "extraction_method": extraction_method,
        "file_size_bytes": int(file_size_bytes),
        "file_sha256": save_result.file_sha256,
        "saved_path": str(save_result.saved_path),
        "relative_path": save_result.relative_path,
        "text_snippet": snippet,
        "timestamp": timestamp,
    }

    file_exists = results_csv_path.is_file() and results_csv_path.stat().st_size > 0
    with open(results_csv_path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULTS_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

    return row


def load_classification_history(results_csv_path: Path = RESULTS_CSV_PATH) -> pd.DataFrame:
    """Load classification history CSV safely, returning an empty typed DataFrame if missing."""
    if not results_csv_path.is_file() or results_csv_path.stat().st_size == 0:
        return pd.DataFrame(columns=RESULTS_COLUMNS)
    try:
        df = pd.read_csv(results_csv_path, encoding="utf-8")
        for col in RESULTS_COLUMNS:
            if col not in df.columns:
                df[col] = ""
        return df[RESULTS_COLUMNS]
    except Exception:
        return pd.DataFrame(columns=RESULTS_COLUMNS)


def load_upload_history(uploads_log_path: Path = UPLOADS_LOG_PATH) -> pd.DataFrame:
    """Load upload log CSV safely."""
    if not uploads_log_path.is_file() or uploads_log_path.stat().st_size == 0:
        return pd.DataFrame(columns=UPLOADS_COLUMNS)
    try:
        df = pd.read_csv(uploads_log_path, encoding="utf-8")
        for col in UPLOADS_COLUMNS:
            if col not in df.columns:
                df[col] = ""
        return df[UPLOADS_COLUMNS]
    except Exception:
        return pd.DataFrame(columns=UPLOADS_COLUMNS)


def scan_classified_documents(base_classified_dir: Path = CLASSIFIED_DIR) -> List[Dict[str, object]]:
    """Inspect Classified_Documents/ on disk and reconcile with classification_results.csv.

    Ensures the UI always reflects actual files currently stored on the user's computer,
    even if files were manually added, moved, or removed.
    """
    ensure_category_folders(base_classified_dir)
    history_df = load_classification_history()

    history_by_path: Dict[str, dict] = {}
    if not history_df.empty:
        for _, row in history_df.iterrows():
            saved_p = str(row.get("saved_path", ""))
            if saved_p:
                history_by_path[os.path.normcase(os.path.abspath(saved_p))] = row.to_dict()

    records: List[Dict[str, object]] = []
    for category in CATEGORIES:
        folder_name = CATEGORY_FOLDER_MAP[category]
        folder_path = base_classified_dir / folder_name
        if not folder_path.is_dir():
            continue

        for item in sorted(folder_path.iterdir()):
            if not item.is_file() or item.name.startswith("."):
                continue

            norm_key = os.path.normcase(os.path.abspath(str(item)))
            hist = history_by_path.get(norm_key, {})

            stat = item.stat()
            modified_str = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
            try:
                rel_path = str(item.relative_to(BASE_DIR)).replace("\\", "/")
            except ValueError:
                rel_path = str(item).replace("\\", "/")

            raw_conf = hist.get("confidence", "")
            conf_val: Optional[float] = None
            if raw_conf != "" and pd.notna(raw_conf):
                try:
                    conf_val = float(raw_conf)
                except (TypeError, ValueError):
                    conf_val = None

            records.append(
                {
                    "filename": item.name,
                    "original_filename": hist.get("original_filename") or item.name,
                    "category": category,
                    "display_category": hist.get("display_category") or category,
                    "folder_name": folder_name,
                    "upload_date": hist.get("timestamp") or modified_str,
                    "confidence": conf_val,
                    "needs_review": bool(hist.get("needs_review", False)),
                    "language": hist.get("language") or "unknown",
                    "extraction_method": hist.get("extraction_method") or "On Disk",
                    "file_size_bytes": stat.st_size,
                    "saved_path": str(item),
                    "relative_path": rel_path,
                    "text_snippet": hist.get("text_snippet") or "",
                }
            )

    records.sort(key=lambda r: str(r["upload_date"]), reverse=True)
    return records


def get_category_counts(base_classified_dir: Path = CLASSIFIED_DIR) -> Dict[str, int]:
    """Return actual file counts per category from Classified_Documents/ on disk."""
    ensure_category_folders(base_classified_dir)
    counts = {cat: 0 for cat in CATEGORIES}
    for cat in CATEGORIES:
        folder_name = CATEGORY_FOLDER_MAP[cat]
        folder_path = base_classified_dir / folder_name
        if folder_path.is_dir():
            counts[cat] = sum(
                1 for p in folder_path.iterdir() if p.is_file() and not p.name.startswith(".")
            )
    return counts


def get_total_uploaded_count() -> int:
    """Count total uploaded files across uploads/ (excluding hidden placeholder files)."""
    ensure_category_folders()
    disk_uploads = sum(
        1 for p in UPLOADS_DIR.iterdir() if p.is_file() and not p.name.startswith(".")
    )
    upload_df = load_upload_history()
    classified_count = len(scan_classified_documents())
    return max(disk_uploads, len(upload_df), classified_count)
