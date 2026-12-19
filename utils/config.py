"""Central configuration for SmartDocs AI."""

import sys
from pathlib import Path

APP_NAME = "SmartDocs AI"
APP_TITLE = "Smart Document Classification & Automatic Folder Organization"
APP_VERSION = "1.0.0"

# PyInstaller frozen support:
# - BUNDLE_DIR holds read-only bundled assets inside _MEIPASS (or project root normally)
# - BASE_DIR holds persistent user data folders alongside the .exe (or project root normally)
IS_FROZEN = getattr(sys, "frozen", False)
BUNDLE_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
BASE_DIR = Path(sys.executable).resolve().parent if IS_FROZEN else Path(__file__).resolve().parent.parent


def _resolve_read_dir(folder_name: str) -> Path:
    """Prefer an external folder next to the EXE if present, else use bundled assets."""
    external = BASE_DIR / folder_name
    if external.exists():
        return external
    return BUNDLE_DIR / folder_name


def resolve_dataset_path() -> Path:
    external = BASE_DIR / "dataset" / "dataset.csv"
    if external.is_file():
        return external
    return BUNDLE_DIR / "dataset" / "dataset.csv"


def resolve_model_path() -> Path:
    external = BASE_DIR / "model" / "document_model.pkl"
    if external.is_file() or not IS_FROZEN:
        return external
    return BUNDLE_DIR / "model" / "document_model.pkl"


def resolve_metrics_path() -> Path:
    external = BASE_DIR / "model" / "model_metrics.json"
    if external.is_file() or not IS_FROZEN:
        return external
    return BUNDLE_DIR / "model" / "model_metrics.json"


# Core project directories (uploads/Classified_Documents/results always persist at BASE_DIR)
DATASET_DIR = _resolve_read_dir("dataset")
MODEL_DIR = BASE_DIR / "model"
UPLOADS_DIR = BASE_DIR / "uploads"
CLASSIFIED_DIR = BASE_DIR / "Classified_Documents"
RESULTS_DIR = BASE_DIR / "results"
SAMPLES_DIR = _resolve_read_dir("samples")
NLTK_DATA_DIR = _resolve_read_dir("nltk_data")

# Key file paths
DATASET_PATH = resolve_dataset_path()
MODEL_PATH = resolve_model_path()
METRICS_PATH = resolve_metrics_path()
RESULTS_CSV_PATH = RESULTS_DIR / "classification_results.csv"
UPLOADS_LOG_PATH = RESULTS_DIR / "upload_history.csv"

# Supported categories in canonical order
CATEGORIES = [
    "Resume",
    "Invoice",
    "Medical",
    "Research",
    "Legal",
    "Certificate",
    "Bank Statement",
    "ID Proof",
    "Education",
    "Others",
]

# Mapping from canonical category name to safe folder name under Classified_Documents/
CATEGORY_FOLDER_MAP = {
    "Resume": "Resume",
    "Invoice": "Invoice",
    "Medical": "Medical",
    "Research": "Research",
    "Legal": "Legal",
    "Certificate": "Certificate",
    "Bank Statement": "Bank_Statement",
    "ID Proof": "ID_Proof",
    "Education": "Education",
    "Others": "Others",
}

FOLDER_TO_CATEGORY_MAP = {v: k for k, v in CATEGORY_FOLDER_MAP.items()}

CATEGORY_META = {
    "Resume": {
        "icon": "📄",
        "color": "#2563EB",
        "description": "CVs, resumes, career profiles, work histories",
    },
    "Invoice": {
        "icon": "🧾",
        "color": "#0EA5E9",
        "description": "Bills, tax invoices, purchase orders, receipts",
    },
    "Medical": {
        "icon": "🏥",
        "color": "#10B981",
        "description": "Lab reports, prescriptions, discharge summaries",
    },
    "Research": {
        "icon": "🔬",
        "color": "#6366F1",
        "description": "Academic papers, abstracts, IEEE/journal manuscripts",
    },
    "Legal": {
        "icon": "⚖️",
        "color": "#475569",
        "description": "Contracts, NDAs, court notices, legal agreements",
    },
    "Certificate": {
        "icon": "🏅",
        "color": "#F59E0B",
        "description": "Course completion, merit, achievement & award certificates",
    },
    "Bank Statement": {
        "icon": "🏦",
        "color": "#0284C7",
        "description": "Account statements, passbooks, transaction summaries",
    },
    "ID Proof": {
        "icon": "🪪",
        "color": "#7C3AED",
        "description": "Passports, driver licenses, national IDs, KYC cards",
    },
    "Education": {
        "icon": "🎓",
        "color": "#14B8A6",
        "description": "Marksheets, transcripts, syllabi, bonafide & admission letters",
    },
    "Others": {
        "icon": "📁",
        "color": "#64748B",
        "description": "General documents or items flagged for manual review",
    },
}

# Upload & Security Constraints
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}
MAX_FILE_SIZE_MB = 25
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

# Classification Confidence & Fallback Settings
NEEDS_REVIEW_LABEL = "Others / Needs Review"
CONFIDENCE_THRESHOLD = 0.42
MIN_EXTRACTED_TOKENS = 4

# OCR fallback threshold: if PDF has fewer characters than this, inspect for scanned pages
MIN_PDF_TEXT_CHARS = 30
OCR_DPI = 200
DEFAULT_OCR_LANGUAGE = "eng"
SUPPORTED_OCR_LANGUAGES = ["eng", "tam", "eng+tam"]
