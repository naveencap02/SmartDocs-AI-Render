"""NLP text cleaning, Unicode-safe tokenization, language detection, and preprocessing."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, List

import nltk

from utils.config import NLTK_DATA_DIR

# Ensure local project nltk_data directory is searched first for offline runs.
if str(NLTK_DATA_DIR) not in nltk.data.path:
    nltk.data.path.insert(0, str(NLTK_DATA_DIR))

# Comprehensive built-in fallback English stopwords so inference remains 100% functional
# offline even before NLTK corpora are downloaded.
FALLBACK_ENGLISH_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren", "arent", "as", "at", "be", "because", "been", "before",
    "being", "below", "between", "both", "but", "by", "can", "couldn", "couldnt",
    "did", "didn", "didnt", "do", "does", "doesn", "doesnt", "doing", "don", "dont",
    "down", "during", "each", "few", "for", "from", "further", "had", "hadn",
    "hadnt", "has", "hasn", "hasnt", "have", "haven", "havent", "having", "he",
    "her", "here", "hers", "herself", "him", "himself", "his", "how", "i", "if",
    "in", "into", "is", "isn", "isnt", "it", "its", "itself", "just", "ll", "m",
    "ma", "me", "mightn", "mightnt", "more", "most", "mustn", "mustnt", "my",
    "myself", "needn", "neednt", "no", "nor", "not", "now", "o", "of", "off",
    "on", "once", "only", "or", "other", "our", "ours", "ourselves", "out",
    "over", "own", "re", "s", "same", "shan", "shant", "she", "should", "shouldn",
    "shouldnt", "so", "some", "such", "t", "than", "that", "the", "their",
    "theirs", "them", "themselves", "then", "there", "these", "they", "this",
    "those", "through", "to", "too", "under", "until", "up", "ve", "very", "was",
    "wasn", "wasnt", "we", "were", "weren", "werent", "what", "when", "where",
    "which", "while", "who", "whom", "why", "will", "with", "won", "wont",
    "wouldn", "wouldnt", "y", "you", "your", "yours", "yourself", "yourselves",
}

# Common Tamil function words / stopwords preserved in NFC Unicode form.
TAMIL_STOPWORDS = {
    "மற்றும்", "அல்லது", "இது", "அது", "ஒரு", "என்ற", "உள்ள", "ஆகிய",
    "என", "என்று", "இந்த", "அந்த", "இதன்", "அதன்", "மேலும்", "ஆனால்",
    "எனவே", "பின்னர்", "முன்னர்", "உள்ளது", "இல்லை", "அவர்", "இவர்",
    "நான்", "நாம்", "நீங்கள்", "அவர்கள்", "எமது", "உமது", "கொண்டு", "செய்ய",
    "வேண்டும்", "மட்டும்", "வரை", "மூலம்", "பற்றி", "குறித்து", "ஆகும்",
}

# Regex preserving both ASCII alphanumeric words and full Tamil Unicode words
# (including vowel signs/virama combining marks in block U+0B80..U+0BFF).
TOKEN_REGEX = re.compile(r"[a-zA-Z][a-zA-Z0-9_]*|[\u0B80-\u0BFF]+")
TAMIL_CHAR_REGEX = re.compile(r"[\u0B80-\u0BFF]")
LATIN_CHAR_REGEX = re.compile(r"[A-Za-z]")
URL_REGEX = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
EMAIL_REGEX = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
WHITESPACE_REGEX = re.compile(r"\s+")


@dataclass
class PreprocessingResult:
    """Structured NLP preprocessing output."""

    cleaned_text: str
    tokens: List[str]
    token_count: int
    language: str
    original_char_count: int
    cleaned_char_count: int


def ensure_nltk_resources(download_if_missing: bool = False) -> Dict[str, bool]:
    """Check availability of required NLTK corpora, optionally downloading them locally.

    During normal web app inference, ``download_if_missing`` stays ``False`` so no
    unexpected network requests occur. ``train.py`` sets ``download_if_missing=True``
    during offline setup/training.
    """
    resources = {
        "stopwords": "corpora/stopwords",
        "wordnet": "corpora/wordnet",
        "omw-1.4": "corpora/omw-1.4",
    }
    status: Dict[str, bool] = {}
    NLTK_DATA_DIR.mkdir(parents=True, exist_ok=True)

    for pkg_name, resource_path in resources.items():
        try:
            nltk.data.find(resource_path)
            status[pkg_name] = True
        except LookupError:
            if download_if_missing:
                try:
                    downloaded = nltk.download(
                        pkg_name,
                        download_dir=str(NLTK_DATA_DIR),
                        quiet=True,
                    )
                    status[pkg_name] = bool(downloaded)
                except Exception:
                    status[pkg_name] = False
            else:
                status[pkg_name] = False
    return status


def _get_english_stopwords() -> set[str]:
    """Load NLTK English stopwords if available locally, otherwise use built-in fallback."""
    try:
        from nltk.corpus import stopwords

        return set(stopwords.words("english")) | FALLBACK_ENGLISH_STOPWORDS
    except LookupError:
        return set(FALLBACK_ENGLISH_STOPWORDS)


def _get_lemmatizer():
    """Return WordNetLemmatizer if wordnet corpus is locally available, else None."""
    try:
        nltk.data.find("corpora/wordnet")
        from nltk.stem import WordNetLemmatizer

        lemmatizer = WordNetLemmatizer()
        # Probe once to guarantee corpus zip/files load cleanly
        lemmatizer.lemmatize("documents")
        return lemmatizer
    except Exception:
        return None


def detect_language(text: str) -> str:
    """Detect whether document text is English ('en'), Tamil ('ta'), mixed ('ta-en'), or 'unknown'."""
    if not text or not text.strip():
        return "unknown"

    tamil_count = len(TAMIL_CHAR_REGEX.findall(text))
    latin_count = len(LATIN_CHAR_REGEX.findall(text))

    if tamil_count == 0 and latin_count == 0:
        return "unknown"
    if tamil_count > 0 and latin_count == 0:
        return "ta"
    if tamil_count >= 3 and latin_count >= 3:
        total = tamil_count + latin_count
        if tamil_count / total >= 0.75:
            return "ta"
        if latin_count / total >= 0.85:
            return "en"
        return "ta-en"
    if tamil_count > latin_count:
        return "ta"
    return "en"


def clean_text(text: str) -> str:
    """Normalize Unicode, strip URLs/emails/control characters, and normalize whitespace."""
    if not text:
        return ""
    normalized = unicodedata.normalize("NFC", text)
    normalized = URL_REGEX.sub(" ", normalized)
    normalized = EMAIL_REGEX.sub(" ", normalized)
    # Remove non-printable control characters while keeping standard whitespace
    normalized = "".join(
        ch if (ch.isprintable() or ch in "\n\t ") else " " for ch in normalized
    )
    normalized = WHITESPACE_REGEX.sub(" ", normalized).strip()
    return normalized


def preprocess_with_stats(text: str) -> PreprocessingResult:
    """Clean, tokenize (English + Tamil Unicode), remove stopwords, and lemmatize."""
    original_char_count = len(text or "")
    cleaned = clean_text(text)
    language = detect_language(cleaned)

    en_stopwords = _get_english_stopwords()
    lemmatizer = _get_lemmatizer()

    raw_tokens = TOKEN_REGEX.findall(cleaned)
    processed_tokens: List[str] = []

    for tok in raw_tokens:
        if TAMIL_CHAR_REGEX.search(tok):
            if len(tok) >= 2 and tok not in TAMIL_STOPWORDS:
                processed_tokens.append(tok)
        else:
            lower_tok = tok.lower()
            if len(lower_tok) < 2 or lower_tok in en_stopwords:
                continue
            if lemmatizer is not None and lower_tok.isalpha():
                lower_tok = lemmatizer.lemmatize(lower_tok)
                if lower_tok in en_stopwords or len(lower_tok) < 2:
                    continue
            processed_tokens.append(lower_tok)

    final_text = " ".join(processed_tokens)
    return PreprocessingResult(
        cleaned_text=final_text,
        tokens=processed_tokens,
        token_count=len(processed_tokens),
        language=language,
        original_char_count=original_char_count,
        cleaned_char_count=len(final_text),
    )


def preprocess_text(text: str) -> str:
    """Return normalized space-joined NLP tokens ready for TF-IDF vectorization."""
    return preprocess_with_stats(text).cleaned_text
