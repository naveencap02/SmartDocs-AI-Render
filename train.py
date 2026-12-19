"""Complete NLP & Machine Learning training pipeline for SmartDocs AI.

Pipeline steps:
1. Load labeled dataset from dataset/dataset.csv
2. Validate schema, categories, and remove exact/normalized duplicates (no data leakage)
3. Clean text and apply Unicode-safe NLP preprocessing (English + Tamil ready)
4. Stratified train/test split (with explicit zero-overlap assertion)
5. Fit TF-IDF Vectorizer + Platt-Calibrated Linear SVM (LinearSVC) strictly on training split
6. Evaluate on held-out test split + 5-fold stratified cross-validation
7. Save trained model bundle via Joblib and real evaluation metrics JSON
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from utils.config import (
    BASE_DIR,
    CATEGORIES,
    CONFIDENCE_THRESHOLD,
    DATASET_PATH,
    METRICS_PATH,
    MODEL_DIR,
    MODEL_PATH,
    resolve_dataset_path,
)
from utils.organizer import ensure_category_folders
from utils.preprocessing import detect_language, ensure_nltk_resources, preprocess_text


def build_pipeline(cv_folds: int = 5) -> Pipeline:
    """Construct TF-IDF + Calibrated Linear SVM pipeline."""
    # Note: preprocess_text() already lowercases Latin tokens, removes stopwords,
    # lemmatizes English words, and preserves full Tamil Unicode blocks.
    tfidf = TfidfVectorizer(
        lowercase=False,
        token_pattern=r"[a-zA-Z0-9_]+|[\u0B80-\u0BFF]+",
        ngram_range=(1, 2),
        max_features=15000,
        min_df=2,
        max_df=0.90,
        sublinear_tf=True,
    )
    linear_svm = LinearSVC(
        C=1.0,
        class_weight="balanced",
        random_state=42,
        max_iter=5000,
    )
    calibrated_svm = CalibratedClassifierCV(
        estimator=linear_svm,
        method="sigmoid",
        cv=cv_folds,
    )
    return Pipeline([("tfidf", tfidf), ("clf", calibrated_svm)])


def load_and_validate_dataset(dataset_path: Path = DATASET_PATH) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Load dataset CSV, validate labels, and deduplicate before splitting."""
    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Dataset file not found at '{dataset_path}'. "
            "Run `python dataset/build_starter_dataset.py` or provide dataset/dataset.csv."
        )

    df = pd.read_csv(dataset_path, encoding="utf-8")
    if "text" not in df.columns or "category" not in df.columns:
        raise ValueError("dataset.csv must contain at least 'text' and 'category' columns.")

    initial_rows = len(df)
    df = df.dropna(subset=["text", "category"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["category"] = df["category"].astype(str).str.strip()
    df = df[df["text"].str.len() > 0]

    invalid_cats = sorted(set(df["category"].unique()) - set(CATEGORIES))
    if invalid_cats:
        raise ValueError(
            f"Unsupported categories found in dataset.csv: {invalid_cats}. "
            f"Allowed categories: {CATEGORIES}"
        )

    # Detect language per document if missing or blank
    if "language" not in df.columns:
        df["language"] = df["text"].apply(detect_language)
    else:
        df["language"] = df["language"].fillna("").astype(str).str.strip()
        missing_lang_mask = df["language"] == ""
        df.loc[missing_lang_mask, "language"] = df.loc[missing_lang_mask, "text"].apply(
            detect_language
        )

    # Deduplicate on normalized raw text AND preprocessed text to prevent train/test leakage
    df["_norm_raw"] = df["text"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["_norm_raw"], keep="first").copy()

    df["cleaned_text"] = df["text"].apply(preprocess_text)
    df = df[df["cleaned_text"].str.len() > 0].copy()
    df = df.drop_duplicates(subset=["cleaned_text"], keep="first").reset_index(drop=True)
    duplicates_removed = before_dedup - len(df)

    stats = {
        "initial_rows": int(initial_rows),
        "valid_unique_rows": int(len(df)),
        "duplicates_removed": int(duplicates_removed),
    }
    return df, stats


def train_and_evaluate(
    dataset_path: Optional[Path] = None,
    model_path: Optional[Path] = None,
    metrics_path: Optional[Path] = None,
    test_size: float = 0.20,
    random_state: int = 42,
) -> Dict[str, object]:
    """Run complete leak-free training, evaluation, and serialization workflow."""
    dataset_path = Path(dataset_path) if dataset_path is not None else resolve_dataset_path()
    model_path = Path(model_path) if model_path is not None else (BASE_DIR / "model" / "document_model.pkl")
    metrics_path = Path(metrics_path) if metrics_path is not None else (BASE_DIR / "model" / "model_metrics.json")

    ensure_category_folders()
    nltk_status = ensure_nltk_resources(download_if_missing=True)

    df, data_stats = load_and_validate_dataset(dataset_path)

    class_counts = df["category"].value_counts().to_dict()
    min_class_count = min(class_counts.values())
    if len(class_counts) < 2:
        raise ValueError("At least 2 categories are required to train a classifier.")
    if min_class_count < 6:
        raise ValueError(
            f"Each category needs at least 6 samples for stratified split + 5-fold calibration "
            f"(minimum found: {min_class_count})."
        )

    X = df["cleaned_text"]
    y = df["category"]
    langs = df["language"]

    X_train, X_test, y_train, y_test, lang_train, lang_test = train_test_split(
        X,
        y,
        langs,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    # Leakage guard: verify zero overlap between train and test cleaned texts
    train_set = set(X_train.tolist())
    test_set = set(X_test.tolist())
    overlap = train_set.intersection(test_set)
    if overlap:
        raise RuntimeError(
            f"Data leakage detected: {len(overlap)} overlapping text(s) found between train and test!"
        )

    # Choose calibration CV folds safely according to smallest training class count
    min_train_class = int(y_train.value_counts().min())
    cal_cv = min(5, min_train_class)
    pipeline = build_pipeline(cv_folds=cal_cv)

    # Fit strictly on X_train, y_train (zero test-set leakage)
    pipeline.fit(X_train, y_train)

    # Evaluate on held-out test set
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)

    present_labels = [c for c in CATEGORIES if c in set(y.unique())]

    acc = float(accuracy_score(y_test, y_pred))
    prec_weighted = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
    rec_weighted = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
    f1_weighted = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

    prec_macro = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

    cm = confusion_matrix(y_test, y_pred, labels=present_labels).tolist()
    report_dict = classification_report(
        y_test,
        y_pred,
        labels=present_labels,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_test,
        y_pred,
        labels=present_labels,
        zero_division=0,
    )
    test_log_loss = float(log_loss(y_test, y_prob, labels=list(pipeline.classes_)))

    # 5-fold stratified CV on full dataset using fresh unfitted pipeline clones
    skf_folds = min(5, min_class_count)
    skf = StratifiedKFold(n_splits=skf_folds, shuffle=True, random_state=random_state)
    cv_scores = cross_val_score(
        build_pipeline(cv_folds=min(3, max(2, min_class_count - 1))),
        X,
        y,
        cv=skf,
        scoring="f1_weighted",
    )

    train_lang_counts = lang_train.value_counts().to_dict()
    test_lang_counts = lang_test.value_counts().to_dict()
    trained_languages = sorted(
        [lang for lang, cnt in train_lang_counts.items() if cnt > 0]
    )

    # Per-language evaluation strictly for languages present in test set
    per_language_metrics = {}
    for lang_code in sorted(test_lang_counts.keys()):
        mask = (lang_test == lang_code).values
        if int(mask.sum()) > 0:
            per_language_metrics[lang_code] = {
                "test_samples": int(mask.sum()),
                "accuracy": float(accuracy_score(y_test.values[mask], y_pred[mask])),
                "f1_weighted": float(
                    f1_score(y_test.values[mask], y_pred[mask], average="weighted", zero_division=0)
                ),
            }

    trained_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    model_bundle = {
        "pipeline": pipeline,
        "classes": [str(c) for c in pipeline.classes_],
        "is_calibrated": True,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "model_name": "TF-IDF + Platt-Calibrated Linear SVM (LinearSVC)",
        "trained_languages": trained_languages,
        "training_language_counts": {str(k): int(v) for k, v in train_lang_counts.items()},
        "trained_at": trained_at,
        "sklearn_version": sklearn.__version__,
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_bundle, model_path)

    try:
        dataset_path_str = str(dataset_path.resolve().relative_to(BASE_DIR.resolve())).replace("\\", "/")
    except ValueError:
        dataset_path_str = str(dataset_path)

    tfidf_step = pipeline.named_steps["tfidf"]
    metrics_payload = {
        "model_name": model_bundle["model_name"],
        "trained_at": trained_at,
        "sklearn_version": sklearn.__version__,
        "is_calibrated": True,
        "calibration_method": f"CalibratedClassifierCV (sigmoid, cv={cal_cv})",
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "nltk_resources": nltk_status,
        "dataset": {
            "path": dataset_path_str,
            "initial_rows": data_stats["initial_rows"],
            "valid_unique_rows": data_stats["valid_unique_rows"],
            "duplicates_removed": data_stats["duplicates_removed"],
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "test_size_ratio": test_size,
            "class_distribution": {str(k): int(v) for k, v in class_counts.items()},
            "vocabulary_size": int(len(tfidf_step.vocabulary_)),
            "train_language_counts": {str(k): int(v) for k, v in train_lang_counts.items()},
            "test_language_counts": {str(k): int(v) for k, v in test_lang_counts.items()},
            "leakage_overlap_count": 0,
        },
        "metrics": {
            "accuracy": acc,
            "precision_weighted": prec_weighted,
            "recall_weighted": rec_weighted,
            "f1_weighted": f1_weighted,
            "precision_macro": prec_macro,
            "recall_macro": rec_macro,
            "f1_macro": f1_macro,
            "test_log_loss": test_log_loss,
            "cv_folds": skf_folds,
            "cv_f1_weighted_mean": float(np.mean(cv_scores)),
            "cv_f1_weighted_std": float(np.std(cv_scores)),
        },
        "labels": present_labels,
        "confusion_matrix": cm,
        "classification_report": report_dict,
        "classification_report_text": report_text,
        "per_language_metrics": per_language_metrics,
    }

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2, ensure_ascii=False)

    return metrics_payload


if __name__ == "__main__":
    results = train_and_evaluate()
    m = results["metrics"]
    d = results["dataset"]
    print("=" * 65)
    print("SmartDocs AI - Model Training & Evaluation Complete")
    print("=" * 65)
    print(f"Dataset Samples : {d['valid_unique_rows']} unique (Train: {d['train_samples']}, Test: {d['test_samples']})")
    print(f"Vocabulary Size : {d['vocabulary_size']} TF-IDF features (1-2 grams)")
    print(f"Leakage Check   : {d['leakage_overlap_count']} overlapping samples")
    print(f"Test Accuracy   : {m['accuracy']:.4f} ({m['accuracy']*100:.2f}%)")
    print(f"Precision (W)   : {m['precision_weighted']:.4f}")
    print(f"Recall (W)      : {m['recall_weighted']:.4f}")
    print(f"F1-Score (W)    : {m['f1_weighted']:.4f}")
    print(f"{m['cv_folds']}-Fold CV F1    : {m['cv_f1_weighted_mean']:.4f} +/- {m['cv_f1_weighted_std']:.4f}")
    print("-" * 65)
    print(results["classification_report_text"])
    print(f"Model saved to  : {MODEL_PATH}")
    print(f"Metrics saved to: {METRICS_PATH}")
