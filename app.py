"""SmartDocs AI - Smart Document Classification & Automatic Folder Organization System."""

from __future__ import annotations

import html
import os
import threading
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import streamlit as st

from utils.classifier import (
    ClassificationResult,
    DocumentClassifier,
    ModelNotFoundError,
    load_model_metrics,
)
from utils.config import (
    APP_NAME,
    APP_TITLE,
    CATEGORIES,
    CATEGORY_FOLDER_MAP,
    CATEGORY_META,
    CLASSIFIED_DIR,
    CONFIDENCE_THRESHOLD,
    DATASET_PATH,
    IS_FROZEN,
    MAX_FILE_SIZE_MB,
    METRICS_PATH,
    MODEL_PATH,
    RESULTS_CSV_PATH,
    SUPPORTED_OCR_LANGUAGES,
    resolve_dataset_path,
    resolve_metrics_path,
    resolve_model_path,
)
from utils.dashboard import (
    build_category_bar_chart,
    build_category_donut_chart,
    build_confidence_breakdown_chart,
    build_confusion_matrix_chart,
    build_per_class_metrics_chart,
    inject_custom_css,
    render_kpi_card,
)
from utils.extractor import (
    ExtractionResult,
    TESSERACT_INSTALL_GUIDE,
    extract_text_from_bytes,
    extract_text_from_file,
    find_tesseract_executable,
    get_available_ocr_languages,
)
from utils.organizer import (
    compute_sha256,
    ensure_category_folders,
    get_category_counts,
    get_total_uploaded_count,
    load_classification_history,
    record_classification_result,
    save_document_to_category,
    scan_classified_documents,
    stage_uploaded_file,
)


st.set_page_config(
    page_title=f"{APP_NAME} | Smart Document Classification",
    page_icon="📂",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def _load_classifier_cached(model_path_str: str, model_mtime: float) -> DocumentClassifier:
    """Load and cache DocumentClassifier, invalidating automatically if model file updates."""
    _ = model_mtime
    return DocumentClassifier(Path(model_path_str), confidence_threshold=CONFIDENCE_THRESHOLD)


def get_classifier() -> tuple[Optional[DocumentClassifier], Optional[str]]:
    """Return cached DocumentClassifier or a clear setup message if missing."""
    active_model = resolve_model_path()
    if not active_model.is_file():
        return None, (
            f"Trained ML model not found at `{active_model}`. "
            "Please run `python train.py` in your project terminal first."
        )
    try:
        clf = _load_classifier_cached(str(active_model), active_model.stat().st_mtime)
        return clf, None
    except ModelNotFoundError as exc:
        return None, str(exc)
    except Exception as exc:
        return None, f"Failed to load trained model: {exc}"


def _format_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def _render_banner(subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="brand-banner">
            <h1>📂 {APP_NAME} — {APP_TITLE}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_document_preview_and_download(doc_record: Dict[str, object], key_prefix: str) -> None:
    """Safely inspect or download an already-classified local document without executing it."""
    saved_path = Path(str(doc_record["saved_path"]))
    if not saved_path.is_file():
        st.warning(f"File no longer exists on disk: `{saved_path}`")
        return

    file_bytes = saved_path.read_bytes()
    col1, col2, col3 = st.columns([2.2, 1.5, 1.3])
    with col1:
        st.markdown(f"**File:** `{doc_record['filename']}`")
        st.caption(f"Storage Path: `{saved_path}`")
    with col2:
        st.markdown(f"**Category:** {CATEGORY_META.get(str(doc_record['category']), {}).get('icon', '📁')} {doc_record['display_category']}")
        conf = doc_record.get("confidence")
        conf_str = f"{float(conf):.1%}" if conf is not None else "N/A"
        st.caption(f"Size: {_format_size(int(doc_record['file_size_bytes']))} | Confidence: {conf_str}")
    with col3:
        st.download_button(
            label="⬇️ Download Original File",
            data=file_bytes,
            file_name=saved_path.name,
            mime="application/octet-stream",
            key=f"{key_prefix}_dl_{saved_path.name}",
            width="stretch",
        )

    with st.expander("Preview Extracted Text Content", expanded=False):
        snippet = str(doc_record.get("text_snippet") or "").strip()
        ext_res = extract_text_from_file(saved_path, enable_ocr=False)
        preview_text = ext_res.text if ext_res.success and ext_res.text else snippet
        if preview_text:
            st.text_area(
                "Extracted Text",
                value=preview_text[:8000],
                height=220,
                disabled=True,
                key=f"{key_prefix}_preview_{saved_path.name}",
                label_visibility="collapsed",
            )
        else:
            st.info("No selectable text preview available (the file may be a scanned PDF without OCR text).")


# ------------------------------------------------------------------
# PAGE 1: HOME DASHBOARD
# ------------------------------------------------------------------
def render_home_dashboard() -> None:
    _render_banner(
        "NLP & Machine Learning workspace for classifying and organizing PDF, DOCX, and TXT documents."
    )

    records = scan_classified_documents()
    cat_counts = get_category_counts()
    total_uploaded = get_total_uploaded_count()
    total_classified = len(records)
    needs_review_count = sum(1 for r in records if r.get("needs_review") or r.get("category") == "Others")
    active_categories = sum(1 for v in cat_counts.values() if v > 0)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Total Uploaded Documents",
            total_uploaded,
            "Tracked in app storage",
            accent="#2563EB",
        )
    with c2:
        render_kpi_card(
            "Total Classified Documents",
            total_classified,
            f"{needs_review_count} flagged for review" if needs_review_count else "Organized into category folders",
            accent="#0EA5E9",
        )
    with c3:
        render_kpi_card(
            "Supported Categories",
            len(CATEGORIES),
            f"{active_categories} folder(s) populated",
            accent="#10B981",
        )
    with c4:
        metrics = load_model_metrics()
        acc_display = (
            f"{metrics['metrics']['accuracy'] * 100:.1f}%"
            if metrics and "metrics" in metrics
            else "Not Trained"
        )
        render_kpi_card(
            "Model Test Accuracy",
            acc_display,
            "Linear SVM (held-out split)" if metrics else "Run python train.py",
            accent="#6366F1",
        )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # Charts Row
    ch1, ch2 = st.columns([1.15, 0.85])
    with ch1:
        st.plotly_chart(build_category_bar_chart(cat_counts), width="stretch")
    with ch2:
        st.plotly_chart(build_category_donut_chart(cat_counts), width="stretch")

    # Category-wise document count cards + Recent Uploads
    col_left, col_right = st.columns([1.0, 1.25])

    with col_left:
        st.subheader("Category-Wise Document Count")
        count_rows = [
            {
                "Category": f"{CATEGORY_META[cat]['icon']} {cat}",
                "Folder": f"Classified_Documents/{CATEGORY_FOLDER_MAP[cat]}/",
                "Documents": cat_counts.get(cat, 0),
            }
            for cat in CATEGORIES
        ]
        st.dataframe(
            pd.DataFrame(count_rows),
            width="stretch",
            hide_index=True,
            height=388,
        )

    with col_right:
        st.subheader("Recent Uploads & Classifications")
        if not records:
            st.info(
                "No documents have been classified yet. Go to **Upload Document** in the sidebar "
                "to upload a PDF, DOCX, or TXT file."
            )
        else:
            recent_rows = []
            for r in records[:8]:
                conf = r.get("confidence")
                recent_rows.append(
                    {
                        "Document": r["filename"],
                        "Category": f"{CATEGORY_META.get(str(r['category']), {}).get('icon', '📁')} {r['display_category']}",
                        "Confidence": f"{float(conf):.1%}" if conf is not None else "N/A",
                        "Uploaded": r["upload_date"],
                        "Saved Location": r["relative_path"],
                    }
                )
            st.dataframe(pd.DataFrame(recent_rows), width="stretch", hide_index=True)


# ------------------------------------------------------------------
# PAGE 2: UPLOAD DOCUMENT
# ------------------------------------------------------------------
def render_upload_document() -> None:
    _render_banner(
        "Upload PDF, DOCX, or TXT files to extract text, predict category via Linear SVM, and auto-organize into folders."
    )

    clf, clf_err = get_classifier()
    if clf_err:
        st.error(clf_err)

    tesseract_exe = find_tesseract_executable()
    available_ocr_langs = get_available_ocr_languages() if tesseract_exe else []

    with st.expander("OCR & Extraction Settings (For Scanned PDFs)", expanded=False):
        ocr_c1, ocr_c2 = st.columns([1, 1.4])
        with ocr_c1:
            enable_ocr = st.checkbox(
                "Enable Local Tesseract OCR Fallback",
                value=True,
                help="Automatically runs offline OCR if a PDF contains scanned page images without selectable text.",
            )
            ocr_lang = st.selectbox(
                "OCR Language Pack",
                options=SUPPORTED_OCR_LANGUAGES,
                index=0,
                help="Select 'tam' or 'eng+tam' if Tamil Tesseract traineddata is installed locally.",
            )
        with ocr_c2:
            if tesseract_exe:
                st.success(f"Local Tesseract detected: `{tesseract_exe}`")
                if available_ocr_langs:
                    st.caption(f"Installed Tesseract languages: {', '.join(available_ocr_langs)}")
            else:
                st.warning("Local Tesseract OCR executable was not detected on this system.")
                st.caption(
                    "Standard text PDFs, DOCX, and TXT files work immediately without Tesseract. "
                    "Only image-only scanned PDFs require Tesseract."
                )
                with st.popover("View Tesseract OCR Installation Guide"):
                    st.markdown(TESSERACT_INSTALL_GUIDE)

    uploaded_file = st.file_uploader(
        "Drag and drop a document here, or click Browse files",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=False,
        help=f"Supported formats: PDF, DOCX, TXT (Max {MAX_FILE_SIZE_MB} MB). Processed directly by this app with no external AI APIs.",
    )

    if uploaded_file is None:
        st.info(
            "Tip: You can test right away with sample documents located inside the project's `samples/` folder, "
            "or upload any PDF, DOCX, or TXT file from your computer."
        )
        return

    file_bytes = uploaded_file.getvalue()
    file_hash = compute_sha256(file_bytes)
    upload_token = f"{uploaded_file.name}:{len(file_bytes)}:{file_hash}"

    # Display uploaded file info immediately
    info1, info2, info3 = st.columns(3)
    info1.metric("Uploaded Filename", uploaded_file.name)
    info2.metric("File Size", _format_size(len(file_bytes)))
    info3.metric("Format", Path(uploaded_file.name).suffix.upper().lstrip(".") or "Unknown")

    # Stage unmodified upload once per new file
    if st.session_state.get("last_staged_token") != upload_token:
        if 0 < len(file_bytes) <= MAX_FILE_SIZE_MB * 1024 * 1024:
            try:
                stage_uploaded_file(file_bytes, uploaded_file.name)
                st.session_state["last_staged_token"] = upload_token
            except Exception as stage_exc:
                st.warning(f"Could not archive upload copy in uploads/: {stage_exc}")
        # Reset classification display when a new file is loaded
        st.session_state.pop("last_classification_payload", None)

    # Extract document text with progress indicator
    extract_key = f"{upload_token}:{enable_ocr}:{ocr_lang}"
    if st.session_state.get("last_extract_key") != extract_key:
        with st.status("Processing uploaded document locally...", expanded=True) as status:
            st.write("Validating file signature and size limits...")
            st.write("Extracting text content...")
            ext_result: ExtractionResult = extract_text_from_bytes(
                file_bytes=file_bytes,
                filename=uploaded_file.name,
                enable_ocr=enable_ocr,
                ocr_lang=ocr_lang,
            )
            st.session_state["last_extract_key"] = extract_key
            st.session_state["last_extract_result"] = ext_result
            if ext_result.success:
                status.update(label="Text extraction complete", state="complete", expanded=False)
            else:
                status.update(label="Text extraction failed", state="error", expanded=True)
    else:
        ext_result = st.session_state["last_extract_result"]

    if not ext_result.success:
        st.error(ext_result.error_message or "Failed to extract text from the uploaded document.")
        return

    for warn in ext_result.warnings:
        st.warning(warn)

    # Show extracted text preview & metadata
    lang_labels = {
        "en": "English",
        "ta": "Tamil",
        "ta-en": "Mixed Tamil & English",
        "unknown": "Undetermined",
    }
    m1, m2, m3, m4 = st.columns(4)
    m1.caption(f"**Method:** {ext_result.extraction_method}")
    m2.caption(f"**Pages/Sections:** {ext_result.page_count}")
    m3.caption(f"**Characters:** {len(ext_result.text):,}")
    m4.caption(f"**Detected Script:** {lang_labels.get(ext_result.language_detected, ext_result.language_detected)}")

    st.subheader("Extracted Text Preview")
    preview_cap = 10000
    preview_str = ext_result.text[:preview_cap]
    if len(ext_result.text) > preview_cap:
        preview_str += f"\n\n... [Preview truncated to first {preview_cap:,} characters]"
    st.text_area(
        "Document Text Content",
        value=preview_str,
        height=240,
        disabled=True,
        label_visibility="collapsed",
    )

    # Classify & Save Action
    col_btn, col_note = st.columns([1.2, 2.8])
    with col_btn:
        classify_clicked = st.button(
            "🚀 Classify Document",
            type="primary",
            disabled=(clf is None),
            width="stretch",
        )
    with col_note:
        st.caption(
            "Predicts category from the extracted text content (not filename), "
            "creates the category folder automatically, and saves the original file unchanged."
        )

    if classify_clicked and clf is not None:
        with st.spinner("Running NLP preprocessing, TF-IDF vectorization, Linear SVM prediction, and saving file..."):
            pred: ClassificationResult = clf.predict(ext_result.text)
            save_res = save_document_to_category(
                file_bytes=file_bytes,
                original_filename=uploaded_file.name,
                category=pred.folder_category,
            )
            record_classification_result(
                original_filename=uploaded_file.name,
                save_result=save_res,
                display_category=pred.display_category,
                confidence=pred.confidence,
                needs_review=pred.needs_review,
                language=pred.language_detected,
                extraction_method=ext_result.extraction_method,
                file_size_bytes=len(file_bytes),
                extracted_text=ext_result.text,
            )
            st.session_state["last_classification_payload"] = {
                "token": upload_token,
                "pred": pred,
                "save_res": save_res,
            }

    payload = st.session_state.get("last_classification_payload")
    if payload and payload.get("token") == upload_token:
        pred: ClassificationResult = payload["pred"]
        save_res = payload["save_res"]
        icon = CATEGORY_META.get(pred.folder_category, {}).get("icon", "📁")

        if pred.needs_review:
            st.warning(
                f"Classified as **{pred.display_category}** and saved safely into "
                f"`{save_res.relative_path}`."
            )
        else:
            st.success(
                f"Successfully classified as **{pred.display_category}** and saved to "
                f"`{save_res.relative_path}`!"
            )

        if save_res.was_duplicate_renamed:
            st.info(
                f"A file with the same name already existed in `{save_res.folder_name}/`, "
                f"so your document was safely saved without overwriting as `{save_res.saved_filename}`."
            )

        card_cls = "result-card review" if pred.needs_review else "result-card"
        safe_display_cat = html.escape(str(pred.display_category))
        safe_rel_path = html.escape(str(save_res.relative_path))
        safe_saved_path = html.escape(str(save_res.saved_path))
        conf_html = (
            f"<strong>{pred.confidence:.1%}</strong> (Calibrated Linear SVM Probability)"
            if pred.confidence_available and pred.confidence is not None
            else "<em>Calibrated confidence unavailable</em>"
        )
        keywords_html = (
            "".join(f'<span class="keyword-pill">{html.escape(str(kw))}</span>' for kw in pred.top_keywords)
            if pred.top_keywords
            else "<span>No salient TF-IDF keywords matched</span>"
        )
        reason_html = (
            f"<p style='margin:0.5rem 0 0 0; color:#B45309;'><strong>Review Note:</strong> {html.escape(str(pred.review_reason))}</p>"
            if pred.review_reason
            else ""
        )

        st.markdown(
            f"""
            <div class="{card_cls}">
                <h3 style="margin:0 0 0.6rem 0;">{icon} Predicted Category: {safe_display_cat}</h3>
                <p style="margin:0.25rem 0;"><strong>Confidence Score:</strong> {conf_html}</p>
                <p style="margin:0.25rem 0;"><strong>Saved Folder Location:</strong> <code>{safe_rel_path}</code></p>
                <p style="margin:0.25rem 0;"><strong>Server Storage Path:</strong> <code>{safe_saved_path}</code></p>
                <p style="margin:0.45rem 0 0.25rem 0;"><strong>Top Content Keywords Driving Prediction:</strong></p>
                <div>{keywords_html}</div>
                {reason_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

        if pred.confidence_available and pred.top_probabilities:
            st.plotly_chart(
                build_confidence_breakdown_chart(pred.top_probabilities),
                width="stretch",
            )


# ------------------------------------------------------------------
# PAGE 3: ALL DOCUMENTS
# ------------------------------------------------------------------
def render_all_documents() -> None:
    _render_banner("Browse, inspect, and download all automatically organized local documents.")
    records = scan_classified_documents()

    if not records:
        st.info("No classified documents found in `Classified_Documents/` yet.")
        return

    f1, f2 = st.columns([1.2, 2.0])
    with f1:
        cat_filter = st.selectbox("Filter by Category", options=["All"] + CATEGORIES)
    with f2:
        name_filter = st.text_input("Quick Filter by Filename", placeholder="Type filename...")

    filtered = records
    if cat_filter != "All":
        filtered = [r for r in filtered if r["category"] == cat_filter]
    if name_filter.strip():
        q = name_filter.strip().lower()
        filtered = [r for r in filtered if q in str(r["filename"]).lower()]

    st.caption(f"Showing **{len(filtered)}** of **{len(records)}** classified document(s).")

    table_rows = []
    for r in filtered:
        conf = r.get("confidence")
        table_rows.append(
            {
                "Document Name": r["filename"],
                "Category": f"{CATEGORY_META.get(str(r['category']), {}).get('icon', '📁')} {r['display_category']}",
                "Upload Date": r["upload_date"],
                "Confidence": f"{float(conf):.1%}" if conf is not None else "N/A",
                "Size": _format_size(int(r["file_size_bytes"])),
                "File Location": r["relative_path"],
            }
        )
    st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

    if filtered:
        st.subheader("Open / Download Document")
        options = {f"{r['filename']}  [{r['relative_path']}]": r for r in filtered}
        chosen_label = st.selectbox("Select a document to open preview or download:", options=list(options.keys()))
        _render_document_preview_and_download(options[chosen_label], key_prefix="all_docs")


# ------------------------------------------------------------------
# PAGE 4: CATEGORIES
# ------------------------------------------------------------------
def render_categories() -> None:
    _render_banner("Explore auto-created category folders inside Classified_Documents/.")
    ensure_category_folders()
    cat_counts = get_category_counts()
    records = scan_classified_documents()

    if "selected_category_page" not in st.session_state:
        st.session_state["selected_category_page"] = CATEGORIES[0]

    st.subheader("Category Folders")
    cols_per_row = 5
    for row_start in range(0, len(CATEGORIES), cols_per_row):
        row_cats = CATEGORIES[row_start : row_start + cols_per_row]
        cols = st.columns(len(row_cats))
        for col, cat in zip(cols, row_cats):
            meta = CATEGORY_META[cat]
            cnt = cat_counts.get(cat, 0)
            folder_name = CATEGORY_FOLDER_MAP[cat]
            with col:
                st.markdown(
                    f"""
                    <div class="cat-card">
                        <div class="cat-title">{meta['icon']} {cat}</div>
                        <div class="cat-desc"><code>{folder_name}/</code></div>
                        <div class="cat-count-badge">{cnt} document(s)</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button(f"Open {cat}", key=f"open_cat_{cat}", width="stretch"):
                    st.session_state["selected_category_page"] = cat

    st.divider()
    selected_cat = st.selectbox(
        "Selected Category Folder",
        options=CATEGORIES,
        index=CATEGORIES.index(st.session_state["selected_category_page"]),
    )
    st.session_state["selected_category_page"] = selected_cat

    folder_name = CATEGORY_FOLDER_MAP[selected_cat]
    folder_path = CLASSIFIED_DIR / folder_name
    st.markdown(
        f"### {CATEGORY_META[selected_cat]['icon']} {selected_cat} Folder "
        f"(`Classified_Documents/{folder_name}/`)"
    )
    st.caption(f"{CATEGORY_META[selected_cat]['description']} — Disk Path: `{folder_path}`")

    cat_docs = [r for r in records if r["category"] == selected_cat]
    if not cat_docs:
        st.info(f"No documents are currently stored in `Classified_Documents/{folder_name}/`.")
        return

    df_cat = pd.DataFrame(
        [
            {
                "Document Name": r["filename"],
                "Upload Date": r["upload_date"],
                "Confidence": f"{float(r['confidence']):.1%}" if r.get("confidence") is not None else "N/A",
                "Size": _format_size(int(r["file_size_bytes"])),
                "File Location": r["relative_path"],
            }
            for r in cat_docs
        ]
    )
    st.dataframe(df_cat, width="stretch", hide_index=True)

    chosen = st.selectbox(
        f"Inspect or download from {selected_cat}:",
        options=[f"{r['filename']} ({r['upload_date']})" for r in cat_docs],
        key="cat_doc_select",
    )
    idx = [f"{r['filename']} ({r['upload_date']})" for r in cat_docs].index(chosen)
    _render_document_preview_and_download(cat_docs[idx], key_prefix=f"cat_{folder_name}")


# ------------------------------------------------------------------
# PAGE 5: SEARCH DOCUMENTS
# ------------------------------------------------------------------
def render_search_documents() -> None:
    _render_banner("Search across local classified documents by filename, category, and document text keywords.")
    records = scan_classified_documents()

    if not records:
        st.info("No classified documents available to search yet.")
        return

    sc1, sc2, sc3 = st.columns([1.2, 1.0, 1.4])
    with sc1:
        filename_q = st.text_input("Filename contains", placeholder="e.g., Patient_Report or invoice")
    with sc2:
        selected_cats = st.multiselect("Category filter", options=CATEGORIES, default=[])
    with sc3:
        keyword_q = st.text_input("Content keywords", placeholder="e.g., hemoglobin, GST, Python, NDA")

    deep_scan = st.checkbox(
        "Also search full file text on disk (if not cached in snippet)",
        value=True,
        help="Reads PDF/DOCX/TXT locally if needed to match keywords anywhere inside the document.",
    )

    matches: List[Dict[str, object]] = []
    kw_lower = keyword_q.strip().lower()
    fn_lower = filename_q.strip().lower()

    for rec in records:
        if selected_cats and rec["category"] not in selected_cats:
            continue
        if fn_lower and fn_lower not in str(rec["filename"]).lower():
            continue

        if kw_lower:
            snippet_lower = str(rec.get("text_snippet") or "").lower()
            matched_kw = kw_lower in snippet_lower
            if not matched_kw and deep_scan:
                ext_res = extract_text_from_file(Path(str(rec["saved_path"])), enable_ocr=False)
                if ext_res.success and kw_lower in ext_res.text.lower():
                    matched_kw = True
            if not matched_kw:
                continue

        matches.append(rec)

    st.subheader(f"Search Results ({len(matches)})")
    if not matches:
        st.warning("No matching documents found. Try broadening your filename, category, or keyword filters.")
        return

    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Document Name": r["filename"],
                    "Category": f"{CATEGORY_META.get(str(r['category']), {}).get('icon', '📁')} {r['display_category']}",
                    "Upload Date": r["upload_date"],
                    "File Location": r["relative_path"],
                    "Snippet Preview": (str(r.get("text_snippet") or "")[:140] + "...")
                    if len(str(r.get("text_snippet") or "")) > 140
                    else str(r.get("text_snippet") or ""),
                }
                for r in matches
            ]
        ),
        width="stretch",
        hide_index=True,
    )

    chosen = st.selectbox(
        "Open / Download Matched Document",
        options=[f"{r['filename']} [{r['relative_path']}]" for r in matches],
        key="search_doc_select",
    )
    idx = [f"{r['filename']} [{r['relative_path']}]" for r in matches].index(chosen)
    _render_document_preview_and_download(matches[idx], key_prefix="search")


# ------------------------------------------------------------------
# PAGE 6: CLASSIFICATION HISTORY
# ------------------------------------------------------------------
def render_classification_history() -> None:
    _render_banner("Audit log of previously classified documents with full CSV export.")
    df = load_classification_history()

    if df.empty:
        st.info(
            "Classification history is currently empty. Classify a document on the **Upload Document** page "
            "to populate `results/classification_results.csv`."
        )
        return

    hc1, hc2, hc3 = st.columns([1.2, 1.0, 1.0])
    with hc1:
        cat_filter = st.multiselect("Filter Categories", options=CATEGORIES, default=[])
    with hc2:
        review_filter = st.selectbox(
            "Review Status",
            options=["All", "Confident Predictions Only", "Needs Review Only"],
        )
    with hc3:
        st.write("")
        st.write("")
        csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="📥 Export Full History (CSV)",
            data=csv_bytes,
            file_name="classification_results.csv",
            mime="text/csv",
            width="stretch",
        )

    filtered_df = df.copy()
    if cat_filter:
        filtered_df = filtered_df[filtered_df["predicted_category"].isin(cat_filter)]
    if review_filter == "Confident Predictions Only":
        filtered_df = filtered_df[filtered_df["needs_review"].astype(str).str.lower() != "true"]
    elif review_filter == "Needs Review Only":
        filtered_df = filtered_df[filtered_df["needs_review"].astype(str).str.lower() == "true"]

    filtered_df = filtered_df.sort_values("timestamp", ascending=False)

    display_cols = [
        "timestamp",
        "original_filename",
        "saved_filename",
        "display_category",
        "confidence",
        "needs_review",
        "language",
        "extraction_method",
        "relative_path",
    ]
    st.caption(f"Showing **{len(filtered_df)}** history record(s) from `{RESULTS_CSV_PATH}`.")
    st.dataframe(filtered_df[display_cols], width="stretch", hide_index=True)

    if len(filtered_df) != len(df):
        st.download_button(
            label="📥 Export Filtered History (CSV)",
            data=filtered_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="filtered_classification_results.csv",
            mime="text/csv",
        )


# ------------------------------------------------------------------
# PAGE 7: MODEL PERFORMANCE
# ------------------------------------------------------------------
def render_model_performance() -> None:
    _render_banner(
        "Real held-out model evaluation metrics, confusion matrix, and classification report from train.py."
    )

    metrics = load_model_metrics()
    if not metrics:
        st.error(
            f"Evaluation metrics file not found at `{resolve_metrics_path()}`. "
            "Run `python train.py` to train and evaluate the Linear SVM model."
        )
        return

    m = metrics["metrics"]
    d = metrics["dataset"]
    labels = metrics["labels"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Accuracy (Test Split)", f"{m['accuracy'] * 100:.2f}%", f"{d['test_samples']} held-out docs", "#2563EB")
    with k2:
        render_kpi_card("Weighted Precision", f"{m['precision_weighted'] * 100:.2f}%", f"Macro: {m['precision_macro'] * 100:.2f}%", "#0EA5E9")
    with k3:
        render_kpi_card("Weighted Recall", f"{m['recall_weighted'] * 100:.2f}%", f"Macro: {m['recall_macro'] * 100:.2f}%", "#10B981")
    with k4:
        render_kpi_card(
            "Weighted F1-Score",
            f"{m['f1_weighted'] * 100:.2f}%",
            f"{m['cv_folds']}-Fold CV: {m['cv_f1_weighted_mean'] * 100:.2f}% ± {m['cv_f1_weighted_std'] * 100:.2f}%",
            "#6366F1",
        )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    with st.expander("Training Pipeline, Calibration & Anti-Leakage Summary", expanded=True):
        s1, s2, s3 = st.columns(3)
        with s1:
            st.markdown(f"**Model:** {metrics['model_name']}")
            st.markdown(f"**Calibration:** {metrics['calibration_method']}")
            st.markdown(f"**Confidence Threshold:** {metrics['confidence_threshold']:.0%}")
        with s2:
            st.markdown(f"**Unique Dataset Samples:** {d['valid_unique_rows']} (Train: {d['train_samples']} / Test: {d['test_samples']})")
            st.markdown(f"**Duplicates Removed:** {d['duplicates_removed']}")
            st.markdown(f"**Train/Test Overlap:** {d['leakage_overlap_count']} (Leak-free)")
        with s3:
            st.markdown(f"**TF-IDF Vocabulary:** {d['vocabulary_size']:,} features")
            st.markdown(f"**Test Log-Loss:** {m['test_log_loss']:.4f}")
            st.markdown(f"**Trained At:** {metrics['trained_at']}")

    # Multilingual transparency banner
    train_langs = d.get("train_language_counts", {})
    per_lang = metrics.get("per_language_metrics", {})
    ta_count = train_langs.get("ta", 0) + train_langs.get("ta-en", 0)
    if ta_count == 0:
        st.info(
            "**Multilingual Support Status (English & Tamil):** The NLP tokenizer, Unicode preservation (`U+0B80–U+0BFF`), "
            "Tamil stopword list, and optional `tam` OCR pipeline are built into the system. However, the current starter dataset "
            f"contains only English training samples (`en`: {train_langs.get('en', 0)} train docs), so no Tamil classification accuracy "
            "is claimed. Add labeled Tamil documents to `dataset/dataset.csv` and retrain to generate real Tamil evaluation metrics."
        )
    else:
        st.success(f"Multilingual training samples included: {train_langs}")
        if per_lang:
            st.json(per_lang)

    # Charts
    c_left, c_right = st.columns([1.05, 0.95])
    with c_left:
        st.plotly_chart(
            build_confusion_matrix_chart(metrics["confusion_matrix"], labels),
            width="stretch",
        )
    with c_right:
        st.plotly_chart(
            build_per_class_metrics_chart(metrics["classification_report"], labels),
            width="stretch",
        )

    # Classification Report Table
    st.subheader("Detailed Classification Report (Held-Out Test Set)")
    report_rows = []
    report_dict = metrics["classification_report"]
    for lbl in labels + ["macro avg", "weighted avg"]:
        if lbl in report_dict:
            vals = report_dict[lbl]
            report_rows.append(
                {
                    "Category / Summary": lbl,
                    "Precision": f"{vals['precision']:.4f}",
                    "Recall": f"{vals['recall']:.4f}",
                    "F1-Score": f"{vals['f1-score']:.4f}",
                    "Support": int(vals["support"]),
                }
            )
    st.dataframe(pd.DataFrame(report_rows), width="stretch", hide_index=True)

    with st.expander("Raw Scikit-Learn Classification Report & Retrain Option"):
        st.code(metrics.get("classification_report_text", ""), language="text")
        st.caption(f"Dataset Source: `{resolve_dataset_path()}`")
        if st.button("🔄 Retrain Model Now from dataset/dataset.csv"):
            from train import train_and_evaluate

            with st.spinner("Retraining TF-IDF + Calibrated Linear SVM..."):
                train_and_evaluate()
                _load_classifier_cached.clear()
            st.success("Model retrained and saved! Reloading updated metrics...")
            st.rerun()


# ------------------------------------------------------------------
# MAIN ROUTER & SIDEBAR
# ------------------------------------------------------------------
def main() -> None:
    inject_custom_css()
    ensure_category_folders()

    with st.sidebar:
        st.markdown(f"## 📂 {APP_NAME}")
        st.caption("Smart Document Classification & Auto-Organizer")
        st.divider()

        page = st.radio(
            "Navigation",
            options=[
                "🏠 Home Dashboard",
                "📤 Upload Document",
                "📂 All Documents",
                "🗂️ Categories",
                "🔍 Search Documents",
                "📜 Classification History",
                "📊 Model Performance",
            ],
            label_visibility="visible",
        )

        st.divider()
        clf, clf_err = get_classifier()
        if clf is not None:
            st.markdown("🟢 **ML Engine:** Ready (Linear SVM)")
        else:
            st.markdown("🔴 **ML Engine:** Model Missing")

        tess = find_tesseract_executable()
        st.markdown(f"{'🟢' if tess else '🟡'} **Local OCR:** {'Ready' if tess else 'Optional / Not Installed'}")

        st.markdown(
            """
            <div class="privacy-pill">
                🔒 <strong>No External AI APIs</strong><br/>
                Runs your own TF-IDF + Linear SVM model directly on this server. Note: on free cloud tiers (e.g., Render), uploaded files reset on redeploy or sleep.
            </div>
            """,
            unsafe_allow_html=True,
        )

        if IS_FROZEN:
            st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)
            if st.button("🛑 Stop App Server", width="stretch"):
                st.info("Stopping SmartDocs AI local server... You may close this tab.")
                threading.Timer(0.6, os._exit, args=(0,)).start()
                st.stop()

    if page == "🏠 Home Dashboard":
        render_home_dashboard()
    elif page == "📤 Upload Document":
        render_upload_document()
    elif page == "📂 All Documents":
        render_all_documents()
    elif page == "🗂️ Categories":
        render_categories()
    elif page == "🔍 Search Documents":
        render_search_documents()
    elif page == "📜 Classification History":
        render_classification_history()
    elif page == "📊 Model Performance":
        render_model_performance()


if __name__ == "__main__":
    main()
