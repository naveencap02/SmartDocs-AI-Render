# SmartDocs AI — Smart Document Classification & Automatic Folder Organization

A complete NLP & Machine Learning web application built with **Python, Scikit-learn, NLTK, PyMuPDF, `python-docx`, Joblib, Plotly, and Streamlit**.

This repository is cleaned and pre-configured for **GitHub + Render** deployment (`render.yaml`, `.python-version`, `.streamlit/config.toml`, lean `requirements.txt`).

---

## Features

- **Multi-format text extraction:** `.pdf` (PyMuPDF), `.docx` (`python-docx`, including tables/headers/footers), and `.txt` (UTF-8 / CP1252 fallback).
- **Content-based ML classification:** Unicode-safe NLP preprocessing (English + Tamil script ready) + TF-IDF (1–2 grams) + Platt-calibrated Linear SVM (`CalibratedClassifierCV(LinearSVC)`).
- **Honest confidence fallback:** Low-confidence, very short, or unseen-language documents are routed to `Others / Needs Review` (`Classified_Documents/Others/`).
- **Automatic folder organization:** Creates `Classified_Documents/<Category>/`, sanitizes filenames, and safely renames duplicates (`file (1).pdf`) without overwriting.
- **7-page Streamlit UI:** Home Dashboard, Upload Document, All Documents, Categories, Search Documents, Classification History (CSV export), and Model Performance (confusion matrix, precision/recall/F1, anti-leakage summary).
- **Optional OCR:** Scanned image-only PDFs automatically use Tesseract OCR when `tesseract-ocr` is installed on the host. Standard text PDFs, DOCX, and TXT files work out of the box without Tesseract.

---

## Supported Categories

| # | Category | Folder |
|---|---|---|
| 1 | Resume | `Classified_Documents/Resume/` |
| 2 | Invoice | `Classified_Documents/Invoice/` |
| 3 | Medical | `Classified_Documents/Medical/` |
| 4 | Research | `Classified_Documents/Research/` |
| 5 | Legal | `Classified_Documents/Legal/` |
| 6 | Certificate | `Classified_Documents/Certificate/` |
| 7 | Bank Statement | `Classified_Documents/Bank_Statement/` |
| 8 | ID Proof | `Classified_Documents/ID_Proof/` |
| 9 | Education | `Classified_Documents/Education/` |
| 10 | Others *(or Others / Needs Review)* | `Classified_Documents/Others/` |

---

## Deploy to Render from GitHub

### 1. Push this folder to a GitHub repository

Open a terminal inside this folder and run:

```bash
git init
git add .
git commit -m "Initial commit: SmartDocs AI ready for Render"
git branch -M main
git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO_NAME>.git
git push -u origin main
```

### 2a. Deploy on Render using Blueprint (`render.yaml`) — Recommended

1. Sign in to [Render](https://dashboard.render.com/).
2. Click **New +** -> **Blueprint**.
3. Connect your GitHub repository.
4. Render automatically detects `render.yaml` and `.python-version` (`3.12`), runs:
   - **Build Command:** `pip install --upgrade pip && pip install -r requirements.txt && python train.py`
   - **Start Command:** `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`
   - **Health Check:** `/_stcore/health`
5. Click **Apply** and wait for the build to finish.

### 2b. Manual Web Service Setup (Alternative)

If you prefer **New +** -> **Web Service**:
- **Runtime:** Python 3 (version pinned by `.python-version`: `3.12`)
- **Build Command:** `pip install --upgrade pip && pip install -r requirements.txt && python train.py`
- **Start Command:** `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`
- **Health Check Path:** `/_stcore/health`
- **Plan:** Free

> **Note on Render Free Tier:**
> - Render's free web services sleep after inactivity and use an **ephemeral filesystem**. Uploaded files inside `uploads/` and `Classified_Documents/`, and CSV logs in `results/`, will reset when the service restarts or redeploys.
> - `python train.py` runs during every Render build so `model/document_model.pkl` is always compiled with the exact Python and `scikit-learn` versions installed on Render and NLTK corpora are downloaded at build time.
> - Optional Tesseract OCR is not pre-installed on Render's native Python runtime. Standard digital PDFs, DOCX, and TXT files work immediately without it.

---

## Run Locally

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements-dev.txt
python train.py
streamlit run app.py
```

Run tests:

```bash
pytest
```

Sample documents for quick testing are available in `samples/`.
