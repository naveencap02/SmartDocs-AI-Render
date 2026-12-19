"""Create sample PDF, DOCX, and TXT documents in samples/ for local testing & viva demo."""

from __future__ import annotations

from pathlib import Path

import docx
try:
    import pymupdf as fitz
except ImportError:
    import fitz

SAMPLES_DIR = Path(__file__).resolve().parent / "samples"


def _write_pdf(path: Path, lines: list[str]) -> None:
    doc = fitz.open()
    page = doc.new_page()
    y = 60
    for line in lines:
        page.insert_text((50, y), line, fontsize=11)
        y += 18
    doc.save(str(path))
    doc.close()


def _write_docx(path: Path, title: str, paragraphs: list[str], table_rows: list[tuple[str, str]] | None = None) -> None:
    d = docx.Document()
    d.add_heading(title, level=1)
    for p in paragraphs:
        d.add_paragraph(p)
    if table_rows:
        tbl = d.add_table(rows=len(table_rows), cols=2)
        for idx, (k, v) in enumerate(table_rows):
            tbl.cell(idx, 0).text = k
            tbl.cell(idx, 1).text = v
    d.save(str(path))


def create_all_samples() -> list[Path]:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    # 1. Medical PDF (matches prompt example Patient_Report.pdf)
    p1 = SAMPLES_DIR / "Patient_Report.pdf"
    _write_pdf(
        p1,
        [
            "APOLLO SPECIALTY HOSPITAL - CLINICAL DIAGNOSTIC REPORT",
            "Patient Name: Arun Kumar | Age/Sex: 34Y / Male | UHID: MRN-884120",
            "Chief Complaint: Persistent fever (101.2 F), dry cough, mild dyspnea for 4 days.",
            "Laboratory Findings:",
            "  - Hemoglobin: 13.6 g/dL (Ref: 13.0 - 17.0)",
            "  - WBC Count: 13,900 cells/cumm (Elevated)",
            "  - Platelets: 2.35 lakh/cumm | SpO2: 97% on room air",
            "  - Chest Radiograph: Mild right lower lobe patchy infiltrate",
            "Clinical Impression: Community-acquired acute lower respiratory tract infection.",
            "Rx Prescription Plan:",
            "  1. Tab Azithromycin 500 mg OD x 5 days after food",
            "  2. Tab Paracetamol 650 mg SOS for fever",
            "  3. Adequate oral hydration and follow-up in Medicine OPD after 5 days.",
        ],
    )
    created.append(p1)

    # 2. Invoice PDF (adversarially named neutral_doc.pdf to verify content-based classification!)
    p2 = SAMPLES_DIR / "Cloud_Services_Invoice.pdf"
    _write_pdf(
        p2,
        [
            "TAX INVOICE #INV-2026-4412",
            "Seller: Vertex Cloud Hosting Pvt Ltd | GSTIN: 33AABCU9921K1Z5",
            "Bill To: Northstar Analytics Pvt Ltd | Purchase Order: PO-7782",
            "Itemized Billing Summary:",
            "  1. Dedicated GPU Compute Server Instance (SAC 998314) | Qty: 2 | Rate: 12000.00",
            "  2. Managed PostgreSQL Backup Storage | Qty: 1 | Rate: 3500.00",
            "Taxable Subtotal: 27,500.00 INR",
            "CGST (9%) + SGST (9%): 4,950.00 INR",
            "Grand Total Payable: 32,450.00 INR",
            "Payment Terms: Net 15 Days via NEFT/RTGS. Please quote Invoice #INV-2026-4412.",
        ],
    )
    created.append(p2)

    # 3. Resume DOCX (with table + paragraphs)
    p3 = SAMPLES_DIR / "Software_Engineer_Resume.docx"
    _write_docx(
        p3,
        "PRIYA NATARAJAN — Python & NLP Software Engineer",
        [
            "Career Objective: Seeking a Machine Learning and Backend Engineering role to build scalable offline NLP systems.",
            "Work Experience: Software Engineer at Zoho Technologies (2023 - Present). Built REST microservices using FastAPI and PostgreSQL, reduced query latency by 35%, and automated Pytest CI pipelines.",
            "Academic Project: Smart Document Classification System using TF-IDF Vectorizer, Platt-Calibrated Linear SVM, PyMuPDF, and Streamlit.",
        ],
        table_rows=[
            ("Technical Skills", "Python, Scikit-learn, NLTK, Pandas, FastAPI, Docker, SQL, Git"),
            ("Education", "B.E. Computer Science and Engineering, Anna University (CGPA 8.92/10)"),
            ("Languages", "English, Tamil"),
        ],
    )
    created.append(p3)

    # 4. Education DOCX
    p4 = SAMPLES_DIR / "Semester_Grade_Transcript.docx"
    _write_docx(
        p4,
        "ANNA UNIVERSITY - CONSOLIDATED SEMESTER GRADE TRANSCRIPT",
        [
            "Student Name: Karthik Iyer | Register Number: REG20234419 | Program: B.E. Computer Science",
            "Result Status: PASS | SGPA: 9.20 | Cumulative CGPA: 8.95",
        ],
        table_rows=[
            ("CS3501 Natural Language Processing (4 Credits)", "Grade: O (Outstanding)"),
            ("CS3502 Machine Learning Techniques (4 Credits)", "Grade: A+"),
            ("CS3503 Database Management Systems (3 Credits)", "Grade: A+"),
        ],
    )
    created.append(p4)

    # 5. Legal TXT
    p5 = SAMPLES_DIR / "Mutual_NDA_Agreement.txt"
    p5.write_text(
        "MUTUAL NON-DISCLOSURE AGREEMENT (NDA)\n"
        "This Agreement is executed on 10 May 2026 between Apex Systems Pvt Ltd (Disclosing Party) "
        "and Arjun Sundaram (Receiving Party) at Chennai.\n"
        "WHEREAS both parties wish to evaluate a confidential software partnership:\n"
        "1. Confidentiality Obligation: Receiving Party covenants to protect all proprietary source code, "
        "trade secrets, and financial records for a term of three (3) years.\n"
        "2. Remedies & Arbitration: Unauthorized disclosure entitles the aggrieved party to injunctive relief "
        "and indemnification. Any dispute shall be resolved via binding arbitration under governing law.\n"
        "IN WITNESS WHEREOF the parties have set their hands and seals.\n",
        encoding="utf-8",
    )
    created.append(p5)

    # 6. Bank Statement TXT
    p6 = SAMPLES_DIR / "Monthly_Bank_Statement.txt"
    p6.write_text(
        "STATE BANK OF INDIA - MONTHLY SAVINGS ACCOUNT STATEMENT\n"
        "Account Holder: Divya Menon | Account No: XXXX-XXXX-4821 | IFSC: SBIN0004120\n"
        "Statement Period: 01 November 2026 to 30 November 2026\n"
        "Opening Balance: 45,200.00 INR\n"
        "04 Nov | NEFT Salary Payroll Credit | Credit: 68,500.00 | Balance: 113,700.00\n"
        "12 Nov | UPI Merchant Auto-Debit | Debit: 2,450.00 | Balance: 111,250.00\n"
        "19 Nov | ATM Cash Withdrawal | Debit: 5,000.00 | Balance: 106,250.00\n"
        "Closing Available Balance: 106,250.00 INR\n",
        encoding="utf-8",
    )
    created.append(p6)

    # 7. Research TXT
    p7 = SAMPLES_DIR / "IEEE_NLP_Research_Abstract.txt"
    p7.write_text(
        "TITLE: Calibrated Linear Support Vector Machines for Automated Enterprise Document Routing\n"
        "Abstract: Organizations managing sensitive local documents require accurate, explainable text "
        "categorization without cloud latency. We evaluate sublinear word and bigram TF-IDF representations "
        "paired with Platt-calibrated LinearSVC across ten document categories.\n"
        "Experimental Evaluation: Five-fold stratified cross-validation and held-out test splits demonstrate "
        "low Brier calibration loss and sub-second CPU inference compared to deep neural baselines.\n"
        "Keywords: Natural Language Processing, TF-IDF, Support Vector Machines, Ablation Study.\n"
        "References: [1] Joachims (1998), [2] Platt (1999).\n",
        encoding="utf-8",
    )
    created.append(p7)

    # 8. Out-of-domain / Review TXT
    p8 = SAMPLES_DIR / "General_Cooking_Recipe.txt"
    p8.write_text(
        "HOMEMADE TOMATO BASIL PASTA RECIPE\n"
        "Ingredients: Olive oil, 4 cloves chopped garlic, diced ripe tomatoes, fresh basil leaves, spaghetti.\n"
        "Instructions: Heat olive oil in a skillet, saute garlic until fragrant, add tomatoes and simmer 20 minutes. "
        "Toss with boiled pasta and serve warm.\n",
        encoding="utf-8",
    )
    created.append(p8)

    return created


if __name__ == "__main__":
    files = create_all_samples()
    print(f"Created {len(files)} sample files in {SAMPLES_DIR}:")
    for f in files:
        print(f" - {f.name}")
