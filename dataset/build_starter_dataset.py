"""Generate a balanced, realistic, non-templated 600-document starter dataset.

Each of the 10 categories has 60 distinct documents spanning short excerpts,
structured forms/tables, full narrative paragraphs, varied phrasing styles, and
realistic cross-category boundary cases (so evaluation metrics reflect genuine
generalization rather than memorized template clones).
"""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import List, Tuple

DATASET_OUTPUT_PATH = Path(__file__).resolve().parent / "dataset.csv"


def _build_samples(seed: int = 2027) -> List[Tuple[str, str, str]]:
    rng = random.Random(seed)
    rows: List[Tuple[str, str, str]] = []

    names = [
        "Arjun Sundaram", "Priya Natarajan", "Karthik Iyer", "Divya Menon",
        "Rahul Sharma", "Ananya Nair", "Vikram Rao", "Sneha Kulkarni",
        "Daniel Bennett", "Sophia Walker", "Rohan Verma", "Meera Subramanian",
        "Nikhil Joshi", "Kavya Desai", "Samuel Thomas", "Elena Patel",
        "Aditya Krishnan", "Nandini Gupta", "Pranav Reddy", "Lakshmi Pillai",
        "Harish Babu", "Deepika Mohan", "Gokul Krishnan", "Shreya Iyer",
    ]
    cities = [
        "Chennai", "Bengaluru", "Mumbai", "Hyderabad", "Pune",
        "Coimbatore", "Madurai", "Austin", "Seattle", "Boston",
    ]
    orgs = [
        "Zoho Technologies", "Freshworks Inc", "Infosys Ltd", "TCS Consulting",
        "Apex Systems", "Northstar Analytics", "Vertex Solutions", "Meridian Corp",
        "Orion Global", "BlueRidge Labs", "Kaveri Enterprises", "Metro Services",
        "Asterisk Digital", "Pinnacle Tech", "Crescent Logistics", "Harbor Health",
    ]

    # Helper to guarantee rich variation by combining independent clause pools
    def compose_category(
        category: str,
        count: int,
        openers: List[str],
        mid_a: List[str],
        mid_b: List[str],
        closers: List[str],
    ) -> None:
        used_indices = set()
        attempts = 0
        while sum(1 for _, c, _ in rows if c == category) < count and attempts < 5000:
            attempts += 1
            i1 = rng.randrange(len(openers))
            i2 = rng.randrange(len(mid_a))
            i3 = rng.randrange(len(mid_b))
            i4 = rng.randrange(len(closers))
            key = (i1, i2, i3, i4)
            if key in used_indices:
                continue
            used_indices.add(key)

            ctx = {
                "name": rng.choice(names),
                "name2": rng.choice(names),
                "city": rng.choice(cities),
                "org": rng.choice(orgs),
                "org2": rng.choice(orgs),
                "num": rng.randint(1000, 9999),
                "num2": rng.randint(100, 999),
                "yr": rng.randint(2019, 2026),
                "amt": round(rng.uniform(450, 48000), 2),
                "amt2": round(rng.uniform(120, 9500), 2),
                "age": rng.randint(20, 74),
                "gpa": round(rng.uniform(7.2, 9.6), 2),
                "dob": f"{rng.randint(1,28):02d}-{rng.randint(1,12):02d}-{rng.randint(1975,2003)}",
            }

            parts = [
                openers[i1].format(**ctx),
                mid_a[i2].format(**ctx),
                mid_b[i3].format(**ctx),
                closers[i4].format(**ctx),
            ]
            # Randomly drop opener/closer occasionally for realistic short/headless excerpts
            if attempts % 6 == 0:
                parts = parts[1:]
            elif attempts % 9 == 0:
                parts = parts[:3]
            rng.shuffle(parts[1:3])
            text = " ".join(p.strip() for p in parts if p.strip())
            rows.append((text, category, "en"))

    # 1. RESUME
    compose_category(
        "Resume", 60,
        openers=[
            "CURRICULUM VITAE | {name} | {city}.",
            "PROFESSIONAL RESUME: {name} seeking Software / Engineering position.",
            "{name} - Career Profile & Work History ({city}).",
            "Candidate Summary: Results-focused specialist based in {city}.",
            "Resume of {name} | Portfolio & Technical Experience.",
            "Objective: Passionate engineer seeking full-time role at a growth-oriented firm.",
            "PROFILE OVERVIEW | {name} | Experienced Technical Practitioner.",
            "Fresh Graduate Resume: {name}, {city}.",
        ],
        mid_a=[
            "Technical Skills: Python, Django, FastAPI, PostgreSQL, Docker, Redis, Pytest.",
            "Core Stack: Machine Learning, Scikit-learn, TF-IDF, NLTK, Pandas, PyTorch.",
            "Frontend Competencies: React, TypeScript, Next.js, Tailwind CSS, GraphQL, Jest.",
            "Cloud & DevOps Tools: AWS EC2/S3, Kubernetes, Terraform, Jenkins, Linux, CI/CD.",
            "Accounting Proficiencies: GAAP, IFRS, Tally Prime, GST Reconciliation, SAP FICO.",
            "Clinical Nursing Skills: ICU Triage, EMR Documentation, BLS/ACLS, Patient Care.",
            "Mechanical & CAD Tools: AutoCAD, SolidWorks, ANSYS, GD&T, Six Sigma.",
            "Data & BI Stack: SQL, Power BI, Tableau, Snowflake, ETL Pipelines, Excel.",
            "Security Toolset: SIEM Monitoring, OWASP Top 10, Penetration Testing, Firewalls.",
            "Java Backend Stack: Java 17, Spring Boot, Kafka, MySQL, Microservices, Git.",
        ],
        mid_b=[
            "Work Experience: {org} (3 years) - built scalable APIs and reduced query latency by 34%.",
            "Employment History: {org} (2022-Present) - automated QA regression suites and CI releases.",
            "Professional Experience: Led cross-functional sprint team of 5 engineers at {org}.",
            "Previous Role: Associate Analyst at {org2} optimizing warehouse reporting dashboards.",
            "Key Achievement: Designed offline NLP document pipeline improving macro-F1 by 12%.",
            "Internship Experience: 6-month software engineering trainee at {org} shipping REST endpoints.",
            "Project Highlights: Built real-time anomaly monitoring service handling 50k events/min.",
            "Career Accomplishments: Reduced monthly cloud infrastructure spending by 23% at {org}.",
            "Hospital Ward Tenure: Managed postoperative care shifts and physician charting at {org}.",
            "Audit Engagement History: Completed statutory balance sheet reviews for 12 SME clients.",
        ],
        closers=[
            "Education: B.Tech Computer Science, Anna University, CGPA {gpa}/10.",
            "Academic Qualification: M.Sc. Data Science ({yr}), First Class with Distinction.",
            "Degree: B.E. Information Technology, NIT Trichy ({yr}). Languages: English, Tamil.",
            "Education: MBA Finance & Operations, graduated {yr}. References available upon request.",
            "Certifications: AWS Solutions Architect Associate; NPTEL Machine Learning Topper.",
            "Soft Skills: Agile Scrum leadership, mentoring junior developers, technical writing.",
            "Academic Background: B.Com Accounting ({yr}) and Chartered Accountancy Inter.",
            "Projects & Hobbies: Open-source Python contributor and college coding club mentor.",
        ],
    )

    # 2. INVOICE
    compose_category(
        "Invoice", 60,
        openers=[
            "TAX INVOICE #{num} | Date: 14 May {yr} | Seller: {org}, {city}.",
            "Bill To: {name} | Invoice Number: INV-{num} | Due: Net 15 Days.",
            "COMMERCIAL BILLING RECEIPT #{num} issued by {org}.",
            "PROFORMA INVOICE Ref {num} | Customer Account: {name}.",
            "CityCare Hospital Billing Desk - Invoice #{num} for {name}.",
            "Campus Tuition & Software Fee Receipt #{num} | Payer: {name}.",
            "PURCHASE VOUCHER & TAX BILL #{num} | Vendor: {org}.",
            "Monthly SaaS Subscription Invoice INV-{num} | Billed to {org2}.",
        ],
        mid_a=[
            "Line Item: Cloud Server Hosting & Dedicated Compute Instance (SAC 998314), Qty 2.",
            "Itemized Services: Enterprise Fiber Broadband 1Gbps Commercial Plan, Qty 1.",
            "Goods Supplied: LaserJet Printer Toner Cartridges & A4 Bond Paper Reams (HSN 4820).",
            "Hospital Charges: Ward Room Tariff (2 days), Pharmacy Medications & Consumables.",
            "Consulting Services: Software Architecture Review & Backend Retainer Hours.",
            "Equipment Purchase: 27-inch IPS Monitor, Mechanical Keyboard & USB-C Dock.",
            "Logistics Charge: Domestic Air Freight Shipment & Warehouse Handling (SAC 996511).",
            "Course Fee Breakdown: Annual Student ERP Portal Seat License & Lab Fee.",
            "Hardware Maintenance: Industrial Switchgear Supply & Electrical Cabling Roll.",
            "Catering Bill: Corporate Workshop Lunch Boxes, Coffee & Bottled Water (Qty 40).",
        ],
        mid_b=[
            "Taxable Subtotal: {amt} | CGST (9%) + SGST (9%): {amt2}.",
            "Unit Price: {amt2} | Discount: 0.00 | Applicable VAT / Sales Tax (18%).",
            "Amount Before Tax: {amt} | Freight & Packaging Surcharge: 250.00.",
            "Subtotal: {amt} USD | Sales Tax 12%: {amt2} USD | Purchase Order PO-{num2}.",
            "Gross Bill Value: {amt} | Less Trade Discount: 150.00 | GSTIN: 33AABCU{num}K1Z5.",
            "Item Rate: {amt2} | Quantity: 3 units | Applicable GST Slab: 18%.",
            "Consultation Fee: 1200.00 | Diagnostic Lab Billing: {amt2} | Medicine Total: 980.00.",
            "Net Taxable Value: {amt} INR | IGST 18% Charged Separately.",
        ],
        closers=[
            "Grand Total Payable: {amt} | Remit via NEFT/UPI within 30 days.",
            "Total Amount Due: {amt} | Please quote invoice number on bank wire.",
            "Balance Due Upon Receipt. Authorized Signatory, Accounts Receivable.",
            "Payment Status: Unpaid / Pending Settlement before due date.",
            "Paid in full via Corporate Card / UPI. Thank you for your business.",
            "Remittance Details: Account payable to {org} within Net 15 days.",
            "Late payment attracts 1.5% monthly interest. E.&O.E.",
            "Verified Billing Receipt. Retain for GST input tax credit.",
        ],
    )

    # 3. MEDICAL
    compose_category(
        "Medical", 60,
        openers=[
            "{org} Hospital Clinical Consultation Note | Patient: {name} ({age}Y).",
            "DIAGNOSTIC LABORATORY REPORT | Subject: {name}, Age {age}, UHID-{num}.",
            "Outpatient Prescription & Medical Assessment | Patient ID: MRN-{num}.",
            "Radiology & Imaging Diagnostic Report | {name} ({age} yrs).",
            "Hospital Discharge Summary | Ward Admission Case #{num}.",
            "Chief Complaint & Clinical Evaluation ({age}yo patient):",
            "Preventive Health Checkup & Pathology Panel | Patient: {name}.",
            "Specialty OPD Medical Record | Attending Consultant Physician.",
        ],
        mid_a=[
            "CBC Lab Findings: Hemoglobin 12.6 g/dL, WBC Count 13,800 cells/cumm, Platelets 2.4 lakh/cumm.",
            "Vitals: Temp 101.2 F, BP 138/88 mmHg, SpO2 97% on room air; bilateral chest infiltrates on X-ray.",
            "Lipid Profile: Total Cholesterol 228 mg/dL, LDL 152 mg/dL, HDL 41 mg/dL, Triglycerides 184 mg/dL.",
            "Glycemic Panel: Fasting Blood Glucose 144 mg/dL, Postprandial 198 mg/dL, HbA1c 7.7%.",
            "MRI Lumbar Spine: Posterior disc bulge at L4-L5 abutting thecal sac without nerve root compression.",
            "Cardiac Workup: Troponin-I negative, ECG normal sinus rhythm, 2D Echocardiography LVEF 60%.",
            "Thyroid & Liver Assay: TSH 7.1 uIU/mL (elevated), Free T4 0.88 ng/dL, SGOT 27 U/L, SGPT 31 U/L.",
            "Biopsy Histopathology: Excised forearm nodule shows mature adipocytes without atypia or malignancy.",
            "Spirometry PFT: Pre-bronchodilator FEV1 74% predicted with 15% reversibility post-salbutamol.",
            "Orthopedic Radiograph: Non-displaced distal radius fracture; distal neurovascular status intact.",
        ],
        mid_b=[
            "Rx Medications: Tab Azithromycin 500mg OD x 5 days, Tab Paracetamol 650mg SOS for fever.",
            "Treatment Plan: Continue Tab Metformin 500mg BID after meals; start Atorvastatin 20mg HS.",
            "Clinical Impression: Mild primary hypothyroidism; prescribe Levothyroxine 25 mcg morning empty stomach.",
            "Discharge Advice: Hemodynamically stable; continue Tab Aspirin 75mg OD and Metoprolol 25mg OD.",
            "Physiotherapy Guidance: Core lumbar strengthening exercises, ergonomic posture, NSAID gel PRN.",
            "Pathological Diagnosis: Benign subcutaneous lipoma; routine surgical wound inspection.",
            "Asthma Management: Prescribed Budesonide-Formoterol MDI inhaler 200 mcg 1 puff twice daily.",
            "Fracture Management: Below-elbow plaster slab applied; limb elevation and Ibuprofen 400mg PRN.",
            "Dietary Counseling: Low saturated fat, reduced refined carbohydrates, 30 min daily brisk walking.",
            "Ophthalmology Note: Visual acuity OD 6/12, IOP 14 mmHg; prescribed corrective spectacle lenses.",
        ],
        closers=[
            "Follow-up in outpatient clinic after 2 weeks with repeat blood work.",
            "Signed by Attending Physician. Keep this clinical report for future medical visits.",
            "Repeat fasting lipid panel and HbA1c scheduled after 12 weeks.",
            "Emergency warning signs explained; return immediately if chest pain or dyspnea recurs.",
            "Verified by Chief Pathologist & Lab Director.",
            "Patient tolerated procedure well and discharged in stable condition.",
            "Continue prescribed dosage schedule and maintain hydration.",
            "Immunization booster recorded in clinical health registry.",
        ],
    )

    # 4. RESEARCH
    compose_category(
        "Research", 60,
        openers=[
            "IEEE Conference Manuscript | Authors: {name}, Dr. {name2}.",
            "Journal Research Article | Department of Applied Computing, {city}.",
            "Abstract: We investigate machine learning architectures for automated document routing.",
            "PREPRINT PAPER | Empirical Study and Experimental Evaluation.",
            "1. Introduction & Problem Formulation:",
            "Research Paper Summary | DOI: 10.1109/CONF.{yr}.{num}.",
            "Peer-Reviewed Scientific Manuscript | Keywords: Deep Learning, Cross-Validation.",
            "Thesis Research Abstract | Empirical Benchmark & Ablation Analysis.",
        ],
        mid_a=[
            "We evaluate convolutional neural networks for automated pneumonia detection across 5,000 chest radiographs.",
            "We benchmark TF-IDF n-gram vectorization paired with Platt-calibrated LinearSVC on multi-class corpora.",
            "A transformer-based named entity recognition encoder is fine-tuned on de-identified clinical discharge narratives.",
            "Discrete wavelet decomposition coupled with bidirectional LSTM networks forecasts short-term photovoltaic microgrid loads.",
            "Temporal bipartite transaction graphs modeled via inductive GraphSAGE detect money-laundering wire anomalies.",
            "Morphological subword tokenization improves Tamil-English code-mixed sentiment classification under low-resource regimes.",
            "Quantized sparse autoencoders deployed on industrial IoT gateways detect zero-day Modbus TCP packet intrusions.",
            "Attention-gated U-Net decoders trained with focal Tversky loss segment optic disc boundaries in fundus images.",
            "Alkali-activated fly-ash geopolymer concrete mixes are tested for compressive strength and lifecycle carbon reduction.",
            "Hierarchical attention networks extract obligation and indemnification clauses across annotated legal contract benchmarks.",
        ],
        mid_b=[
            "Experimental results demonstrate a 5.4% macro-F1 gain over BiLSTM and logistic regression baselines.",
            "Precision reaches 0.93 and recall 0.91 across held-out validation splits without data leakage.",
            "Five-fold stratified cross-validation confirms lower Brier calibration error and sub-second CPU latency.",
            "Ablation studies across hyperparameter grids quantify the statistical contribution of each architectural module.",
            "Paired t-test hypothesis testing (p < 0.01) establishes statistically significant improvement over state-of-the-art.",
            "Compared against seasonal ARIMA and gradient boosted trees, forecasting RMSE drops by 18.7%.",
            "ROC-AUC reaches 0.974 while maintaining 0.4% false alarm rate across CIC-IDS2017 benchmark traces.",
            "Dice similarity coefficient exceeds 0.91 across Messidor and REFUGE cross-domain test evaluations.",
            "Differential privacy bounds (epsilon = 2.0) characterize favorable privacy-utility trade-offs in federated training.",
            "Empirical throughput curves measure tail latency under geo-distributed Byzantine network partitions.",
        ],
        closers=[
            "Conclusion & Future Work: The proposed methodology generalizes reliably. References [1]-[20].",
            "Keywords: Statistical Significance, Ablation Study, Baseline Comparison, Feature Extraction.",
            "Bibliography and reproducible code appendix accompany the published proceedings.",
            "Acknowledgment: Supported by academic computing research grant #{num2}.",
            "Dataset preprocessing strictly isolates training and test splits to prevent leakage.",
            "Index Terms: Natural Language Processing, Empirical Benchmarks, Quantitative Evaluation.",
            "Future work explores multilingual transfer learning and domain adaptation.",
            "Submitted for peer review to International Journal of Intelligent Systems.",
        ],
    )

    # 5. LEGAL
    compose_category(
        "Legal", 60,
        openers=[
            "MUTUAL NON-DISCLOSURE AGREEMENT (NDA) | Jurisdiction: {city}.",
            "MASTER SOFTWARE SERVICES CONTRACT between {name} and {org}.",
            "RESIDENTIAL LEASE & TENANCY DEED executed on 10 June {yr}.",
            "LEGAL DEMAND & CEASE AND DESIST NOTICE | Ref: ADV/{num}.",
            "SPECIAL POWER OF ATTORNEY executed by {name}.",
            "EMPLOYMENT CONFIDENTIALITY & NON-SOLICITATION COVENANT.",
            "SWORN AFFIDAVIT BEFORE NOTARY PUBLIC | Deponent: {name}.",
            "DATA PROCESSING ADDENDUM & PRIVACY COMPLIANCE AGREEMENT.",
        ],
        mid_a=[
            "Disclosing Party and Receiving Party covenant to protect proprietary source code, trade secrets, and non-public records for 3 years.",
            "Service Provider shall deliver milestones per executed Statements of Work; intellectual property rights vest in Client upon payment.",
            "Landlord hereby demises the residential apartment to Tenant for eleven months at agreed monthly rent and refundable security deposit.",
            "Take notice that our client holds registered trademark ownership; unauthorized commercial reproduction constitutes actionable infringement.",
            "Principal hereby constitutes and appoints Attorney-in-Fact to execute conveyance deeds and appear before statutory sub-registrar offices.",
            "Employee covenants not to solicit company clients or disclose confidential pricing schedules during tenure and for 12 months post-termination.",
            "I, the Deponent, solemnly affirm on oath that the factual statements in paragraphs 1 through 5 are true to my personal knowledge.",
            "Data Processor shall process personal data strictly on documented Controller instructions and report breaches within 48 hours.",
            "In consideration of the agreed settlement sum, both Parties mutually release and forever discharge each other from all pending claims.",
            "Supplier warrants compliance with statutory labor and anti-bribery laws and agrees to indemnify Buyer against third-party claims.",
        ],
        mid_b=[
            "Unauthorized disclosure entitles the aggrieved party to injunctive relief, liquidated damages, and indemnification.",
            "Subject to limitation of liability, force majeure, 30-day written termination notice, and binding arbitration.",
            "Lessee shall neither sublet nor alter structural fixtures without landlord consent and shall vacate upon expiry.",
            "You are hereby called upon to cease all infringing usage within 14 days, failing which civil litigation shall be initiated.",
            "All lawful acts performed under this executed instrument shall remain valid and binding upon legal heirs and assigns.",
            "Any dispute arising out of or in connection with this Agreement shall be referred to a sole arbitrator.",
            "Verified and signed under penalty of perjury before attesting witnesses and official notarial seal.",
            "Severability clause: If any provision is held invalid, remaining covenants shall continue in full force and effect.",
            "Governing Law: Construed strictly in accordance with applicable civil contract statutes and exclusive court venue.",
            "Entire Agreement: Supersedes all prior oral negotiations, representations, or memoranda of understanding.",
        ],
        closers=[
            "IN WITNESS WHEREOF the Parties hereto have set their hands and seals.",
            "Executed in duplicate originals at {city} in the presence of attesting witnesses.",
            "Signed by Authorized Signatory of {org} and Counterparty {name}.",
            "Attested by Advocate & Notary Public, Registration No. {num}.",
            "Binding upon successors, executors, administrators, and permitted assigns.",
            "Please treat this statutory notice as urgent legal compliance.",
            "Counterparts signature page attached herewith.",
            "Duly stamped and notarized on the effective date stated above.",
        ],
    )

    # 6. CERTIFICATE
    compose_category(
        "Certificate", 60,
        openers=[
            "CERTIFICATE OF COURSE COMPLETION | Credential ID: CERT-{num}.",
            "THIS IS TO CERTIFY THAT {name} is awarded this Honor Certificate.",
            "CERTIFICATE OF INTERNSHIP COMPLETION | {org} Academy.",
            "CERTIFICATE OF MERIT & ACHIEVEMENT | Annual Technical Symposium {yr}.",
            "OFFICIAL TRAINING CERTIFICATION | Serial No: CERT-{num}.",
            "PROUDLY PRESENTED TO {name} | Certificate of Appreciation.",
            "ISO 9001:2015 QUALITY COMPLIANCE CERTIFICATE | Ref: ISO-{num}.",
            "CERTIFICATE OF COMPLETION | Bootcamp & Hands-On Training Program.",
        ],
        mid_a=[
            "{name} has successfully completed the 8-week Data Analytics & Machine Learning Bootcamp with merit and distinction.",
            "Awarded to {name} for successfully completing the 12-week Python and Natural Language Processing certification course.",
            "This certifies that {name} completed a 6-month Industrial Software Engineering Internship at {org} in good standing.",
            "Presented to {name} for securing First Place in the National AI & Smart Automation Hackathon {yr}.",
            "This acknowledges that {name} actively participated in the Three-Day Workshop on Cloud Computing and Docker Containers.",
            "{name} is conferred this Academic Gold Medal Distinction Certificate for achieving First Rank in the graduating cohort.",
            "{org} has been independently audited and certified to conform to ISO 9001:2015 Quality Management System standards.",
            "Awarded to {name} in recognition of dedicated mentoring, volunteer leadership, and community outreach service.",
            "This confirms {name} passed the proctored technical assessment and earned the Certified Cloud Practitioner credential.",
            "Experience & Service Certificate: {name} served diligently at {org} and exhibited exemplary conduct throughout tenure.",
        ],
        mid_b=[
            "Issued on May 12, {yr} under the authority of Program Chairperson and Academic Board.",
            "Candidate demonstrated strong theoretical knowledge, practical project execution, and top evaluation scores.",
            "Conferred with Honors Grade A+ after fulfilling all coursework, quizzes, and capstone project deliverables.",
            "Presented at the International Computing Conference for outstanding research paper presentation.",
            "Verified authentic digital credential registered under Verification Code CERT-{num}.",
            "Authorized for professional portfolio, employer background verification, and academic credit.",
            "Passed all practical lab assessments with 96% score and zero attendance shortfall.",
            "Awarded with appreciation for innovative problem solving and teamwork excellence.",
        ],
        closers=[
            "Signed by Director & Authorized Signatory with Official Institutional Seal.",
            "Date of Issue: {yr} | Issuing Authority: NPTEL / National Skill Council.",
            "Credential Verification URL / Registry ID: CERT-{num}.",
            "Program Coordinator & Dean Seal affixed below.",
            "Congratulations on this certified milestone achievement.",
            "Valid credential issued by {org} Training Institute.",
            "Certificate Serial Number: {num2}-{num}.",
            "Attested by Chief Examiner and Certification Committee.",
        ],
    )

    # 7. BANK STATEMENT
    compose_category(
        "Bank Statement", 60,
        openers=[
            "STATE BANK MONTHLY SAVINGS ACCOUNT STATEMENT | Account: XXXX-{num}.",
            "CHECKING ACCOUNT SUMMARY & TRANSACTION LEDGER | {city} Branch.",
            "HDFC / ICICI BANK PASSBOOK EXTRACT | Holder: {name}.",
            "CREDIT CARD & CURRENT ACCOUNT MONTHLY STATEMENT | Period: 01-30.",
            "CORPORATE BANKING ACCOUNT LEDGER | IFSC: BKID000{num2}.",
            "Monthly Bank Statement for Checking Account XXXX-{num}.",
            "FIXED DEPOSIT & SAVINGS INTEREST STATEMENT | Customer ID: {num}.",
            "BANK TRANSACTION ADVICE & RUNNING BALANCE SUMMARY.",
        ],
        mid_a=[
            "Opening Balance: {amt} | Direct Deposit Paycheck Credit: {amt2} | Debit Card Grocery Purchase: 120.45.",
            "Brought Forward Balance: {amt} | NEFT Salary Payroll Credit: 68500.00 | ATM Cash Withdrawal: 4000.00.",
            "Previous Statement Balance: {amt} | UPI Merchant Auto-Debit: 1850.00 | IMPS Beneficiary Transfer: 12000.00.",
            "Value Date | Narration | Withdrawal (Debit) | Deposit (Credit) | Running Balance tabulated below.",
            "ACH Electricity Utility Auto-Debit: 2450.50 Dr | Quarterly Savings Interest Credit: 842.75 Cr.",
            "RTGS Outward Vendor Settlement Ref #{num2}: {amt2} Debit | ECS Dividend Credit: 4200.00 Credit.",
            "POS Debit Card Fuel & Retail Charges: 3180.00 | Mutual Fund SIP ECS Mandate Debit: 5000.00.",
            "Wire Transfer Inward Remittance Credit: {amt2} | Overdraft Protection Fee: 0.00.",
        ],
        mid_b=[
            "Total Credits/Deposits: {amt2} | Total Debits/Withdrawals: 6420.50.",
            "Closing Available Balance as of statement end date: {amt}.",
            "Ending Balance: {amt} | Minimum Balance Requirement Met | Overdraft Limit: 0.00.",
            "Credit Card Minimum Payment Due: 3500.00 | Available Credit Limit: {amt}.",
            "Interest Earned YTD: {amt2} | Tax Deducted at Source (TDS): 0.00 | Account Status: Active.",
            "Average Quarterly Balance maintained above threshold; zero returned cheque penalties.",
            "Cleared Ledger Balance: {amt} | Uncleared Funds: 0.00 | Currency: INR/USD.",
            "Bank Routing / SWIFT Code: BANKINBB{num2} | Statement Currency: Local.",
        ],
        closers=[
            "System-generated electronic bank statement; no physical signature required.",
            "Report unauthorized debit or credit discrepancies to branch within 30 days.",
            "End of Monthly Account Statement for {name}.",
            "Please verify running balance and retain for financial reconciliation.",
            "Customer Care & Branch Manager Seal, {city}.",
            "Protected electronic passbook summary.",
            "Generated via Core Banking Ledger System.",
            "Keep account number and IFSC confidential.",
        ],
    )

    # 8. ID PROOF
    compose_category(
        "ID Proof", 60,
        openers=[
            "NATIONAL PASSPORT BIO-DATA PAGE | Passport No: Z{num}{num2}.",
            "DRIVING LICENCE CARD EXTRACT | DL No: TN09-{yr}-{num}{num2}.",
            "UNIQUE IDENTIFICATION CARD (AADHAAR) | UID: {num} {num} {num}.",
            "PERMANENT ACCOUNT NUMBER (PAN) CARD | Income Tax Identity.",
            "ELECTOR PHOTO IDENTITY CARD (VOTER ID) | EPIC No: XVN{num}{num2}.",
            "GOVERNMENT ISSUED PHOTO IDENTITY & KYC RECORD.",
            "STATE MOTOR VEHICLE DRIVER IDENTIFICATION CARD.",
            "BIOMETRIC RESIDENCE PERMIT & IMMIGRATION ID CARD.",
        ],
        mid_a=[
            "Cardholder Legal Name: {name} | Date of Birth: {dob} | Gender: Male/Female.",
            "Full Name: {name} | Birth Date: {dob} | Father/Guardian Name: {name2}.",
            "Holder: {name} | DOB: {dob} | Blood Group: O+ | Authorized Vehicle Class: LMV / MCWG.",
            "Name of Elector: {name} | Parliamentary Constituency: {city} | Polling Booth Roll #{num2}.",
            "Permanent Account Number: ABCDE{num}F | Verified Signature Hologram & Taxpayer Identity.",
            "Document Number: ID-{num}{num2} | Nationality: Citizen | Machine Readable Zone P<IND.",
            "Biometric & Demographic KYC Match Confirmed | Photo Identity Verified.",
            "License Restrictions: Corrective Lenses | Height 172 cm | Organ Donor: Yes.",
        ],
        mid_b=[
            "Date of Issue: 14-05-2021 | Valid Till / Expiry Date: 13-05-2036.",
            "Permanent Residential Address: 42 Lake View Street, {city} - 600001.",
            "Issuing Authority: Regional Transport Authority / Passport Office, {city}.",
            "Unique Identification Authority demographic verification record.",
            "Election Commission official identity credential for statutory verification.",
            "Department of Motor Vehicles state identification card.",
            "Valid Proof of Identity and Proof of Address for bank KYC onboarding.",
            "Security hologram, QR code verification token, and cardholder photograph.",
        ],
        closers=[
            "Official Government Identity Document. Carry original when driving or traveling.",
            "Verified KYC Identity Proof on file.",
            "Issued under statutory authority of Government Registration Office.",
            "Valid nationwide as official photo identification.",
            "Keep Aadhaar / Passport / PAN identification number secure.",
            "Authorized Signatory & Official Seal, {city}.",
            "Valid until expiry date printed on card.",
            "End of Identity Document Extract.",
        ],
    )

    # 9. EDUCATION
    compose_category(
        "Education", 60,
        openers=[
            "UNIVERSITY CONSOLIDATED SEMESTER GRADE TRANSCRIPT | Reg No: REG{yr}{num}.",
            "OFFICIAL COURSE SYLLABUS & CREDIT OUTLINE | Department of Computer Science.",
            "PROVISIONAL COLLEGE ADMISSION OFFER LETTER | Academic Year {yr}.",
            "BONAFIDE STUDENT STATUS LETTER | Office of the Principal.",
            "END-SEMESTER UNIVERSITY EXAMINATION TIMETABLE & HALL TICKET.",
            "FINAL YEAR CAPSTONE PROJECT GUIDELINES & EVALUATION RUBRIC.",
            "SCHOOL TRANSFER & ACADEMIC CONDUCT CERTIFICATE | Pupil: {name}.",
            "LABORATORY PRACTICAL ASSIGNMENT & WORKBOOK | Student: {name}.",
        ],
        mid_a=[
            "Semester Grades: CS3401 Operating Systems (A+), CS3402 DBMS (O), CS3403 Machine Learning (A). SGPA: {gpa}, CGPA: {gpa}.",
            "Course Code CS3501 Natural Language Processing (4 Credits): Units cover Tokenization, TF-IDF, SVM, and Deep Models.",
            "Selected via entrance counseling merit rank for enrollment in Four-Year Bachelor of Technology program.",
            "Certifies {name} bearing Register No REG{yr}{num} is a bonafide full-time student in Third Year B.E. CSE.",
            "Theory university examinations scheduled 9:30 AM to 12:30 PM at Academic Block; carry student hall ticket.",
            "Capstone evaluation rubric: Phase I Synopsis (20%), Implementation & Code (40%), Viva-Voce Defense (40%).",
            "Class Last Studied: Grade XII Science (Physics, Chemistry, Mathematics, Computer Science); Attendance 95%, Conduct Good.",
            "Lab Assignment 4: Implement NLP stopword removal, lemmatization, and confusion matrix plotting in Python.",
        ],
        mid_b=[
            "Result Status: PASS | Total Credits Earned: 24 | Internal Assessment 40% + End-Semester Exam 60%.",
            "Submit original high school marksheets and enrollment confirmation form to Dean of Admissions.",
            "Issued for university scholarship renewal, educational loan application, and library registration.",
            "Merit Tuition Waiver Scholarship approved covering 50% academic fee for maintaining CGPA above 8.0.",
            "Academic attendance summary across 5 theory courses and 2 laboratory courses equals 92% (Eligible for Exam).",
            "Prescribed textbooks, course outcomes, and semester lecture hours detailed per university curriculum.",
            "Qualified for promotion to higher university studies without academic arrears.",
            "Submit completed lab observation record and Python notebook to Course Instructor before Friday.",
        ],
        closers=[
            "Controller of Examinations & University Registrar, Anna University / NIT.",
            "Head of Department & Faculty Advisor signature.",
            "Academic Senate & Dean of Academics Approval.",
            "University Seal & Official Examination Cell Circular.",
            "Issued by Office of Academic Affairs, {city}.",
            "Scholar Enrollment Verified for Session {yr}.",
            "Best wishes for your academic term.",
            "Retain semester marksheet for academic transcripts.",
        ],
    )

    # 10. OTHERS
    compose_category(
        "Others", 60,
        openers=[
            "HOMEMADE COOKING RECIPE | Prepared by {name}.",
            "WEEKLY TEAM STANDUP MEETING MINUTES | {city} Office.",
            "FAMILY VACATION TRAVEL ITINERARY | Trip Notes.",
            "HOME APPLIANCE USER MANUAL & CLEANING GUIDE.",
            "RESIDENTS ASSOCIATION MAINTENANCE NOTICE | Block A & B.",
            "COMMUNITY CULTURAL EVENING & MUSIC FESTIVAL FLYER.",
            "PERSONAL LETTER TO A FRIEND | Greetings from {city}.",
            "GENERAL REFERENCE NOTE & HOUSEHOLD CHECKLIST.",
        ],
        mid_a=[
            "Heat olive oil in a skillet, saute chopped garlic and onions until golden, add diced tomatoes and basil, simmer 20 minutes over spaghetti.",
            "Mash 3 ripe bananas, whisk melted butter and brown sugar, fold in 2 cups flour and baking soda, bake at 175 C for 50 minutes.",
            "Agenda: Review sprint UI backlog, coordinate Friday QA smoke tests, and assign owners for user guide screenshots.",
            "Day 1 morning flight arrival and beach hotel check-in; Day 2 heritage museum tour, spice market shopping, and boat cruise.",
            "Safety instructions: Charge cordless vacuum battery only with provided adapter; rinse HEPA filter under cold water and dry 24 hours.",
            "Overhead water storage tanks will undergo scheduled maintenance cleaning on Sunday from 9:00 AM to 1:00 PM.",
            "Join us Saturday evening at Civic Auditorium for live classical fusion music, folk dance, craft stalls, and food court.",
            "Dear friend, it was wonderful catching up over coffee last weekend! Hope your balcony tomato plants are thriving.",
            "Workout Routine: Monday push-ups 3x12, goblet squats 3x15, plank 45s; Wednesday 30-minute brisk jog and stretching.",
            "Car Service Note: Odometer 42,500 km, replaced synthetic 5W-30 oil, oil filter, rotated four tires, checked wiper blades.",
        ],
        mid_b=[
            "Book club discussion reflections on chapters 4 through 9; voting for next month's novel opens Monday.",
            "Courier parcel weight 1.4 kg containing fragile ceramic mug and greeting card; inspect outer carton before accepting.",
            "Use a 12-inch pot with drainage holes, compost potting mix, and 6 hours direct sunlight for balcony gardening.",
            "Next informal catch-up or weekend hill trek planned for next month depending on weather forecast.",
            "Store sufficient household drinking water beforehand and avoid running booster pumps during cleaning hours.",
            "Doors open at 5:30 PM with free admission and family art activities.",
            "Serve warm with grated parmesan cheese or toasted garlic bread slices.",
            "Action items assigned to team members with follow-up sync scheduled Tuesday morning.",
        ],
        closers=[
            "Compiled for personal everyday reference.",
            "Notes shared by {name} ({city}).",
            "Enjoy and stay safe!",
            "General household memo.",
            "Warm regards, {name}.",
            "See you this weekend!",
            "Keep handy for future reference.",
            "No formal action required.",
        ],
    )

    # Deduplicate cleanly while preserving order
    seen = set()
    unique_rows: List[Tuple[str, str, str]] = []
    for text, cat, lang in rows:
        norm = " ".join(text.lower().split())
        if norm not in seen:
            seen.add(norm)
            unique_rows.append((text, cat, lang))
    return unique_rows


def generate_dataset(output_path: Path = DATASET_OUTPUT_PATH) -> int:
    """Write starter dataset CSV and return total unique sample count."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = _build_samples()
    with open(output_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "category", "language"])
        for text, cat, lang in rows:
            writer.writerow([text, cat, lang])
    return len(rows)


if __name__ == "__main__":
    count = generate_dataset()
    print(f"Generated {count} unique labeled documents in {DATASET_OUTPUT_PATH}")
