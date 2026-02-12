# -*- coding: utf-8 -*-
r"""
Cybersecurity risk extraction from UK annual report PDFs (Chris-style output).

Creates:
1) sentence_level_output.csv    -> one row per sentence in relevant paragraphs
2) paragraph_summary_output.csv -> paragraph-level capture stats
3) firm_year_summary.csv        -> one row per PDF (firm-year) summary

Folder:
- Input PDFs:  D:/United Kingdom Test  Reports
- Output:      D:/United Kingdom Test  Reports/_cyber_database_output

INSTALL (Anaconda Prompt):
    pip install pdfplumber pymupdf python-dateutil tqdm pandas
"""

import os
import re
import datetime as dt
from typing import Optional, Tuple, List, Dict

import pandas as pd
from dateutil import parser as dateparser
from tqdm import tqdm


# -----------------------------
# 1) SETTINGS
# -----------------------------
PDF_FOLDER = r"D:\United Kingdom Test  Reports"
OUT_DIR    = r"D:\United Kingdom Test  Reports\_cyber_database_output"
os.makedirs(OUT_DIR, exist_ok=True)

MAX_PAGES_FULLTEXT = None   # None = read all pages; set e.g. 150 if very large PDFs
K_FOLLOW = 10               # "next 10 sentences" after direct-hit within same paragraph


# -----------------------------
# 2) PDF TEXT EXTRACTORS
# -----------------------------
def extract_text_pdfplumber(pdf_path: str, max_pages: Optional[int] = None) -> str:
    import pdfplumber
    text_chunks = []
    with pdfplumber.open(pdf_path) as pdf:
        pages = pdf.pages[:max_pages] if max_pages else pdf.pages
        for p in pages:
            t = p.extract_text() or ""
            if t:
                text_chunks.append(t)
    return "\n".join(text_chunks)

def extract_text_pymupdf(pdf_path: str, max_pages: Optional[int] = None) -> str:
    import fitz  # PyMuPDF
    doc = fitz.open(pdf_path)
    text_chunks = []
    n = doc.page_count
    end = min(n, max_pages) if max_pages else n
    for i in range(end):
        page = doc.load_page(i)
        t = page.get_text("text") or ""
        if t:
            text_chunks.append(t)
    doc.close()
    return "\n".join(text_chunks)

def extract_text(pdf_path: str, max_pages: Optional[int] = None) -> str:
    try:
        return extract_text_pdfplumber(pdf_path, max_pages=max_pages)
    except Exception:
        return extract_text_pymupdf(pdf_path, max_pages=max_pages)


# -----------------------------
# 3) NORMALIZATION + SPLITTING
# -----------------------------
def normalize_text(text: str) -> str:
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def split_paragraphs(text: str) -> List[str]:
    paras = re.split(r"\n\s*\n+", text)
    return [p.strip() for p in paras if p.strip()]

def split_sentences(paragraph: str) -> List[str]:
    p = re.sub(r"\n+", " ", paragraph).strip()
    if not p:
        return []
    sents = re.split(r"(?<=[\.\?\!])\s+(?=[A-Z0-9])", p)
    return [s.strip() for s in sents if s.strip()]


# -----------------------------
# 4) IDENTIFIERS
# -----------------------------
def safe_parse_date(s: str) -> Optional[dt.date]:
    try:
        d = dateparser.parse(s, dayfirst=True, fuzzy=True)
        return d.date()
    except Exception:
        return None

def extract_identifiers(text: str) -> Dict[str, Optional[str]]:
    company_no = None
    m = re.search(r"Company\s+(?:No\.?|number)\s*[:\-]?\s*([A-Z0-9]{4,})", text, flags=re.I)
    if m:
        company_no = m.group(1).strip()

    country = None
    m = re.search(r"Country\s+of\s+registration\s*[:\-]?\s*([A-Za-z &]+)", text, flags=re.I)
    if m:
        country = m.group(1).strip()

    isin = None
    m = re.search(r"\bISIN\b[:\s\-]*([A-Z]{2}[A-Z0-9]{9}[0-9])\b", text, flags=re.I)
    if m:
        isin = m.group(1).upper().strip()

    lei = None
    m = re.search(r"\bLEI\b[:\s\-]*([A-Z0-9]{20})\b", text, flags=re.I)
    if m:
        lei = m.group(1).upper().strip()

    cik = None
    m = re.search(r"\bCIK\b[:\s\-]*([0-9]{5,10})\b", text, flags=re.I)
    if m:
        cik = m.group(1).strip()

    ticker = None
    m = re.search(r"\bTicker\b[:\s\-]*([A-Z0-9\.\-]{1,10})\b", text, flags=re.I)
    if m:
        ticker = m.group(1).upper().strip()

    return {
        "company_number": company_no,
        "country": country,
        "isin": isin,
        "lei": lei,
        "cik": cik,
        "ticker": ticker,
    }

def extract_company_name(text: str, fallback_filename: str) -> str:
    lines = [ln.strip() for ln in text.split("\n")[:80] if ln.strip()]
    candidates = []
    for ln in lines:
        if len(ln) < 8:
            continue
        if re.search(r"annual report|financial statements|strategic report", ln, flags=re.I):
            continue
        candidates.append(ln)

    if candidates:
        for ln in candidates[:20]:
            if re.search(r"\b(limited|ltd|plc|group|holdings)\b", ln, flags=re.I):
                return ln
        return candidates[0]

    base = os.path.splitext(os.path.basename(fallback_filename))[0]
    base = base.replace("_", " ").replace("-", " ")
    base = re.sub(r"\s+", " ", base).strip()
    return base

def extract_fiscal_period(text: str) -> Tuple[Optional[str], Optional[int]]:
    patterns = [
        r"for\s+the\s+year\s+ended\s+([0-9]{1,2}\s+[A-Za-z]{3,}\s+[0-9]{4})",
        r"year\s+ended\s+([0-9]{1,2}\s+[A-Za-z]{3,}\s+[0-9]{4})",
        r"period\s+ended\s+([0-9]{1,2}\s+[A-Za-z]{3,}\s+[0-9]{4})",
        r"ended\s+([0-9]{1,2}\s+[A-Za-z]{3,}\s+[0-9]{4})",
    ]
    for pat in patterns:
        m = re.search(pat, text, flags=re.I)
        if m:
            d = safe_parse_date(m.group(1))
            if d:
                return d.isoformat(), d.year
    return None, None

def make_firm_id(company_number: Optional[str], country: Optional[str], company_name: str) -> str:
    if company_number:
        ctry = (country or "NA").strip().replace(" ", "_")
        return f"{company_number}_{ctry}"
    base = re.sub(r"[^A-Za-z0-9]+", "_", company_name).strip("_")
    return base[:60] if base else "UNKNOWN"


# -----------------------------
# 5) CHRIS-STYLE KEYWORD RULES
# -----------------------------
CTX_CYBER = re.compile(
    r"\b(cyber|network|networks|system|systems|infrastructure|datacenter|data\s*center|"
    r"computer|information\s*system|information\s*technology|it|digital|server|cloud|email|web)\b",
    flags=re.I
)

DIRECT_ALWAYS = re.compile(
    r"\b("
    r"cyber\s*attack|cyberattacks|cyberattack|cybersecurity|cyber\s*security|"
    r"hacker|hacking|phishing|ransomware|malware|ddos|dos|denial\s+of\s+service|"
    r"social\s+engineering|unauthori[sz]ed\s+access|intrusion|security\s+breach|"
    r"breach\s+in\s+security|credential\s+harvesting"
    r")\b",
    flags=re.I
)

AMB_ATTACK = re.compile(r"\battack(?:s|ed|ing)?\b", flags=re.I)
AMB_THREAT = re.compile(r"\bthreat(?:s|en|ened|ening)?\b", flags=re.I)
AMB_BREACH = re.compile(r"\bbreach(?:es|ed|ing)?\b", flags=re.I)
AMB_MALICIOUS = re.compile(r"\bmalicious\b", flags=re.I)

EXCL_ATTACK = re.compile(r"\b(terror|war|contraband|bomb|bombs)\b", flags=re.I)
EXCL_THREAT = re.compile(
    r"\b(terror|simulator|disease|legal\s+action|competitive|competitors|substitute|"
    r"patent|nuclear|life|threaten)\b",
    flags=re.I
)
EXCL_MALICIOUS = re.compile(r"\b(fires?|product\s+sales|warranty\s+claim)\b", flags=re.I)
EXCL_BREACH = re.compile(
    r"\b(fiduciary|covenant|credit|agreement|warranty|warranties|obligations?|"
    r"regulations?|contract|resolution)\b",
    flags=re.I
)

def is_direct_cyber(sentence: str) -> bool:
    s = sentence.strip()
    if not s:
        return False
    if DIRECT_ALWAYS.search(s):
        return True
    if AMB_ATTACK.search(s) and CTX_CYBER.search(s) and not EXCL_ATTACK.search(s):
        return True
    if AMB_THREAT.search(s) and CTX_CYBER.search(s) and not EXCL_THREAT.search(s):
        return True
    if AMB_MALICIOUS.search(s) and CTX_CYBER.search(s) and not EXCL_MALICIOUS.search(s):
        return True
    if AMB_BREACH.search(s) and CTX_CYBER.search(s) and not EXCL_BREACH.search(s):
        return True
    return False


# -----------------------------
# 6) INDIRECT CATEGORIES
# -----------------------------
IT_CORE = re.compile(
    r"\b(network|networks|system|systems|data|information|computer|technology|it|digital|"
    r"infrastructure|server|cloud|email|web|datacenter|data\s*center|database|wifi)\b",
    flags=re.I
)

IND_COMPANY = re.compile(
    r"\b(business|operation|operations|services?|products?|customers?|suppliers?|third\s+part(?:y|ies)|"
    r"collect|store|transmit|retrieve|process|confidential|proprietary|sensitive|critical|"
    r"it\s+systems?|information\s+systems?|information\s+technology|communication|telecommunication|"
    r"facilities|devices|account|accounts|payment\s+card|cardholder|cloud)\b",
    flags=re.I
)

IND_INTERNAL = re.compile(
    r"\b(integrity|reliability|protect|protection|prevent|prevention|monitor|monitors|secure|"
    r"compromise|compromised|failure|failures|access(?:ed)?|gain\s+access|unauthori[sz]ed|"
    r"modified|theft|misuse|misusing|destruction|destroyed|loss|lost|stolen|steal|disclose|"
    r"remediate|remediation|recover|repair|replace|investigate|interruption|interruptions|"
    r"disruption|disruptions|delay|delays|password|user\s+name|user\s+names|break\-?ins?)\b",
    flags=re.I
)

IND_LEGAL = re.compile(
    r"\b(legal|laws?|legislative|regulatory|regulation|liability|liable|lawsuit|lawsuits|litigation|"
    r"investigation|investigations|agency|agencies|penalties|fines?|judgments?|claims?)\b",
    flags=re.I
)

IND_ECON = re.compile(
    r"\b(adverse(?:ly)?|material|harm|harmful|disruptive|negative|reduce|reduced|loss|lose|lost|"
    r"increase|increased|cost|costs|expense|expenses|revenues?|earnings?|financial|margin|"
    r"operating\s+results?|competitive\s+position|reputation|brand|market\s+share|stock\s+price)\b",
    flags=re.I
)

def sentence_type(sentence: str) -> Optional[str]:
    if is_direct_cyber(sentence):
        return "Direct: Description of Cybersecurity Risk"
    if IND_COMPANY.search(sentence) and IT_CORE.search(sentence):
        return "Indirect: Description of Company Business"
    if IND_INTERNAL.search(sentence) and IT_CORE.search(sentence):
        return "Indirect: Description of Internal Consequences"
    if IND_LEGAL.search(sentence):
        return "Indirect: Description of Legal Consequences"
    if IND_ECON.search(sentence):
        return "Indirect: Description of Economic Consequences"
    return None


# -----------------------------
# 7) PARAGRAPH-LEVEL EXTRACTION
# -----------------------------
def process_document_for_sentence_table(full_text: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    paras = split_paragraphs(full_text)

    sentence_rows = []
    para_rows = []

    para_id = 0
    for p in paras:
        para_id += 1
        sents = split_sentences(p)
        if not sents:
            continue

        direct_idx = [i for i, s in enumerate(sents) if is_direct_cyber(s)]
        if not direct_idx:
            continue

        captured = set()
        for i in direct_idx:
            captured.add(i)
            for j in range(i + 1, min(i + 1 + K_FOLLOW, len(sents))):
                captured.add(j)

        total = len(sents)
        captured_count = 0
        direct_count = len(direct_idx)

        for i, s in enumerate(sents, start=1):
            cap = (i - 1) in captured
            if cap:
                captured_count += 1
            stype = sentence_type(s)  # keep type even if "No"
            sentence_rows.append({
                "paragraph_id": para_id,
                "sentence_no": i,
                "sentence_text": s,
                "sentence_captured": "Yes" if cap else "No",
                "sentence_type": stype if stype else "",
            })

        para_rows.append({
            "paragraph_id": para_id,
            "total_sentences": total,
            "direct_sentences": direct_count,
            "captured_sentences": captured_count,
            "capture_rate": captured_count / total if total else 0.0,
        })

    return pd.DataFrame(sentence_rows), pd.DataFrame(para_rows)


# -----------------------------
# 8) MAIN LOOP + EXPORT
# -----------------------------
sentence_all = []
para_all = []
firm_year_rows = []
errors = []

pdf_files = sorted([f for f in os.listdir(PDF_FOLDER) if f.lower().endswith(".pdf")])

for fname in tqdm(pdf_files, desc="Processing PDFs"):
    pdf_path = os.path.join(PDF_FOLDER, fname)
    try:
        raw_text = extract_text(pdf_path, max_pages=MAX_PAGES_FULLTEXT)
        if not raw_text.strip():
            raise ValueError("No text extracted (maybe scanned image PDF).")

        text = normalize_text(raw_text)

        ids = extract_identifiers(text)
        company_name = extract_company_name(text, fallback_filename=fname)
        report_end_date, fiscal_year = extract_fiscal_period(text)
        firm_id = make_firm_id(ids.get("company_number"), ids.get("country"), company_name)

        sentence_df, para_df = process_document_for_sentence_table(text)

        for df_ in (sentence_df, para_df):
            df_["firm_id"] = firm_id
            df_["company_name"] = company_name
            df_["company_number"] = ids.get("company_number")
            df_["country"] = ids.get("country")
            df_["isin"] = ids.get("isin")
            df_["lei"] = ids.get("lei")
            df_["cik"] = ids.get("cik")
            df_["ticker"] = ids.get("ticker")
            df_["report_end_date"] = report_end_date
            df_["fiscal_year"] = fiscal_year
            df_["source_pdf"] = fname

        sentence_all.append(sentence_df)
        para_all.append(para_df)

        n_para = int(para_df.shape[0])
        n_sent_total = int(sentence_df.shape[0])
        n_sent_captured = int((sentence_df["sentence_captured"] == "Yes").sum()) if n_sent_total else 0
        n_direct = int((sentence_df["sentence_type"] == "Direct: Description of Cybersecurity Risk").sum())

        firm_year_rows.append({
            "firm_id": firm_id,
            "company_name": company_name,
            "company_number": ids.get("company_number"),
            "country": ids.get("country"),
            "isin": ids.get("isin"),
            "lei": ids.get("lei"),
            "cik": ids.get("cik"),
            "ticker": ids.get("ticker"),
            "report_end_date": report_end_date,
            "fiscal_year": fiscal_year,
            "source_pdf": fname,
            "relevant_paragraphs_found": n_para,
            "sentences_in_relevant_paragraphs": n_sent_total,
            "captured_sentences": n_sent_captured,
            "direct_sentences": n_direct,
            "capture_rate_over_relevant_paragraphs": (n_sent_captured / n_sent_total) if n_sent_total else 0.0,
        })

    except Exception as e:
        errors.append({"source_pdf": fname, "error": str(e)})

sentence_out = pd.concat(sentence_all, ignore_index=True) if sentence_all else pd.DataFrame()
para_out = pd.concat(para_all, ignore_index=True) if para_all else pd.DataFrame()
firm_year_out = pd.DataFrame(firm_year_rows)

sentence_csv = os.path.join(OUT_DIR, "sentence_level_output.csv")
para_csv = os.path.join(OUT_DIR, "paragraph_summary_output.csv")
firm_year_csv = os.path.join(OUT_DIR, "firm_year_summary.csv")
err_csv = os.path.join(OUT_DIR, "errors_log.csv")

sentence_out.to_csv(sentence_csv, index=False, encoding="utf-8-sig")
para_out.to_csv(para_csv, index=False, encoding="utf-8-sig")
firm_year_out.to_csv(firm_year_csv, index=False, encoding="utf-8-sig")
pd.DataFrame(errors).to_csv(err_csv, index=False, encoding="utf-8-sig")

print("DONE ✅")
print("Sentence-level:", sentence_csv, "rows =", len(sentence_out))
print("Paragraph summary:", para_csv, "rows =", len(para_out))
print("Firm-year summary:", firm_year_csv, "rows =", len(firm_year_out))
print("Errors log:", err_csv)
print("\nPreview firm-year summary:")
print(firm_year_out.head(10))
