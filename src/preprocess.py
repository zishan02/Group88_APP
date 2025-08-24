import os
import argparse
import pandas as pd
import json
from pathlib import Path
from PyPDF2 import PdfReader

def extract_text_from_pdf(pdf_path):
    """Extract plain text from a PDF file."""
    text = []
    try:
        reader = PdfReader(pdf_path)
        for page in reader.pages:
            text.append(page.extract_text() or "")
    except Exception as e:
        print(f"⚠️ Error reading {pdf_path}: {e}")
    return "\n".join(text)

def extract_text_from_csv(csv_path):
    """Extract text from CSV by flattening all cells."""
    try:
        df = pd.read_csv(csv_path)
        return df.to_string()
    except Exception as e:
        print(f"⚠️ Error reading {csv_path}: {e}")
        return ""

def extract_text_from_excel(excel_path):
    """Extract text from Excel by concatenating all sheets."""
    text = []
    try:
        xls = pd.ExcelFile(excel_path)
        for sheet in xls.sheet_names:
            df = xls.parse(sheet)
            text.append(df.to_string())
    except Exception as e:
        print(f"⚠️ Error reading {excel_path}: {e}")
    return "\n".join(text)

def extract_text_from_html(html_path):
    """Extract text from HTML (very simple version)."""
    try:
        with open(html_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        print(f"⚠️ Error reading {html_path}: {e}")
        return ""

def main(args):
    input_dir = Path(args.input_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_docs = {}

    for fname in os.listdir(input_dir):
        fpath = input_dir / fname
        if not fpath.is_file():
            continue

        ext = fpath.suffix.lower()
        print(f"📂 Processing: {fpath}")

        if ext == ".pdf":
            text = extract_text_from_pdf(fpath)
        elif ext == ".csv":
            text = extract_text_from_csv(fpath)
        elif ext in [".xls", ".xlsx"]:
            text = extract_text_from_excel(fpath)
        elif ext in [".htm", ".html"]:
            text = extract_text_from_html(fpath)
        else:
            print(f"⚠️ Unsupported file type: {ext}")
            continue

        all_docs[fname] = text

    # Save everything into one JSON file
    output_file = out_dir / "cleaned.json"
    with output_file.open("w", encoding="utf-8") as f:
        json.dump(all_docs, f, indent=2, ensure_ascii=False)

    print(f"✅ Saved processed text to {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess financial statements")
    parser.add_argument("--input_dir", type=str, default="data/statements",
                        help="Directory with raw statements (PDF, CSV, Excel, HTML)")
    parser.add_argument("--out", type=str, default="data/processed",
                        help="Directory to save processed outputs")
    args = parser.parse_args()
    main(args)
