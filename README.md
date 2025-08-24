# RAG vs Fine-Tuned QA on Financial Statements

This repo contains a full, open-source implementation to **develop and compare**:
1) **RAG chatbot** (hybrid retrieval: dense + BM25/TF-IDF, optional cross-encoder re-ranking), and
2) **Fine-tuned small LLM** (adapter-based parameter-efficient tuning via LoRA)
on the **same** financial data (last 2 years).

> Uses only open-source packages; no proprietary APIs.

---

## Quickstart (Local)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# (If on Windows, use .venv\Scripts\activate)
```

### Prepare Data
Place your **last two years** of financial statements (PDF/HTML/CSV/TXT) in `data/statements/` and run:
```bash
python src/preprocess.py --input_dir data/statements --out data/clean_corpus.jsonl
```
Then build indices and embeddings:
```bash
python src/build_indices.py --corpus data/clean_corpus.jsonl --out_dir data/index
```

### Run the Streamlit App
```bash
streamlit run src/app_streamlit.py
```
The app supports switching between **RAG** and **Fine-Tuned** modes, shows **confidence**, **latency**, **top sources**, and the **method** used.

### Fine-Tune (Adapters / LoRA)
1. Convert your Q/A pairs to the canonical CSV format (see `data/qa_pairs.csv`).
2. Run baseline then fine-tuning:
```bash
# Baseline (pre-finetune) evaluation on 10 test Qs
python src/finetune.py --eval_only --qa_csv data/qa_pairs.csv --seed 42

# Fine-tune with LoRA adapters
python src/finetune.py --train --qa_csv data/qa_pairs.csv --epochs 3 --lr 5e-5 --batch_size 8 --seed 42 --use_lora
```
This saves the adapter weights to `data/ft_model/`.

### Evaluate & Compare
Prepare evaluation questions in `data/eval_questions.csv` (template provided). Then run:
```bash
python src/evaluate.py --qa_csv data/qa_pairs.csv --eval_csv data/eval_questions.csv --results data/results.csv
```
This produces a **results table** with: question, method, answer, confidence, time (s), and correctness if ground truth provided.

---

## Advanced Techniques (per assignment)
- **RAG advanced option (default mod 5 = 3)**: *Cross-Encoder Re-Ranking* of retrieved chunks (toggle with `--use_cross_encoder` or enable in Streamlit).
- **Fine-tuning advanced option (default mod 5 = 2)**: *Adapter-Based Parameter-Efficient Tuning (LoRA)* for a small generative model (GPT-2 small by default).

> If your group's remainder differs, change configs inside `src/rag_pipeline.py` and `src/finetune.py` (clearly marked).

---

## Guardrails
- **Input Guard (both modes):** Rejects/flags irrelevant or harmful queries using scope checks and a simple safety list.
- **Output Guard (RAG):** Validates numeric claims must appear in retrieved sources; otherwise the answer is marked low-confidence.
- **Output Guard (FT):** If off-domain or low confidence detected, returns “Not in scope” with low confidence.

---

## Report & Submission
- Use `report/Report_Template.md` and export to PDF.
- Include 3 screenshots from Streamlit (answers, confidence, method, time).
- Final ZIP name: `Group_<Number>_RAG_vs_FT.zip`.

---

## Tested Models (small & open-source)
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (dense), TF-IDF/BM25 (sparse)
- **Cross-Encoder (optional):** `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Generator (RAG/FT):** `gpt2` or `distilgpt2` (choose as per VRAM); LoRA adapters via `peft`
- **Tokenizer/Transformers:** Hugging Face

> CPU-only works for small demos; GPU recommended for fine-tuning and faster inference.
