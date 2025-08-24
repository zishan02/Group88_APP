# RAG vs Fine-Tuned QA — Report (Group <Number>)

**Date:** <YYYY-MM-DD>  
**Team Members:** <Names>  
**Data Sources:** <Links / Filenames>

## 1. Objective
Build and compare a RAG system vs a fine-tuned LLM for last two years’ financial statements.

## 2. Data Collection & Preprocessing
- Sources: <PDF/HTML/CSV>
- OCR/Parsing: pdfminer.six / BeautifulSoup
- Cleaning: header/footer/page# removal
- Segmentation: Income Statement / Balance Sheet / Cash Flow / MD&A
- Q/A pairs: 50+ examples

## 3. RAG System
- Chunk sizes tried: 100 & 400 tokens
- Embeddings: all-MiniLM-L6-v2; Sparse: BM25/TF-IDF
- Hybrid retrieval (union + weighted fusion)
- Advanced technique: Cross-Encoder re-ranking
- Guardrails: input-domain filter; numeric-grounding check

## 4. Fine-Tuned System
- Base: GPT-2 small
- Adapter-based PEFT (LoRA)
- Hyperparams: <lr, batch, epochs, seed, hardware>
- Guardrails: output “Not in scope” for off-domain / low confidence

## 5. UI
- Streamlit app with mode switch, confidence, latency, top sources

## 6. Evaluation
Provide two tables:
- **Mandatory trio**: relevant/high-conf, relevant/low-conf, irrelevant
- **Extended**: 10+ financial questions

## 7. Results Summary
| Metric | RAG | FT |
|---|---:|---:|
| Avg Accuracy |  |  |
| Avg Latency (s) |  |  |
| Robustness to Irrelevant |  |  |

**Discussion:** strengths, weaknesses, trade-offs, practical guidance.

## 8. Screenshots
Insert 3+ screenshots from Streamlit.

## 9. Conclusion & Future Work
