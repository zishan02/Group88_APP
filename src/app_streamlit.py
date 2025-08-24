import streamlit as st
import time, os, json, pandas as pd
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from rag_pipeline import HybridRAG
from finetune import build_lm, BASE_MODEL
from guardrails import input_guard

st.set_page_config(page_title="RAG vs Fine-Tuned (Financial QA)", layout="wide")
st.title("RAG vs Fine-Tuned — Financial QA (Open-Source)")

with st.sidebar:
    st.header("Settings")
    mode = st.radio("Mode", ["RAG", "Fine-Tuned"])
    st.markdown("---")
    st.caption("RAG Settings")
    use_cross = st.checkbox("Use Cross-Encoder Re-Ranking", value=True)
    topk = st.slider("Top-K Retrieved", 1, 10, 5)
    st.markdown("---")
    st.caption("FT Settings")
    use_lora = st.checkbox("Use LoRA Adapters (if available)", value=True)
    st.markdown("---")
    st.caption("Info")
    st.write("Place raw statements in `data/statements/`, then run preprocess & index scripts.")
    st.write("QA pairs: `data/qa_pairs.csv`  |  Eval: `data/eval_questions.csv`")

query = st.text_input("Ask a question about the company's last two years of financials:", "What was the company's revenue in 2023?")
go = st.button("Ask")

col1, col2 = st.columns([2,1])
with col1:
    answer_box = st.empty()
    sources_box = st.empty()
with col2:
    metrics_box = st.empty()

if go:
    ok, reason, scope = input_guard(query)
    if not ok:
        answer_box.error("Query out of scope for financial QA.")
    else:
        if mode == "RAG":
            rag = HybridRAG(index_dir="data/index", dense_model="sentence-transformers/all-MiniLM-L6-v2",
                            cross_encoder_name="cross-encoder/ms-marco-MiniLM-L-6-v2", use_cross_encoder=use_cross)
            t0 = time.time()
            out = rag.answer(query)
            dt = out['time']
            answer_box.info(out['answer'])
            with sources_box.container():
                st.subheader("Top Sources")
                for i, r in enumerate(out['retrieved'], 1):
                    st.markdown(f"**{i}.** _score={r['score']:.3f}_ — {r['preview']} ...")
            with metrics_box.container():
                st.metric("Confidence", f"{out['confidence']:.2f}")
                st.metric("Latency (s)", f"{dt:.2f}")
                st.metric("Method", "RAG")
        else:
            # Fine-tuned (or baseline) model
            tok = AutoTokenizer.from_pretrained(BASE_MODEL)
            model = AutoModelForCausalLM.from_pretrained(BASE_MODEL)
            prompt = f"### Instruction:\nAnswer the financial question.\n### Question:\n{query}\n### Answer:\n"
            t0 = time.time()
            inputs = tok(prompt, return_tensors="pt")
            out_ids = model.generate(**inputs, max_new_tokens=128, do_sample=False)
            ans = tok.decode(out_ids[0], skip_special_tokens=True).split("### Answer:")[-1].strip()
            dt = time.time() - t0
            answer_box.info(ans)
            with metrics_box.container():
                st.metric("Confidence (heuristic)", "—")
                st.metric("Latency (s)", f"{dt:.2f}")
                st.metric("Method", "Fine-Tuned")
