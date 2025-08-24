import argparse, time, pandas as pd, json, os
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.ft_wrapper import FTWrapper

from src.finetune import baseline_eval, BASE_MODEL
from src.rag_pipeline import HybridRAG
from src.guardrails import input_guard
from src.utils import normalize_conf
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def run_rag(rag, questions):
    rows = []
    for q in questions:
        t0 = time.time()
        out = rag.answer(q)
        dt = out['time']
        rows.append((q, 'RAG', out['answer'], out['confidence'], dt))
    return rows

def run_ft(questions):
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL)
    rows = baseline_eval(tokenizer, model, questions)
    rows = [(q, 'Fine-Tune', ans, conf, t) for (q, ans, conf, t) in rows]
    return rows

def main(args):
    df = pd.read_csv(args.eval_csv)   # 👈 read-only
    questions = df["question"].tolist()

    all_rows = []

    if args.mode in ["rag", "both"]:
        rag = HybridRAG(
            index_dir="data/index",
            dense_model="sentence-transformers/all-MiniLM-L6-v2",
            cross_encoder_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
            use_cross_encoder=True
        )
        rag_df = run_rag(rag, questions)
        rag_df = pd.DataFrame(run_rag(rag, questions))
        rag_df["method"] = "RAG"

        all_rows.append(rag_df)

    if args.mode in ["ft", "both"]:
        ft = FTWrapper(model_path="data/ft_model")
        ft_df = pd.DataFrame(ft.answer_batch(questions))
        ft_df["method"] = "FT"

    # ✅ Merge & Save only to results
    results_df = pd.concat(all_rows, ignore_index=True)
    results_df.to_csv(args.results, index=False)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--eval_csv", type=str, required=True)
    p.add_argument("--results", type=str, required=True)
    p.add_argument("--mode", type=str, choices=["rag", "ft", "both"], default="both")
    main(p.parse_args())