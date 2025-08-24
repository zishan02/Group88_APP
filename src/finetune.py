import argparse, time, math, os
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, DataCollatorForLanguageModeling
from datasets import Dataset
from peft import LoraConfig, get_peft_model, TaskType
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from  src.ft_dataset import load_qa_csv
from src.guardrails import input_guard
from src.utils import normalize_conf

BASE_MODEL = "gpt2"  # small, open-source

def make_dataset(path: str):
    df = load_qa_csv(path)
    # convert to instruction-style strings
    texts = []
    for _, row in df.iterrows():
        q = row['question']
        a = row['answer']
        s = f"### Instruction:\nAnswer the financial question.\n### Question:\n{q}\n### Answer:\n{a}\n"
        texts.append({"text": s})
    return Dataset.from_list(texts)

def tokenize(tokenizer, dataset):
    return dataset.map(lambda x: tokenizer(x['text']), batched=True, remove_columns=dataset.column_names)

def build_lm(model_name=BASE_MODEL, use_lora=True, r=8, alpha=16, dropout=0.05):
    model = AutoModelForCausalLM.from_pretrained(model_name)
    if use_lora:
        config = LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=r, lora_alpha=alpha, lora_dropout=dropout,
            target_modules=["c_attn","c_proj"]
        )
        model = get_peft_model(model, config)
    return model

def baseline_eval(tokenizer, model, samples, max_new_tokens=64, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    rows = []
    for q in samples:
        ok, reason, scope = input_guard(q)
        if not ok:
            rows.append((q, "Not in scope", scope, 0.0))
            continue
        prompt = f"### Instruction:\nAnswer the financial question.\n### Question:\n{q}\n### Answer:\n"
        t0 = time.time()
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        ans = tokenizer.decode(out[0], skip_special_tokens=True).split('### Answer:')[-1].strip()
        dt = time.time() - t0
        conf = normalize_conf(0.2 + 0.2*(any(c.isdigit() for c in ans)) + 0.6*min(1.0, 32/ max(1,len(ans.split()))))
        rows.append((q, ans, conf, dt))
    return rows

def main(args):
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token

    if args.eval_only:
        model = AutoModelForCausalLM.from_pretrained(BASE_MODEL)
        questions = [
            "What was the company's revenue in 2023?",
            "What was the company's net income in 2023?",
            "What is total assets as of Dec 31, 2024?",
            "What is total liabilities as of Dec 31, 2024?",
            "What was operating cash flow in 2024?",
            "Provide the number of unique products in 2024?",
            "What is the gross margin percentage in 2023?",
            "What were R&D expenses in 2024?",
            "What is EPS (diluted) for 2024?",
            "What is the capital of France?"
        ]
        rows = baseline_eval(tokenizer, model, questions)
        df = pd.DataFrame(rows, columns=["question","answer","confidence","time"])
        print(df.head(10))
        return

    # training
    ds = make_dataset(args.qa_csv)
    ds = ds.train_test_split(test_size=0.1, seed=args.seed)
    train_ds, eval_ds = ds['train'], ds['test']

    tok_train = tokenize(tokenizer, train_ds)
    tok_eval = tokenize(tokenizer, eval_ds)

    model = build_lm(BASE_MODEL, use_lora=args.use_lora)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    args_train = TrainingArguments(
        output_dir="data/ft_model",
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_steps=10,
        fp16=torch.cuda.is_available(),
        report_to="none"
    )
    collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

    trainer = Trainer(
        model=model,
        args=args_train,
        train_dataset=tok_train,
        eval_dataset=tok_eval,
        data_collator=collator
    )
    trainer.train()
    trainer.save_model("data/ft_model")
    tokenizer.save_pretrained("data/ft_model")
    print("Saved fine-tuned (adapter) model to data/ft_model")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--qa_csv", required=False, default="data/qa_pairs.csv")
    p.add_argument("--eval_only", action="store_true")
    p.add_argument("--train", action="store_true")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--use_lora", action="store_true", default=True)
    args = p.parse_args()
    if args.eval_only:
        main(args)
    elif args.train:
        main(args)
    else:
        print("Use --eval_only or --train")
