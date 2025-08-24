import argparse, json, os, pickle
from pathlib import Path
from typing import List, Dict
from sklearn.feature_extraction.text import TfidfVectorizer
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

def load_corpus(path):
    texts, meta = [], []

    if path.suffix == ".json":
        # Standard JSON dict {filename: text}
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        for fname, text in data.items():
            texts.append(text)
            meta.append({"source": fname})

    elif path.suffix == ".jsonl":
        # JSON Lines: one record per line {"source": ..., "text": ...}
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                texts.append(rec["text"])
                meta.append({"source": rec.get("source", "unknown")})

    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")

    return texts, meta


def chunk_texts(texts: List[str], meta: List[Dict], chunk_tokens: int = 200):
    # simplistic chunking by characters ~ proxy to tokens
    chunks, infos = [], []
    for t, m in zip(texts, meta):
        step = max(500, chunk_tokens*4)  # coarse char proxy
        for i in range(0, len(t), step):
            chunk = t[i:i+step]
            if len(chunk) < 100: continue
            chunks.append(chunk)
            infos.append({"parent": m, "chunk_id": len(infos)})
    return chunks, infos

def build_dense(chunks: List[str], model_name: str, out_dir: Path):
    model = SentenceTransformer(model_name)
    embs = model.encode(chunks, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    dim = embs.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embs.astype("float32"))
    faiss.write_index(index, str(out_dir / "faiss.index"))
    np.save(out_dir / "dense.npy", embs)
    return embs

def build_sparse(chunks: List[str], out_dir: Path):
    # TF-IDF matrix
    tfidf = TfidfVectorizer(max_features=50000, ngram_range=(1,2))
    X = tfidf.fit_transform(chunks)
    with open(out_dir / "tfidf.pkl", "wb") as f:
        pickle.dump(tfidf, f)
    # BM25 corpus tokenization
    tokenized = [c.lower().split() for c in chunks]
    bm25 = BM25Okapi(tokenized)
    with open(out_dir / "bm25.pkl", "wb") as f:
        pickle.dump(bm25, f)
    return X

def save_meta(chunks, infos, out_dir: Path):
    with open(out_dir / "meta.pkl", "wb") as f:
        pickle.dump({"chunks": chunks, "infos": infos}, f)

def main(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    texts, meta = load_corpus(Path(args.corpus))
    # build two chunk sizes
    for size in [100, 400]:
        chunks, infos = chunk_texts(texts, meta, chunk_tokens=size)
        sub = out_dir / f"chunks_{size}"
        sub.mkdir(exist_ok=True)
        save_meta(chunks, infos, sub)
        build_dense(chunks, args.dense_model, sub)
        build_sparse(chunks, sub)
    print("Indices built.")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--dense_model", default="sentence-transformers/all-MiniLM-L6-v2")
    main(p.parse_args())
