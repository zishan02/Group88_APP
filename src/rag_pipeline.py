import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import os
import time
import pickle
import faiss
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer, CrossEncoder
class HybridRAG:
   import os
import pickle
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder

class HybridRAG:
    def __init__(self, index_dir, dense_model, cross_encoder_name=None, use_cross_encoder=False,
                 gen_model_name="gpt2", device="cuda", max_new_tokens=128):
        device="cuda" if torch.cuda.is_available() else "cpu"
        self.index_dir = index_dir
        self.use_cross_encoder = use_cross_encoder
        self.device = device
        self.max_new_tokens = max_new_tokens

        # collect FAISS and meta files from chunked folders
        all_indices = []
        all_meta = []

        for folder in os.listdir(index_dir):
            folder_path = os.path.join(index_dir, folder)
            if os.path.isdir(folder_path):
                faiss_path = os.path.join(folder_path, "faiss.index")
                meta_path = os.path.join(folder_path, "meta.pkl")
                if os.path.exists(faiss_path) and os.path.exists(meta_path):
                    idx = faiss.read_index(faiss_path)
                    all_indices.append(idx)
                    with open(meta_path, "rb") as f:
                        all_meta.extend(pickle.load(f))

        if not all_indices:
            raise FileNotFoundError(f"No FAISS indices found in {index_dir}")

        # merge indices into a single FAISS index
        print(f"🔗 Merging {len(all_indices)} FAISS indices...")
        self.index = faiss.IndexFlatL2(all_indices[0].d)  # create a fresh index
        for idx in all_indices:
            xb = idx.reconstruct_n(0, idx.ntotal)  # get vectors back
            self.index.add(xb)
        self.meta = all_meta

        print(f"✅ Final FAISS index size: {self.index.ntotal} vectors")

        # load dense encoder
        self.encoder = SentenceTransformer(dense_model)

        # load cross encoder (optional)
        if use_cross_encoder:
            self.cross_encoder = CrossEncoder(cross_encoder_name)
        else:
            self.cross_encoder = None

        # 🔥 load generator + tokenizer (fix for self.tok)
        self.gen_model = AutoModelForCausalLM.from_pretrained(gen_model_name).to(device)
        self.tok = AutoTokenizer.from_pretrained(gen_model_name)
        self.gen = AutoModelForCausalLM.from_pretrained(gen_model_name).to(self.device)

        # context length from model
        self.max_ctx = getattr(self.gen_model.config, "n_positions", 1024)

    def search(self, query, top_k=5):
        q_emb = self.encoder.encode([query])
        D, I = self.index.search(q_emb, top_k)
        results = [(self.meta[i], float(D[0][j])) for j, i in enumerate(I[0])]
        return results

    def search(self, query, top_k=5):
        q_emb = self.encoder.encode([query])
        D, I = self.index.search(q_emb, top_k)
        results = []
        for j, i in enumerate(I[0]):
          if i < len(self.meta):   # ✅ avoid index errors
            results.append((self.meta[i], float(D[0][j])))
        return results

    def build_prompt(self, question, retrieved_docs, k=3):
        """
        Construct the RAG prompt from top-k retrieved docs.
        """
        context = "\n\n".join(retrieved_docs[:k])
        return f"Answer the question using the context.\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"

    def generate(self, question, retrieved_docs, max_new_tokens=100):
        """
        Generate an answer given question + retrieved docs.
        Handles context length safely.
        """
        prompt = self.build_prompt(question, retrieved_docs)

        inputs = self.tok(prompt,
                          return_tensors="pt",
                          truncation=True,                
                          max_length=self.max_ctx - max_new_tokens,
                          ).to(self.device)

        out_ids = self.gen.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tok.eos_token_id,
        )

        output_text = self.tok.decode(out_ids[0], skip_special_tokens=True)
        answer = output_text[len(prompt):].strip()
        return answer


    def answer(self, question, top_k=5, max_new_tokens=100):
      retrieved_docs = self.search(question, top_k=top_k)

      if not retrieved_docs:
          return {"answer": "No relevant documents found.", "confidence": 0.0, "time": 0.0}

      # rerank if cross encoder available
      if self.cross_encoder:
          pairs = [(question, doc["text"]) for doc, _ in retrieved_docs]
          if not pairs:  # 🔧 safeguard
              return {"answer": "No relevant docs for reranking.", "confidence": 0.0, "time": 0.0}

          scores = self.cross_encoder.predict(pairs)
          if len(scores) == 0:  # 🔧 safeguard
              return {"answer": "Cross-encoder produced no scores.", "confidence": 0.0, "time": 0.0}

          # pick top doc
          best_idx = int(np.argmax(scores))
          context = retrieved_docs[best_idx][0]["text"]
          conf = float(scores[best_idx])
      else:
          context = retrieved_docs[0][0]["text"]
          conf = 1.0

    # build prompt and generate
      prompt = f"Question: {question}\nContext: {context}\nAnswer:"
      ans = self.generate(prompt, max_new_tokens=max_new_tokens)

      return {"answer": ans, "confidence": conf, "time": time.time()}