import faiss
import numpy as np
import pickle, os

def build_faiss_index(embeddings, texts, save_path="data/faiss_index"):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    os.makedirs(save_path, exist_ok=True)
    faiss.write_index(index, f"{save_path}/index.faiss")
    with open(f"{save_path}/texts.pkl", "wb") as f:
        pickle.dump(texts, f)
    print("✅ Index built and saved.")

def load_faiss_index(save_path="data/faiss_index"):
    index = faiss.read_index(f"{save_path}/index.faiss")
    with open(f"{save_path}/texts.pkl", "rb") as f:
        texts = pickle.load(f)
    return index, texts
