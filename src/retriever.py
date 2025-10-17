import numpy as np

def retrieve(query, embed_model, index, texts, top_k=3):
    q_emb = embed_model.encode([query])
    D, I = index.search(np.array(q_emb).astype("float32"), top_k)
    return [texts[i] for i in I[0]]
