from src.vector_store import load_faiss_index
from src.retriever import retrieve
from src.generator import Llama3Generator
from sentence_transformers import SentenceTransformer

def run_rag(query):
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    index, texts = load_faiss_index()
    retrieved = retrieve(query, embed_model, index, texts)
    context = "\n".join(retrieved)
    llm = Llama3Generator()
    prompt = f"Use the context below to answer the question.\n\nContext:\n{context}\n\nQuestion: {query}"
    return llm.generate(prompt)
