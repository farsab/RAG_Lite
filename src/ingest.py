from sentence_transformers import SentenceTransformer
from langchain.document_loaders import TextLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os

def load_and_embed(path, embed_model="all-MiniLM-L6-v2"):
    model = SentenceTransformer(embed_model)
    docs = []
    for file in os.listdir(path):
        if file.endswith(".txt"):
            loader = TextLoader(os.path.join(path, file))
        elif file.endswith(".pdf"):
            loader = PyPDFLoader(os.path.join(path, file))
        else:
            continue
        docs += loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = splitter.split_documents(docs)
    texts = [c.page_content for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=True)
    return texts, embeddings
