# RAG-Lite with Llama-3 + FAISS

Lightweight Retrieval-Augmented Generation pipeline for local or private use.

## Run

```bash
pip install -r requirements.txt
python -m src.ingest
uvicorn app:app --reload
```

Then query:
```bash
curl "http://127.0.0.1:8000/ask?query=What+is+RAG?"
```
