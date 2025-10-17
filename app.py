from fastapi import FastAPI, Query
from src.rag_pipeline import run_rag

app = FastAPI()

@app.get("/ask")
def ask(query: str = Query(..., description="Enter your question")):
    answer = run_rag(query)
    return {"answer": answer}

# Run with: uvicorn app:app --reload
