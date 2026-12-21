"""Day 9. FastAPI demo. Run: uvicorn novarec.serve.api:app --reload"""
from fastapi import FastAPI

app = FastAPI(title="NovaRec demo")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/recommend")
def recommend(user_id: str, k: int = 10):
    raise NotImplementedError("Day 9")  # call Pipeline.recommend


@app.get("/similar")
def similar(item_id: str, k: int = 10):
    raise NotImplementedError("Day 9")
