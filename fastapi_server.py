from fastapi import FastAPI
from pydantic import BaseModel
from trustmed_agent import answer_question  # we call your agent pipeline

app = FastAPI(title="TrustMed AI", version="1.0")


class QueryRequest(BaseModel):
    question: str


@app.post("/ask")
def ask_question(payload: QueryRequest):
    try:
        output = answer_question(payload.question)
        return {
            "answer": output,
            "success": True
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }


@app.get("/")
def home():
    return {
        "TrustMed": "running",
        "status": "ok"
    }
