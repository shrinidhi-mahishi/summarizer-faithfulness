from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.summarize import SAMPLE_DOC, summarize

STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Summarizer Faithfulness",
    description="Summarization with entity grounding and sentence-support faithfulness gates.",
    version="0.1.0",
)


class SumIn(BaseModel):
    text: str = Field(..., min_length=40)
    max_sentences: int = Field(3, ge=1, le=6)
    inject_hallucination: bool = False


@app.get("/health")
def health():
    return {"ok": True, "service": "summarizer-faithfulness"}


@app.get("/api/sample")
def sample():
    return {"text": SAMPLE_DOC.strip()}


@app.post("/api/summarize")
def api_summarize(body: SumIn):
    return summarize(body.text, max_sentences=body.max_sentences, inject_hallucination=body.inject_hallucination)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
