import traceback
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from core.summarizer import summarize, generate_title
from core.extractor import extract_action_items, extract_decisions, extract_key_questions
from core.rag_engine import build_rag_chain, ask_question
from utils.audio_processor import process_input, cleanup_chunks
from core.transcriber import transcribe_all

app = FastAPI()

# ── Request/Response models ───────────────────────────────────────────────────

class FullProcessRequest(BaseModel):
    source: str          # youtube URL or local file path
    source_type: str     # "youtube" or "file"
    translate: bool = True

class FullProcessResponse(BaseModel):
    title: str
    transcript: str
    summary: str
    action_items: list[str]
    decisions: list[str]
    key_questions: list[str]

class ProcessRequest(BaseModel):
    transcript: str

class ProcessResponse(BaseModel):
    title: str
    summary: str
    action_items: list[str]
    decisions: list[str]
    key_questions: list[str]

class ChatRequest(BaseModel):
    transcript: str
    question: str

class ChatResponse(BaseModel):
    answer: str

# ── In-memory RAG cache ───────────────────────────────────────────────────────
_rag_cache: dict[str, object] = {}

def _get_rag_chain(transcript: str):
    key = transcript[:100]
    if key not in _rag_cache:
        _rag_cache[key] = build_rag_chain(transcript)
    return _rag_cache[key]

def _to_list(val) -> list[str]:
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    return [str(val).strip()] if str(val).strip() else []

def _run_insights(transcript: str):
    """Shared logic: title + summary + extraction. Used by both endpoints."""
    title = generate_title(transcript)

    summary_stream = summarize(transcript)
    summary = ""
    for chunk in summary_stream:
        summary += chunk

    action_items  = _to_list(extract_action_items(transcript))
    decisions     = _to_list(extract_decisions(transcript))
    key_questions = _to_list(extract_key_questions(transcript))

    return title, summary, action_items, decisions, key_questions


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post("/full-process", response_model=FullProcessResponse)
async def full_process(req: FullProcessRequest):
    """
     complete pipeline in one call.
    Download/convert/chunk → transcribe via Kaggle → summarize → extract.
    Called once by .NET per meeting submission.
    """
    try:
        # download + convert + chunk (existing audio_processor.py)
        wav_path, chunks = process_input(req.source)

        # transcribe all chunks via Kaggle Whisper (existing transcriber.py)
        transcript = transcribe_all(chunks, translate=req.translate)

        # cleanup temp chunk files
        cleanup_chunks(chunks,wav_path)

        # same insight logic as /process
        title, summary, action_items, decisions, key_questions = \
            _run_insights(transcript)

        return FullProcessResponse(
            title=title,
            transcript=transcript,
            summary=summary,
            action_items=action_items,
            decisions=decisions,
            key_questions=key_questions
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/process", response_model=ProcessResponse)
async def process(req: ProcessRequest):

    try:
        title, summary, action_items, decisions, key_questions = \
            _run_insights(req.transcript)

        return ProcessResponse(
            title=title,
            summary=summary,
            action_items=action_items,
            decisions=decisions,
            key_questions=key_questions
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """ RAG chat."""
    try:
        rag_chain = _get_rag_chain(req.transcript)
        answer = ask_question(rag_chain, req.question)
        return ChatResponse(answer=answer)

    except Exception as e:
        traceback.print_exc()
        raise


@app.get("/health")
def health():
    return {"status": "ok"}
