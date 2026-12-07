"""Resume AI Assistant API (FastAPI) for Vercel.

Vercel functions are stateless, so nothing is kept on the server between
requests: /api/process returns the resume text, chunks and chunk embeddings,
and the browser sends them back with each question.
"""

import os
import sys
import time
from urllib.parse import parse_qsl, urlencode

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.dirname(__file__))

import _gemini as gemini  # noqa: E402
import _resume as resume_lib  # noqa: E402

MAX_PDF_BYTES = 4 * 1024 * 1024  # Vercel request bodies are capped at 4.5 MB
MAX_CHUNKS = 200
TOP_K = 5

app = FastAPI(title="Resume AI Assistant", docs_url="/api/docs", openapi_url="/api/openapi.json")


class NormalizePath:
    """Make every request path look like /api/<route>, however it arrives.

    On Vercel, vercel.json rewrites /api/<route> to /api/index?__path=<route>,
    and the function sees the rewritten path, so the original route is taken
    from __path. Otherwise the path may arrive with or without the /api
    prefix, or split into the ASGI root_path. Routes here are all defined
    under /api, so rebuild the full path and clear root_path.
    """

    def __init__(self, inner):
        self.inner = inner

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            path = scope.get("path") or "/"
            params = parse_qsl(scope.get("query_string", b"").decode(), keep_blank_values=True)
            original = [v for k, v in params if k == "__path"]
            if original:
                path = "/api/" + original[0].lstrip("/")
                rest = urlencode([(k, v) for k, v in params if k != "__path"])
                scope = dict(scope, query_string=rest.encode())
            root = (scope.get("root_path") or "").rstrip("/")
            already_full = path == "/api" or path.startswith("/api/")
            if root and not already_full and not path.startswith(root + "/"):
                path = root + path
            if path != "/api" and not path.startswith("/api/"):
                path = "/api" + path
            scope = dict(scope, path=path, raw_path=path.encode(), root_path="")
        await self.inner(scope, receive, send)


app.add_middleware(NormalizePath)


@app.exception_handler(404)
async def not_found(request, exc):
    from fastapi.responses import JSONResponse

    return JSONResponse(
        {"detail": getattr(exc, "detail", "Not Found"), "path": request.url.path},
        status_code=404,
    )


def gemini_call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except gemini.GeminiError as e:
        raise HTTPException(status_code=502, detail=str(e))


# ---------------- Models ---------------- #

class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    chunks: list[str] = Field(min_length=1, max_length=MAX_CHUNKS)
    embeddings: list[list[float]] = Field(min_length=1, max_length=MAX_CHUNKS)


class MatchRequest(BaseModel):
    resume_text: str = Field(min_length=1, max_length=50_000)
    job_description: str = Field(min_length=1, max_length=20_000)


class EvaluateRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    answer: str = Field(min_length=1, max_length=10_000)
    job_description: str = Field(default="", max_length=20_000)


# ---------------- Routes ---------------- #

@app.get("/api/health")
def health(deep: bool = False):
    info = {
        "ok": True,
        "build": "2026-12-07c",
        "llm": gemini.current_model(),
        "embedding_model": gemini.EMBED_MODEL,
        "api_key_set": bool(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")),
    }
    if not deep:
        return info

    # /api/health?deep=1 — check that Gemini actually answers, and how fast.
    start = time.time()
    try:
        info["flash_models"] = gemini.flash_models()
        info["list_models_seconds"] = round(time.time() - start, 2)
    except Exception as e:
        info["list_models_error"] = str(e)[:300]
    start = time.time()
    try:
        info["test_reply"] = gemini.generate("Reply with the single word: pong")[:50]
        info["llm"] = gemini.current_model()
    except Exception as e:
        info["generate_error"] = str(e)[:500]
    info["generate_seconds"] = round(time.time() - start, 2)
    return info


@app.post("/api/process")
async def process(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > MAX_PDF_BYTES:
        raise HTTPException(413, "PDF is larger than 4 MB.")
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "Please upload a PDF file.")

    try:
        text = resume_lib.load_resume(data)
    except Exception as e:
        raise HTTPException(400, f"Couldn't read the PDF: {e}")

    chunks = resume_lib.chunk_text(text)[:MAX_CHUNKS]
    if not chunks:
        raise HTTPException(
            422, "Couldn't extract any text from the resume (is it a scanned image?)."
        )

    vectors = gemini_call(gemini.embed, chunks, "RETRIEVAL_DOCUMENT")

    return {
        "filename": file.filename,
        "text": text,
        "analysis": resume_lib.analyze_resume(text),
        "chunks": chunks,
        "embeddings": np.round(vectors, 5).tolist(),
        "stats": {
            "Chunks": len(chunks),
            "Embedding": gemini.EMBED_MODEL,
            "Vector search": "Cosine (NumPy)",
            "LLM": gemini.current_model(),
        },
    }


@app.post("/api/ask")
def ask(req: AskRequest):
    if len(req.chunks) != len(req.embeddings):
        raise HTTPException(400, "chunks and embeddings must have the same length.")

    start = time.time()
    doc_vectors = np.asarray(req.embeddings, dtype=np.float32)
    if doc_vectors.ndim != 2 or doc_vectors.shape[1] != gemini.EMBED_DIM:
        raise HTTPException(400, "Embeddings have the wrong shape. Re-upload the resume.")

    query = gemini_call(gemini.embed, [req.question], "RETRIEVAL_QUERY")[0]
    scores = doc_vectors @ query
    top = np.argsort(-scores)[:TOP_K]
    context = "\n\n".join(req.chunks[i] for i in top)

    answer = gemini_call(
        gemini.generate,
        gemini.QA_PROMPT.format(context=context[:4000], question=req.question),
    )
    return {
        "answer": answer,
        "context": context,
        "scores": [round(float(scores[i]), 3) for i in top],
        "seconds": round(time.time() - start, 2),
    }


@app.post("/api/match")
def match(req: MatchRequest):
    vectors = gemini_call(
        gemini.embed, [req.resume_text, req.job_description], "SEMANTIC_SIMILARITY"
    )
    semantic = max(0.0, float(vectors[0] @ vectors[1])) * 100
    skills = resume_lib.skill_match(req.resume_text, req.job_description)
    score = semantic * 0.6 + skills["skill_score"] * 0.4
    level, message = resume_lib.recommendation(score)
    return {
        "score": round(score, 2),
        "semantic": round(semantic, 2),
        "skill_score": round(skills["skill_score"], 2),
        "matched": skills["matched"],
        "missing": skills["missing"],
        "recommendation": {"level": level, "message": message},
    }


@app.post("/api/questions")
def questions(req: MatchRequest):
    text = gemini_call(
        gemini.generate,
        gemini.QUESTIONS_PROMPT.format(
            resume=req.resume_text[:2500],
            job_description=req.job_description[:1500],
        ),
    )
    lines = [line.strip().lstrip("-*0123456789.) ").strip() for line in text.splitlines()]
    return {"questions": [q for q in lines if q]}


@app.post("/api/evaluate")
def evaluate(req: EvaluateRequest):
    feedback = gemini_call(
        gemini.generate,
        gemini.EVALUATION_PROMPT.format(
            question=req.question,
            answer=req.answer,
            job_description=req.job_description[:1500],
        ),
    )
    return {"feedback": feedback}
