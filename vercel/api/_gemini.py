"""Gemini calls: embeddings (replaces MiniLM + FAISS) and text generation."""

import os
import re
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import numpy as np
from google import genai
from google.genai import types

LLM_MODEL = os.getenv("GEMINI_MODEL", "")  # empty: pick automatically
EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
EMBED_DIM = 768
EMBED_BATCH = 100  # max texts per batch embedding request

_client = None


class GeminiError(RuntimeError):
    pass


def client() -> genai.Client:
    global _client
    if _client is None:
        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise GeminiError("GOOGLE_API_KEY is not set on the server.")
        # Keep every call well inside Vercel's 60 s function limit: short
        # timeout and 2 quick attempts (the SDK default is 5 with backoff up
        # to 60 s). A busy model is skipped in generate() instead.
        _client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=20_000,  # milliseconds
                retry_options=types.HttpRetryOptions(
                    attempts=2, initial_delay=1.0, max_delay=2.0
                ),
            ),
        )
    return _client


def embed(texts: list[str], task_type: str) -> np.ndarray:
    """Embed texts and return L2-normalised vectors (rows) as float32."""
    vectors = []
    try:
        for i in range(0, len(texts), EMBED_BATCH):
            result = client().models.embed_content(
                model=EMBED_MODEL,
                contents=texts[i:i + EMBED_BATCH],
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=EMBED_DIM,
                ),
            )
            vectors.extend(e.values for e in result.embeddings)
    except GeminiError:
        raise
    except Exception as e:  # network / quota / auth errors from the SDK
        raise GeminiError(f"Embedding request failed: {e}") from e

    arr = np.asarray(vectors, dtype=np.float32)
    # Truncated Gemini embeddings must be re-normalised for cosine similarity.
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


_resolved_model = None
_dead_models = set()  # names that returned 404 on this instance
_SKIP_WORDS = ("lite", "image", "tts", "audio", "live", "embedding", "thinking", "exp")
_flash_models_cache = None
_cooldown = {}       # model -> time until which it's out of quota
QUOTA_COOLDOWN = 60  # seconds

STAGGER = 8       # seconds to wait on a model before also asking the next one
TIME_BUDGET = 48  # seconds for the whole race (Vercel's limit is 60)
_GEN_HTTP = types.HttpOptions(
    timeout=TIME_BUDGET * 1000,
    retry_options=types.HttpRetryOptions(attempts=1),  # we race models instead
)


def _version_key(name: str):
    return [float(n) for n in re.findall(r"\d+(?:\.\d+)?", name)]


def flash_models() -> list[str]:
    """Flash models this key can use: stable before preview, newest first."""
    global _flash_models_cache
    if _flash_models_cache is None:
        candidates = []
        for m in client().models.list():
            name = (m.name or "").removeprefix("models/")
            actions = getattr(m, "supported_actions", None) or []
            if "flash" not in name or "generateContent" not in actions:
                continue
            if any(w in name for w in _SKIP_WORDS):
                continue
            candidates.append(name)
        candidates.sort(key=lambda n: ("preview" not in n, _version_key(n)), reverse=True)
        _flash_models_cache = candidates
    return _flash_models_cache


def pick_flash_model() -> str | None:
    models = flash_models()
    return models[0] if models else None


def current_model() -> str:
    return _resolved_model or LLM_MODEL or "auto"


def _candidates() -> list[str]:
    order = []
    if _resolved_model:
        order.append(_resolved_model)
    if LLM_MODEL:
        order.append(LLM_MODEL)
    try:
        order += flash_models()
    except Exception:
        pass
    seen, ready, cooling = set(), [], []
    now = time.time()
    for m in order:
        if m in seen or m in _dead_models:
            continue
        seen.add(m)
        (cooling if _cooldown.get(m, 0) > now else ready).append(m)
    # Models that just hit their quota go last, not never.
    return ready + cooling


def _thinking_for(model: str):
    """Keep "thinking" low: these are short tasks and full thinking is slow.

    Gemini 3+ takes a thinking level; 2.5 takes a token budget (0 = off).
    """
    version = (_version_key(model) or [0])[0]
    if version >= 3:
        return types.ThinkingConfig(thinking_level="low")
    if version >= 2.5:
        return types.ThinkingConfig(thinking_budget=0)
    return None


_no_thinking_config = set()  # models that rejected a thinking setting


def _call(model: str, prompt: str, temperature: float):
    thinking = None if model in _no_thinking_config else _thinking_for(model)
    try:
        return client().models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=temperature, http_options=_GEN_HTTP, thinking_config=thinking
            ),
        )
    except Exception as e:
        if thinking is None or "INVALID_ARGUMENT" not in str(e):
            raise
        # This model doesn't accept that thinking setting: use its default.
        _no_thinking_config.add(model)
        return _call(model, prompt, temperature)


def generate(prompt: str, temperature: float = 0.3) -> str:
    """Generate text with a staggered race across Flash models.

    Ask the first model; if it hasn't answered within STAGGER seconds (or it
    fails), also ask the next one, and so on. The first good answer wins and
    that model goes first next time. Overloaded models answer 503 slowly, so
    trying them one after another would blow through Vercel's time limit.
    """
    global _resolved_model
    queue = _candidates()
    if not queue:
        raise GeminiError("No Gemini Flash model is available for this API key.")

    start = time.time()
    pool = ThreadPoolExecutor(max_workers=len(queue))
    running, errors = {}, []

    def launch_next():
        if queue:
            model = queue.pop(0)
            running[pool.submit(_call, model, prompt, temperature)] = model

    try:
        launch_next()
        while running:
            remaining = TIME_BUDGET - (time.time() - start)
            if remaining <= 0:
                break
            done, _ = wait(list(running), timeout=min(STAGGER, remaining),
                           return_when=FIRST_COMPLETED)
            if not done:
                launch_next()  # slow: let another model have a go too
                continue
            for fut in done:
                model = running.pop(fut)
                try:
                    text = (fut.result().text or "").strip()
                    _resolved_model = model
                    return text
                except Exception as e:
                    msg = str(e)
                    errors.append(f"{model}: {msg[:160]}")
                    if "NOT_FOUND" in msg or "404" in msg:
                        _dead_models.add(model)
                    elif "RESOURCE_EXHAUSTED" in msg or "429" in msg:
                        _cooldown[model] = time.time() + QUOTA_COOLDOWN
                    elif "API_KEY" in msg or "PERMISSION_DENIED" in msg:
                        raise GeminiError(f"Gemini rejected the API key: {msg[:200]}")
                    launch_next()
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    detail = "; ".join(errors) if errors else "no model answered in time"
    if errors and all("RESOURCE_EXHAUSTED" in e or "429" in e for e in errors):
        raise GeminiError(
            "The Gemini free-tier request limit has been reached. "
            f"Please wait a minute and try again. ({detail})"
        )
    raise GeminiError(f"Gemini is busy right now, please try again in a minute. ({detail})")


# ---------------- Prompts (same wording as the Streamlit app) ---------------- #

QA_PROMPT = """You are an AI Resume Assistant.

Answer ONLY using the information provided in the resume context.

If the answer is not present in the context, reply exactly:

I couldn't find that information in the resume.

Resume Context:
{context}

Question:
{question}
"""

QUESTIONS_PROMPT = """You are a senior software engineering interviewer.

Generate exactly 10 interview questions:
- 5 technical questions
- 3 HR / behavioral questions
- 2 questions about the candidate's projects

Requirements:

- Return ONLY the questions.
- One question per line.
- No numbering.
- No markdown.
- No bullets.
- No explanations.

Resume:
{resume}

Job Description:
{job_description}
"""

EVALUATION_PROMPT = """You are a senior technical interviewer.

Evaluate the candidate's interview answer.

Interview Question:
{question}

Candidate Answer:
{answer}

Job Description:
{job_description}

Return ONLY Markdown in the following format.

# Score
Score: X/10

# Strengths
- Point 1
- Point 2

# Weaknesses
- Point 1
- Point 2

# Ideal Answer
Provide a concise professional answer.

# Interview Tips
- Tip 1
- Tip 2
"""
