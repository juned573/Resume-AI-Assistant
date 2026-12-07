"""Gemini calls: embeddings (replaces MiniLM + FAISS) and text generation."""

import os
import re
import time

import numpy as np
from google import genai
from google.genai import types

LLM_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-latest")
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
_SKIP_WORDS = ("lite", "image", "tts", "audio", "live", "embedding", "thinking", "exp")


def _version_key(name: str):
    nums = re.findall(r"\d+(?:\.\d+)?", name)
    return [float(n) for n in nums]


_flash_models_cache = None

# Errors that mean "try another model": retired/unknown name, overloaded, rate-limited.
_SKIPPABLE = ("NOT_FOUND", "404", "UNAVAILABLE", "503", "RESOURCE_EXHAUSTED", "429",
              "DEADLINE_EXCEEDED", "504", "timed out", "Timeout")
TIME_BUDGET = 45  # seconds of model attempts per request (Vercel limit is 60)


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
    return _resolved_model or LLM_MODEL


def _call(model: str, prompt: str, temperature: float):
    return client().models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=temperature),
    )


def generate(prompt: str, temperature: float = 0.3) -> str:
    """Generate text, moving on to another Flash model if one is unavailable.

    The model that works is remembered for later requests on this instance.
    """
    global _resolved_model
    start = time.time()
    tried, last_error = [], None
    queue = [current_model()]
    listed = False

    while queue:
        model = queue.pop(0)
        if model in tried:
            continue
        if tried and time.time() - start > TIME_BUDGET:
            break
        tried.append(model)
        try:
            response = _call(model, prompt, temperature)
            _resolved_model = model
            return (response.text or "").strip()
        except Exception as e:
            last_error = e
            if not any(s in str(e) for s in _SKIPPABLE):
                break
            if not listed:
                listed = True
                try:
                    queue.extend(m for m in flash_models() if m not in tried)
                except Exception:
                    pass

    raise GeminiError(
        f"Gemini request failed (tried {', '.join(tried)}): {last_error}"
    ) from last_error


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
