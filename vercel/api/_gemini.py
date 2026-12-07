"""Gemini calls: embeddings (replaces MiniLM + FAISS) and text generation."""

import os
import re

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
        # Fail with a readable error well before Vercel's 60 s function limit.
        _client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=40_000),  # milliseconds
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


def pick_flash_model() -> str | None:
    """Ask the API which models this key can use and pick the newest stable Flash."""
    candidates = []
    for m in client().models.list():
        name = (m.name or "").removeprefix("models/")
        actions = getattr(m, "supported_actions", None) or []
        if "flash" not in name or "generateContent" not in actions:
            continue
        if any(w in name for w in _SKIP_WORDS):
            continue
        candidates.append(name)
    if not candidates:
        return None
    # Prefer stable over preview, then the highest version number.
    candidates.sort(key=lambda n: ("preview" not in n, _version_key(n)), reverse=True)
    return candidates[0]


def current_model() -> str:
    return _resolved_model or LLM_MODEL


def _call(model: str, prompt: str, temperature: float):
    return client().models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=temperature),
    )


def generate(prompt: str, temperature: float = 0.3) -> str:
    global _resolved_model
    try:
        try:
            response = _call(current_model(), prompt, temperature)
        except Exception as e:
            # The configured model name was retired or isn't available to this
            # key: find a Flash model that is, remember it, and retry once.
            if "NOT_FOUND" not in str(e) and "404" not in str(e):
                raise
            fallback = pick_flash_model()
            if not fallback or fallback == current_model():
                raise
            _resolved_model = fallback
            response = _call(fallback, prompt, temperature)
    except GeminiError:
        raise
    except Exception as e:
        raise GeminiError(f"Gemini request failed: {e}") from e
    return (response.text or "").strip()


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
