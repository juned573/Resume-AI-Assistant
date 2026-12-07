"""Gemini calls: embeddings (replaces MiniLM + FAISS) and text generation."""

import os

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
        _client = genai.Client(api_key=api_key)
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


def generate(prompt: str, temperature: float = 0.3) -> str:
    try:
        response = client().models.generate_content(
            model=LLM_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=temperature),
        )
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
