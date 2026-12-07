# Resume AI Assistant: Vercel version

The same app as the Streamlit version in the repo root, rebuilt so it can run on
Vercel: a **FastAPI** backend (`api/`) and a plain **HTML/CSS/JS** frontend (`public/`).
Unlike Streamlit Community Cloud, it doesn't go to sleep. A cold start takes a second or two.

## Why it's different from the Streamlit app

| Streamlit version | Vercel version | Why |
|---|---|---|
| Streamlit UI | HTML + JS in `public/` | Vercel can't run a long-lived Streamlit server |
| `all-MiniLM-L6-v2` (sentence-transformers + torch) | Gemini `gemini-embedding-001` (768-d) | torch alone is far over Vercel's 500 MB function limit |
| FAISS index | Cosine similarity in NumPy | A resume is ~10–30 chunks; FAISS isn't needed |
| `st.session_state` | State kept in the browser | Vercel functions are stateless |

The RAG pipeline is unchanged: **PDF → text → overlapping chunks → embeddings → top-5 retrieval → Gemini answer**.

## API

| Method | Path | Does |
|---|---|---|
| GET | `/api/health` | Status, models, whether the API key is set |
| POST | `/api/process` | PDF upload → text, insights, chunks, chunk embeddings |
| POST | `/api/ask` | RAG question answering |
| POST | `/api/match` | Resume vs job description score |
| POST | `/api/questions` | 10 interview questions |
| POST | `/api/evaluate` | Score and feedback on an interview answer |

Interactive docs: `/api/docs`.

## Deploy on Vercel

1. Go to [vercel.com/new](https://vercel.com/new) and import the GitHub repo.
2. **Root Directory:** `vercel`. **Framework Preset:** Other.
3. **Environment Variables:** add `GOOGLE_API_KEY` (your Gemini API key).
4. Click **Deploy**.

Optional variables: `GEMINI_MODEL` (default `gemini-flash-latest`) and
`GEMINI_EMBED_MODEL` (default `gemini-embedding-001`).

## Run locally

```bash
cd vercel
pip install -r requirements.txt uvicorn python-dotenv
# put GOOGLE_API_KEY=... in vercel/.env (or the repo-root .env)
python dev_server.py      # http://localhost:8000
```
