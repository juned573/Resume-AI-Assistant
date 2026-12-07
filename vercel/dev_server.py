"""Run the Vercel version locally: python dev_server.py  ->  http://localhost:8000

On Vercel, files in public/ are served by the CDN and api/index.py runs as a
function. Locally, this serves both from one uvicorn process.
"""

import os
import sys

from fastapi.staticfiles import StaticFiles

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "api"))

try:
    from dotenv import load_dotenv

    load_dotenv(os.path.join(HERE, ".env"))
    load_dotenv(os.path.join(HERE, "..", ".env"))
except ImportError:
    pass

from index import app  # noqa: E402

app.mount("/", StaticFiles(directory=os.path.join(HERE, "public"), html=True), name="public")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("PORT", "8000")))
