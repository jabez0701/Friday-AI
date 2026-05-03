"""
web/app.py — DEPRECATED (Unified UI)
======================================
The minimal chat UI has been merged into the Friday Voice UI.
There is now a single interface served by mcp_server/server.py on port 8000.

To run Friday:
    venv\\Scripts\\python.exe -m uvicorn mcp_server.server:app --host 127.0.0.1 --port 8000

Then open: http://127.0.0.1:8000
"""

from fastapi import FastAPI
from fastapi.responses import RedirectResponse

app = FastAPI()

@app.get("/")
def home():
    return RedirectResponse(url="http://127.0.0.1:8000", status_code=301)
