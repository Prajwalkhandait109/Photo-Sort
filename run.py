"""Entrypoint: starts the FastAPI server.

Usage:
    python run.py
    # or:  uvicorn app:app --reload --app-dir src
"""
import os
import sys
import uvicorn

SRC = os.path.join(os.path.dirname(__file__), "src")
sys.path.insert(0, SRC)

if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8000")),
        reload=bool(os.environ.get("RELOAD", "")),
        app_dir=SRC,
    )
