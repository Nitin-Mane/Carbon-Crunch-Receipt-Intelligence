"""Entry point for the Carbon Crunch Receipt Intelligence API.

Run with:
    python main.py

This starts the FastAPI application defined in `app/main.py` on
http://127.0.0.1:8000, with API docs at /api/v1/docs.
"""
import uvicorn

if __name__ == "__main__":
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
