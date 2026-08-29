from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.core.config import Settings
from app.dependencies import build_services


def create_app(settings: Settings | None = None) -> FastAPI:
    app = FastAPI(
        title="Carbon Crunch Receipt Intelligence API",
        description="Confidence-aware OCR, financial analytics, and auditable sustainability estimates.",
        version="1.0.0",
        docs_url="/api/v1/docs",
        openapi_url="/api/v1/openapi.json",
    )
    app.state.services = build_services(settings or Settings())
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )
    app.include_router(router)
    return app


app = create_app()
