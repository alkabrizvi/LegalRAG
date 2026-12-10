"""FastAPI application entrypoint serving API routes and static frontend."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router as api_router
from app.config import get_settings, setup_logging
from app.services import get_service_container


@asynccontextmanager
async def lifespan(_: FastAPI):
    setup_logging()
    get_service_container().initialize()
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Indian Legal Intelligence RAG",
        description=(
            "Production-grade Legal Domain-Specific RAG over the Constitution of India, "
            "Bharatiya Nagarik Suraksha Sanhita (BNSS) 2023, and Bharatiya Sakshya Adhiniyam (BSA) 2023."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(api_router)

    if settings.frontend_dir.exists():
        app.mount(
            "/static",
            StaticFiles(directory=str(settings.frontend_dir)),
            name="static",
        )

        @app.get("/", include_in_schema=False)
        def serve_index():
            return FileResponse(str(settings.frontend_dir / "index.html"))

    return app


app = create_app()
