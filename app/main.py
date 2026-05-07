from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.models.schemas import HealthResponse
from app.routers.logs import router as logs_router
from app.routers.query import router as query_router
from app.routers.upload import router as upload_router
from app.services.rag_pipeline import RAGPipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager.
    """
    settings = get_settings()

    app.state.pipeline = RAGPipeline(
        settings=settings,
    )

    yield


app = FastAPI(
    title="RAG Document Intelligence API",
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


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check endpoint",
    description="Returns API status and uptime metadata.",
)
async def health_check() -> HealthResponse:
    """
    Health check endpoint.

    Returns:
        HealthResponse: Service status.
    """
    return HealthResponse(
        status="ok",
        version=app.version,
        timestamp=datetime.now(
            timezone.utc,
        ).isoformat(),
    )


app.include_router(
    upload_router,
    prefix="/api/v1",
    tags=["Upload"],
)

app.include_router(
    query_router,
    prefix="/api/v1",
    tags=["Query"],
)

app.include_router(
    logs_router,
    prefix="/api/v1",
    tags=["Logs"],
)