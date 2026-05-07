from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.models.schemas import HealthResponse
from app.routers.logs import router as logs_router
from app.routers.query import router as query_router
from app.routers.upload import router as upload_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan manager.
    """

    # IMPORTANT:
    # Do NOT initialize RAGPipeline here.
    # This prevents Render memory crashes.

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
)
async def health_check() -> HealthResponse:
    """
    Health endpoint.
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