from fastapi import APIRouter, File, UploadFile

from app.config import get_settings
from app.models.schemas import UploadResponse
from app.services.rag_pipeline import RAGPipeline


router = APIRouter()

# Lazy singleton
pipeline = None


def get_pipeline() -> RAGPipeline:
    """
    Lazy-load pipeline only when endpoint is called.
    """

    global pipeline

    if pipeline is None:

        settings = get_settings()

        pipeline = RAGPipeline(
            settings=settings,
        )

    return pipeline


@router.post(
    "/upload",
    response_model=UploadResponse,
)
async def upload_document(
    file: UploadFile = File(...),
) -> UploadResponse:
    """
    Upload document endpoint.
    """

    rag_pipeline = get_pipeline()

    file_bytes = await file.read()

    result = await rag_pipeline.ingest(
        file_bytes=file_bytes,
        filename=file.filename or "document.txt",
    )

    return UploadResponse(**result)