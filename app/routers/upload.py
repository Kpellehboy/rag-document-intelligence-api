from fastapi import APIRouter, Depends, File, Request, UploadFile

from app.models.schemas import UploadResponse
from app.services.rag_pipeline import RAGPipeline


router = APIRouter()


def get_pipeline(
    request: Request,
) -> RAGPipeline:
    """
    Retrieve singleton RAG pipeline from application state.

    Args:
        request: FastAPI request instance.

    Returns:
        RAGPipeline: Shared application pipeline.
    """
    return request.app.state.pipeline


@router.post(
    "/upload",
    response_model=UploadResponse,
    summary="Upload and index a document",
    description=(
        "Upload a PDF or TXT document, parse its contents, "
        "generate embeddings, and store vectors in FAISS."
    ),
)
async def upload_document(
    file: UploadFile = File(...),
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> UploadResponse:
    """
    Upload and ingest a document into the RAG system.

    Args:
        file: Uploaded document.
        pipeline: Shared RAG pipeline instance.

    Returns:
        UploadResponse: Indexed document metadata.
    """
    file_bytes = await file.read()

    result = await pipeline.ingest(
        file_bytes=file_bytes,
        filename=file.filename or "unknown.txt",
    )

    return UploadResponse(**result)