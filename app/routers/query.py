from fastapi import APIRouter, Depends, Request

from app.models.schemas import QueryRequest, QueryResponse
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
    "/query",
    response_model=QueryResponse,
    summary="Query an indexed document",
    description=(
        "Ask questions about an uploaded document using "
        "Retrieval-Augmented Generation with Claude."
    ),
)
async def query_document(
    payload: QueryRequest,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> QueryResponse:
    """
    Query indexed document content.

    Args:
        payload: Query request body.
        pipeline: Shared RAG pipeline instance.

    Returns:
        QueryResponse: Generated answer with citations.
    """
    result = await pipeline.query(
        doc_id=payload.doc_id,
        question=payload.question,
    )

    return QueryResponse(**result)