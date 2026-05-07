from fastapi import APIRouter

from app.config import get_settings
from app.models.schemas import QueryRequest, QueryResponse
from app.services.rag_pipeline import RAGPipeline


router = APIRouter()

pipeline = None


def get_pipeline() -> RAGPipeline:
    """
    Lazy-load pipeline only when needed.
    """

    global pipeline

    if pipeline is None:

        settings = get_settings()

        pipeline = RAGPipeline(
            settings=settings,
        )

    return pipeline


@router.post(
    "/query",
    response_model=QueryResponse,
)
async def query_document(
    payload: QueryRequest,
) -> QueryResponse:
    """
    Query endpoint.
    """

    rag_pipeline = get_pipeline()

    result = await rag_pipeline.query(
        doc_id=payload.doc_id,
        question=payload.question,
    )

    return QueryResponse(**result)