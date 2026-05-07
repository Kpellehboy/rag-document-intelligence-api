from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    """
    Response returned after successful document upload.
    """

    doc_id: str = Field(
        ...,
        description="Unique document identifier",
    )

    chunk_count: int = Field(
        ...,
        description="Number of chunks created from the document",
    )

    filename: str = Field(
        ...,
        description="Original uploaded filename",
    )

    created_at: str = Field(
        ...,
        description="UTC timestamp when the document was indexed",
    )


class QueryRequest(BaseModel):
    """
    Request body for document querying.
    """

    doc_id: str = Field(
        ...,
        description="Document identifier returned during upload",
    )

    question: str = Field(
        ...,
        description="Natural language question to ask about the document",
        min_length=1,
    )


class Citation(BaseModel):
    """
    Retrieved supporting chunk citation.
    """

    text: str = Field(
        ...,
        description="Retrieved chunk text supporting the answer",
    )

    score: float = Field(
        ...,
        description="Semantic similarity score",
    )


class QueryResponse(BaseModel):
    """
    Response returned from RAG querying.
    """

    answer: str = Field(
        ...,
        description="Claude-generated grounded answer",
    )

    citations: list[Citation] = Field(
        ...,
        description="Supporting retrieved document chunks",
    )

    latency_ms: float = Field(
        ...,
        description="End-to-end response latency in milliseconds",
    )

    model_used: str = Field(
        ...,
        description="Claude model used to generate the response",
    )


class HealthResponse(BaseModel):
    """
    Health check response model.
    """

    status: str = Field(
        ...,
        description="API health status",
    )

    version: str = Field(
        ...,
        description="Current API version",
    )

    timestamp: str = Field(
        ...,
        description="Current UTC timestamp",
    )