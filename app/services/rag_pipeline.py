import logging
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from fastapi import HTTPException

from app.config import Settings
from app.services.chunker import DocumentChunker
from app.services.embedder import EmbeddingEngine
from app.services.evaluator import LLMEvaluator
from app.services.llm_client import ClaudeClient
from app.services.logger import query_logger
from app.services.vector_store import FAISSVectorStore


logger = logging.getLogger(__name__)

logging.basicConfig(level=logging.INFO)


class RAGPipeline:
    """
    Main Retrieval-Augmented Generation orchestration pipeline.
    """

    def __init__(
        self,
        settings: Settings,
    ) -> None:
        """
        Initialize pipeline services and registries.

        Args:
            settings: Application configuration settings.
        """
        self.settings = settings

        self.chunker = DocumentChunker()

        self.embedder = EmbeddingEngine()

        self.llm_client = ClaudeClient(
            api_key=settings.ANTHROPIC_API_KEY,
        )

        self.evaluator = LLMEvaluator()

        self._stores: dict[str, FAISSVectorStore] = {}

        self._docs: dict[str, dict[str, Any]] = {}

        logger.info("RAG pipeline initialized")

    async def ingest(
        self,
        file_bytes: bytes,
        filename: str,
    ) -> dict[str, Any]:
        """
        Ingest uploaded document into vector database.

        Args:
            file_bytes: Uploaded file bytes.
            filename: Original filename.

        Returns:
            dict[str, Any]: Document metadata.
        """
        self.chunker.validate_file_size(
            file_bytes=file_bytes,
            max_mb=self.settings.MAX_FILE_SIZE_MB,
        )

        pages = await self.chunker.parse(
            file_bytes=file_bytes,
            filename=filename,
        )

        chunks = self.chunker.chunk(
            pages=pages,
            chunk_size=self.settings.CHUNK_SIZE,
            overlap=self.settings.CHUNK_OVERLAP,
        )

        embedded_chunks = await self.embedder.embed_chunks(
            chunks=chunks,
        )

        vector_store = FAISSVectorStore(
            dimension=self.embedder.get_dimension(),
        )

        vector_store.add(embedded_chunks)

        doc_id = str(uuid4())

        created_at = datetime.now(
            timezone.utc,
        ).isoformat()

        self._stores[doc_id] = vector_store

        self._docs[doc_id] = {
            "filename": filename,
            "created_at": created_at,
            "chunk_count": len(embedded_chunks),
        }

        return {
            "doc_id": doc_id,
            "chunk_count": len(embedded_chunks),
            "filename": filename,
            "created_at": created_at,
        }

    async def query(
        self,
        doc_id: str,
        question: str,
    ) -> dict[str, Any]:
        """
        Query indexed document using Retrieval-Augmented Generation.

        Args:
            doc_id: Indexed document identifier.
            question: User question.

        Raises:
            HTTPException: If document not found.

        Returns:
            dict[str, Any]: Answer, citations, metrics, and evaluation.
        """
        if doc_id not in self._stores:
            raise HTTPException(
                status_code=404,
                detail="Document not found",
            )

        vector_store = self._stores[doc_id]

        query_embedding = await self.embedder.embed_query(
            question,
        )

        retrieved_chunks = vector_store.search(
            query_embedding=query_embedding,
            top_k=self.settings.TOP_K_CHUNKS,
        )

        context = "\n\n---\n\n".join(
            chunk["text"]
            for chunk in retrieved_chunks
        )

        llm_response = await self.llm_client.complete(
            context=context,
            question=question,
        )

        evaluation = self.evaluator.score_response(
            response=llm_response,
            context_chunks=retrieved_chunks,
        )

        query_logger.log_query(
            doc_id=doc_id,
            question=question,
            latency_ms=llm_response.latency_ms,
            token_count=llm_response.output_tokens,
            composite_score=evaluation.composite_score,
        )

        citations = [
            {
                "text": chunk["text"],
                "score": round(chunk["score"], 4),
            }
            for chunk in retrieved_chunks
        ]

        return {
            "answer": llm_response.answer,
            "citations": citations,
            "latency_ms": llm_response.latency_ms,
            "model_used": llm_response.model_name,
            "evaluation": {
                "latency_score": evaluation.latency_score,
                "length_score": evaluation.length_score,
                "citation_found": evaluation.citation_found,
                "refusal_detected": evaluation.refusal_detected,
                "tokens_per_sec": evaluation.tokens_per_sec,
                "composite_score": evaluation.composite_score,
            },
        }