"""
Embedding Engine for Semantic Retrieval
=======================================

The 'all-MiniLM-L6-v2' model is a lightweight BERT-based sentence encoder
built on the Transformer encoder architecture. Unlike generative language
models (LLMs) that predict the next token, this model is designed to produce
dense vector representations (embeddings) of text.

Why it is BERT-based:
- It uses bidirectional self-attention like BERT
- It processes the entire sentence context simultaneously
- It is optimized for semantic similarity tasks
- It does NOT generate text

How attention makes embeddings context-aware:
- Self-attention allows each token to attend to every other token
- Words are interpreted based on surrounding context
- Example:
    "bank" in "river bank" vs "bank account"
  produces different contextual embeddings

Why this matters for semantic retrieval:
- Traditional keyword search matches exact words
- Embeddings capture meaning, intent, and semantic similarity
- Queries can retrieve relevant chunks even without shared keywords
- This enables much better Retrieval-Augmented Generation (RAG)
"""

import asyncio
import logging
import time
from typing import Any

from sentence_transformers import SentenceTransformer


logger = logging.getLogger(__name__)

logging.basicConfig(level=logging.INFO)


class EmbeddingEngine:
    """
    Embedding engine using SentenceTransformers.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
    ) -> None:
        """
        Initialize embedding model.

        Args:
            model_name: SentenceTransformer model name.
        """
        self.model_name = model_name

        self.model = SentenceTransformer(model_name)

        self.dimension = self.model.get_sentence_embedding_dimension()

        logger.info(
            "Loaded embedding model '%s' with dimension %s",
            self.model_name,
            self.dimension,
        )

    async def embed_chunks(
        self,
        chunks: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Generate embeddings for document chunks.

        Args:
            chunks: List of chunk dictionaries.

        Returns:
            list[dict[str, Any]]: Enriched chunks with embeddings.
        """
        start_time = time.perf_counter()

        texts = [chunk["text"] for chunk in chunks]

        embeddings = await asyncio.to_thread(
            self.model.encode,
            texts,
            convert_to_numpy=True,
            normalize_embeddings=False,
        )

        enriched_chunks: list[dict[str, Any]] = []

        for chunk, embedding in zip(chunks, embeddings):
            enriched_chunk = {
                **chunk,
                "embedding": embedding.tolist(),
            }

            enriched_chunks.append(enriched_chunk)

        elapsed = round(
            time.perf_counter() - start_time,
            3,
        )

        logger.info(
            "Embedded %s chunks in %s seconds",
            len(chunks),
            elapsed,
        )

        return enriched_chunks

    async def embed_query(
        self,
        query: str,
    ) -> list[float]:
        """
        Generate embedding for a search query.

        Args:
            query: User query text.

        Returns:
            list[float]: Query embedding vector.
        """
        embedding = await asyncio.to_thread(
            self.model.encode,
            query,
            convert_to_numpy=True,
            normalize_embeddings=False,
        )

        return embedding.tolist()

    def get_dimension(self) -> int:
        """
        Get embedding vector dimension.

        Returns:
            int: Embedding vector size.
        """
        return self.dimension