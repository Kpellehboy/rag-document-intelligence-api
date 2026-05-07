import logging
from typing import Any

import faiss
import numpy as np


logger = logging.getLogger(__name__)

logging.basicConfig(level=logging.INFO)


class FAISSVectorStore:
    """
    FAISS-based vector store for semantic similarity search.
    """

    def __init__(
        self,
        dimension: int,
    ) -> None:
        """
        Initialize FAISS vector store.

        Args:
            dimension: Embedding vector dimension.
        """
        self.dimension = dimension

        self.index = faiss.IndexFlatIP(dimension)

        self._metadata: list[dict[str, Any]] = []

        logger.info(
            "Initialized FAISS IndexFlatIP with dimension %s",
            dimension,
        )

    def add(
        self,
        chunks: list[dict[str, Any]],
    ) -> int:
        """
        Add chunk embeddings to FAISS index.

        Args:
            chunks: Chunk dictionaries containing embeddings.

        Returns:
            int: Total vector count after insertion.
        """
        if not chunks:
            return self.index.ntotal

        embeddings = np.array(
            [chunk["embedding"] for chunk in chunks],
            dtype=np.float32,
        )

        faiss.normalize_L2(embeddings)

        self.index.add(embeddings)

        for chunk in chunks:
            metadata = {
                key: value
                for key, value in chunk.items()
                if key != "embedding"
            }

            self._metadata.append(metadata)

        logger.info(
            "Added %s vectors to FAISS index",
            len(chunks),
        )

        return self.index.ntotal

    def search(
        self,
        query_embedding: list[float],
        top_k: int,
    ) -> list[dict[str, Any]]:
        """
        Search for semantically similar chunks.

        Args:
            query_embedding: Query embedding vector.
            top_k: Maximum number of results.

        Returns:
            list[dict[str, Any]]: Ranked search results.
        """
        if self.index.ntotal == 0:
            return []

        query_vector = np.array(
            [query_embedding],
            dtype=np.float32,
        )

        faiss.normalize_L2(query_vector)

        scores, indices = self.index.search(
            query_vector,
            top_k,
        )

        results: list[dict[str, Any]] = []

        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue

            if score < 0.2:
                continue

            chunk_metadata = self._metadata[idx]

            result = {
                **chunk_metadata,
                "score": float(score),
            }

            results.append(result)

        results.sort(
            key=lambda item: item["score"],
            reverse=True,
        )

        logger.info(
            "Retrieved %s matching chunks",
            len(results),
        )

        return results