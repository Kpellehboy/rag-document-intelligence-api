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
        Initialize embedding engine with lazy loading.
        """

        self.model_name = model_name

        # IMPORTANT:
        # Do NOT load model during startup
        self.model = None

        # all-MiniLM-L6-v2 dimension
        self.dimension = 384

        logger.info(
            "Embedding engine initialized with lazy loading"
        )

    def _load_model(self) -> None:
        """
        Load SentenceTransformer model only when needed.
        """

        if self.model is None:

            logger.info(
                "Loading embedding model: %s",
                self.model_name,
            )

            self.model = SentenceTransformer(
                self.model_name
            )

            logger.info(
                "Embedding model loaded successfully"
            )

    async def embed_chunks(
        self,
        chunks: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Generate embeddings for document chunks.
        """

        self._load_model()

        start_time = time.perf_counter()

        texts = [
            chunk["text"]
            for chunk in chunks
        ]

        embeddings = await asyncio.to_thread(
            self.model.encode,
            texts,
            convert_to_numpy=True,
            normalize_embeddings=False,
        )

        enriched_chunks = []

        for chunk, embedding in zip(
            chunks,
            embeddings,
        ):
            enriched_chunks.append(
                {
                    **chunk,
                    "embedding": embedding.tolist(),
                }
            )

        elapsed = round(
            time.perf_counter() - start_time,
            2,
        )

        logger.info(
            "Embedded %s chunks in %s sec",
            len(chunks),
            elapsed,
        )

        return enriched_chunks

    async def embed_query(
        self,
        query: str,
    ) -> list[float]:
        """
        Generate embedding for user query.
        """

        self._load_model()

        embedding = await asyncio.to_thread(
            self.model.encode,
            query,
            convert_to_numpy=True,
            normalize_embeddings=False,
        )

        return embedding.tolist()

    def get_dimension(self) -> int:
        """
        Return embedding vector dimension.
        """

        return self.dimension