import hashlib
import json
import logging
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


LOG_DIR = Path("/tmp/rag_logs")

LOG_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

LOG_FILE = LOG_DIR / "queries.jsonl"


class JsonFormatter(logging.Formatter):
    """
    JSON-style formatter for structured logging.
    """

    def format(
        self,
        record: logging.LogRecord,
    ) -> str:
        """
        Convert log record to JSON string.

        Args:
            record: Python logging record.

        Returns:
            str: JSON formatted log line.
        """
        log_payload = {
            "timestamp": datetime.now(
                timezone.utc,
            ).isoformat(),
            "level": record.levelname,
            "message": record.getMessage(),
        }

        if hasattr(record, "extra_data"):
            log_payload.update(record.extra_data)

        return json.dumps(log_payload)


logger = logging.getLogger("rag_logger")

logger.setLevel(logging.INFO)

if not logger.handlers:
    formatter = JsonFormatter()

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(LOG_FILE)
    file_handler.setFormatter(formatter)

    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)


class QueryLogger:
    """
    Structured query logger for RAG requests.
    """

    def log_query(
        self,
        doc_id: str,
        question: str,
        latency_ms: float,
        token_count: int,
        composite_score: float,
    ) -> None:
        """
        Log query evaluation metadata.

        Args:
            doc_id: Document identifier.
            question: User query.
            latency_ms: Total query latency.
            token_count: Generated token count.
            composite_score: Evaluation score.
        """
        question_hash = hashlib.sha256(
            question.encode("utf-8")
        ).hexdigest()

        payload = {
            "doc_id": doc_id,
            "question_hash": question_hash,
            "latency_ms": latency_ms,
            "token_count": token_count,
            "composite_score": composite_score,
            "timestamp": datetime.now(
                timezone.utc,
            ).isoformat(),
        }

        logger.info(
            "rag_query",
            extra={"extra_data": payload},
        )

    def get_recent_logs(
        self,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """
        Return recent query log entries.

        Args:
            limit: Maximum number of entries.

        Returns:
            list[dict[str, Any]]: Recent log records.
        """
        if not LOG_FILE.exists():
            return []

        recent_entries: deque[str] = deque(
            maxlen=limit,
        )

        with open(
            LOG_FILE,
            "r",
            encoding="utf-8",
        ) as log_file:
            for line in log_file:
                recent_entries.append(line)

        logs: list[dict[str, Any]] = []

        for entry in recent_entries:
            try:
                logs.append(json.loads(entry))
            except json.JSONDecodeError:
                continue

        return logs


query_logger = QueryLogger()