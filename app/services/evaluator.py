from dataclasses import dataclass

from app.services.llm_client import LLMResponse


@dataclass
class EvalScore:
    """
    Evaluation metrics for a generated LLM response.
    """

    model_name: str
    latency_score: float
    length_score: float
    citation_found: bool
    refusal_detected: bool
    tokens_per_sec: float
    composite_score: float


class LLMEvaluator:
    """
    Lightweight evaluator for Retrieval-Augmented Generation responses.
    """

    def score_response(
        self,
        response: LLMResponse,
        context_chunks: list[dict],
    ) -> EvalScore:
        """
        Compute quality metrics for an LLM response.

        Args:
            response: Claude model response.
            context_chunks: Retrieved document chunks.

        Returns:
            EvalScore: Computed evaluation metrics.
        """
        latency_score = max(
            0.0,
            min(
                1.0,
                1 - (response.latency_ms / 5000),
            ),
        )

        length_score = min(
            len(response.answer.split()) / 100,
            1.0,
        )

        answer_lower = response.answer.lower()

        citation_found = False

        for chunk in context_chunks:
            chunk_text = chunk.get("text", "").strip()

            if not chunk_text:
                continue

            shortened = chunk_text[:80].lower()

            if shortened and shortened in answer_lower:
                citation_found = True
                break

        refusal_detected = (
            "not in the" in answer_lower
        )

        latency_seconds = max(
            response.latency_ms / 1000,
            0.001,
        )

        tokens_per_sec = round(
            response.output_tokens / latency_seconds,
            2,
        )

        citation_score = 1.0 if citation_found else 0.0

        refusal_score = 0.0 if refusal_detected else 1.0

        composite_score = round(
            (
                (latency_score * 0.25)
                + (length_score * 0.20)
                + (citation_score * 0.35)
                + (refusal_score * 0.20)
            ),
            4,
        )

        return EvalScore(
            model_name=response.model_name,
            latency_score=round(latency_score, 4),
            length_score=round(length_score, 4),
            citation_found=citation_found,
            refusal_detected=refusal_detected,
            tokens_per_sec=tokens_per_sec,
            composite_score=composite_score,
        )