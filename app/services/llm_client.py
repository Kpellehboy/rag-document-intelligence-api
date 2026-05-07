"""
LEARNING NOTE
=============

Decoder-only architecture vs encoder-only architecture
------------------------------------------------------

Claude and GPT models are decoder-only Transformers.

They are optimized for:
- next-token prediction
- text generation
- conversational responses
- reasoning over prompts

Decoder-only models generate text autoregressively:
they predict one token at a time based on previous tokens.

In contrast, the BERT-style embedding model from Phase 3
(all-MiniLM-L6-v2) is encoder-only.

Encoder-only models are optimized for:
- semantic understanding
- contextual embeddings
- classification
- retrieval/search

Why we pass retrieved context in the user message
-------------------------------------------------

This is the core Retrieval-Augmented Generation (RAG) pattern.

Workflow:
1. Embed the user query
2. Retrieve relevant chunks from FAISS
3. Inject retrieved chunks into the LLM prompt
4. Generate grounded answers

Without retrieval, the model relies only on pretrained memory,
which increases hallucination risk.

Retrieved context gives Claude external knowledge at runtime.

Why we use a strict system prompt
---------------------------------

LLMs naturally try to produce plausible answers even when uncertain.

A strict system prompt:
- constrains model behavior
- forces grounding in retrieved documents
- reduces hallucinations
- improves factual reliability
- encourages citation-backed responses

This is essential for production-grade RAG systems.
"""

import logging
import time
from dataclasses import dataclass

import anthropic
from anthropic import AsyncAnthropic
from fastapi import HTTPException


logger = logging.getLogger(__name__)

logging.basicConfig(level=logging.INFO)


@dataclass
class LLMResponse:
    """
    Structured response returned from Claude.
    """

    model_name: str
    answer: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    finish_reason: str


class ClaudeClient:
    """
    Async Claude API wrapper for Retrieval-Augmented Generation.
    """

    SYSTEM_PROMPT: str = (
        "You are a precise document assistant. Answer ONLY from the "
        "provided context. If the answer is not in the document, say "
        "I could not find this in the provided document. "
        "Cite the specific passage that supports your answer."
    )

    def __init__(
        self,
        api_key: str,
    ) -> None:
        """
        Initialize Claude API client.

        Args:
            api_key: Anthropic API key.
        """
        self.client = AsyncAnthropic(
            api_key=api_key,
        )

        self.model_name = "claude-3-5-haiku-20241022"

        self.max_tokens = 1024

        logger.info(
            "Initialized Claude client with model '%s'",
            self.model_name,
        )

    async def complete(
        self,
        context: str,
        question: str,
    ) -> LLMResponse:
        """
        Generate a grounded response using retrieved context.

        Args:
            context: Retrieved document context.
            question: User question.

        Raises:
            HTTPException: If Claude API request fails.

        Returns:
            LLMResponse: Structured model response.
        """
        user_message = f"""
Context:
{context}

Question:
{question}
"""

        start_time = time.perf_counter()

        try:
            response = await self.client.messages.create(
                model=self.model_name,
                max_tokens=self.max_tokens,
                system=self.SYSTEM_PROMPT,
                messages=[
                    {
                        "role": "user",
                        "content": user_message,
                    }
                ],
            )

            latency_ms = round(
                (time.perf_counter() - start_time) * 1000,
                2,
            )

            answer_text = ""

            for block in response.content:
                if hasattr(block, "text"):
                    answer_text += block.text

            logger.info(
                "Claude completion generated in %s ms",
                latency_ms,
            )

            return LLMResponse(
                model_name=self.model_name,
                answer=answer_text.strip(),
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                latency_ms=latency_ms,
                finish_reason=response.stop_reason or "unknown",
            )

        except anthropic.APIError as exc:
            logger.exception(
                "Anthropic API error occurred"
            )

            raise HTTPException(
                status_code=502,
                detail=f"Claude API error: {str(exc)}",
            ) from exc