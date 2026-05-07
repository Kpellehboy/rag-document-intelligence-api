import logging
from typing import Any
from uuid import uuid4

import fitz
from fastapi import HTTPException
from langchain_text_splitters import RecursiveCharacterTextSplitter


logger = logging.getLogger(__name__)

logging.basicConfig(level=logging.INFO)


class DocumentChunker:
    """
    Service for parsing and chunking uploaded documents.
    """

    async def parse(
        self,
        file_bytes: bytes,
        filename: str,
    ) -> list[dict[str, Any]]:
        """
        Parse a PDF or TXT document into page-level text records.

        Args:
            file_bytes: Raw file content as bytes.
            filename: Original uploaded filename.

        Raises:
            HTTPException: If file type is unsupported.

        Returns:
            list[dict[str, Any]]: Parsed page records containing
            page number, raw text, and source filename.
        """
        extension = filename.lower().split(".")[-1]

        if extension == "pdf":
            return await self._parse_pdf(
                file_bytes=file_bytes,
                filename=filename,
            )

        if extension == "txt":
            return await self._parse_txt(
                file_bytes=file_bytes,
                filename=filename,
            )

        raise HTTPException(
            status_code=415,
            detail="Unsupported file type. Only PDF and TXT are allowed.",
        )

    async def _parse_pdf(
        self,
        file_bytes: bytes,
        filename: str,
    ) -> list[dict[str, Any]]:
        """
        Extract text from PDF pages using PyMuPDF.

        Args:
            file_bytes: PDF file bytes.
            filename: Source filename.

        Returns:
            list[dict[str, Any]]: Extracted page data.
        """
        pages: list[dict[str, Any]] = []

        pdf_document = fitz.open(
            stream=file_bytes,
            filetype="pdf",
        )

        for page_index, page in enumerate(pdf_document):
            text = page.get_text("text").strip()

            pages.append(
                {
                    "page_num": page_index + 1,
                    "raw_text": text,
                    "source_file": filename,
                }
            )

        pdf_document.close()

        return pages

    async def _parse_txt(
        self,
        file_bytes: bytes,
        filename: str,
    ) -> list[dict[str, Any]]:
        """
        Decode TXT file bytes as UTF-8.

        Args:
            file_bytes: TXT file bytes.
            filename: Source filename.

        Returns:
            list[dict[str, Any]]: Parsed text page structure.
        """
        text = file_bytes.decode("utf-8").strip()

        return [
            {
                "page_num": 1,
                "raw_text": text,
                "source_file": filename,
            }
        ]

    def chunk(
        self,
        pages: list[dict[str, Any]],
        chunk_size: int,
        overlap: int,
    ) -> list[dict[str, Any]]:
        """
        Split parsed pages into retrieval-ready chunks.

        Uses RecursiveCharacterTextSplitter with hierarchical
        splitting strategy:
        paragraph -> sentence -> word -> character.

        Args:
            pages: Parsed page records.
            chunk_size: Maximum chunk size.
            overlap: Overlap between chunks.

        Returns:
            list[dict[str, Any]]: Structured chunk objects.
        """
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            separators=[
                "\n\n",
                "\n",
                ". ",
                " ",
                "",
            ],
        )

        chunks: list[dict[str, Any]] = []

        for page in pages:
            split_chunks = splitter.split_text(
                page["raw_text"]
            )

            for chunk_text in split_chunks:
                cleaned_chunk = chunk_text.strip()

                if len(cleaned_chunk) < 20:
                    continue

                chunk_record = {
                    "chunk_id": str(uuid4()),
                    "text": cleaned_chunk,
                    "source": page["source_file"],
                    "page_num": page["page_num"],
                    "token_est": round(
                        len(cleaned_chunk.split()) * 1.3
                    ),
                }

                chunks.append(chunk_record)

        logger.info(
            "Generated %s chunks from document",
            len(chunks),
        )

        return chunks

    def validate_file_size(
        self,
        file_bytes: bytes,
        max_mb: int,
    ) -> None:
        """
        Validate uploaded file size.

        Args:
            file_bytes: Raw uploaded bytes.
            max_mb: Maximum allowed size in megabytes.

        Raises:
            HTTPException: If file exceeds allowed limit.
        """
        file_size_mb = len(file_bytes) / (1024 * 1024)

        if file_size_mb > max_mb:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"File exceeds maximum allowed size "
                    f"of {max_mb} MB."
                ),
            )