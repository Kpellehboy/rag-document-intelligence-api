import pytest
from fastapi import HTTPException

from app.services.chunker import DocumentChunker


@pytest.mark.asyncio
async def test_parse_txt_file():
    """
    Test parsing inline TXT bytes.
    """
    chunker = DocumentChunker()

    file_bytes = b"This is a sample text document."

    result = await chunker.parse(
        file_bytes=file_bytes,
        filename="sample.txt",
    )

    assert len(result) == 1
    assert result[0]["page_num"] == 1
    assert result[0]["source_file"] == "sample.txt"
    assert "sample text document" in result[0]["raw_text"]


def test_chunk_overlap_respected():
    """
    Test chunk overlap behavior on large text.
    """
    chunker = DocumentChunker()

    large_text = "A" * 2000

    pages = [
        {
            "page_num": 1,
            "raw_text": large_text,
            "source_file": "large.txt",
        }
    ]

    chunks = chunker.chunk(
        pages=pages,
        chunk_size=500,
        overlap=100,
    )

    assert len(chunks) > 1

    first_chunk = chunks[0]["text"]
    second_chunk = chunks[1]["text"]

    overlap_text = first_chunk[-100:]

    assert overlap_text in second_chunk


@pytest.mark.asyncio
async def test_unsupported_file_type():
    """
    Test unsupported file extension handling.
    """
    chunker = DocumentChunker()

    with pytest.raises(HTTPException) as exc_info:
        await chunker.parse(
            file_bytes=b"malicious executable",
            filename="virus.exe",
        )

    assert exc_info.value.status_code == 415