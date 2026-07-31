"""청킹 단위 테스트 (KoreanNLP Mock 사용)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from sota_rag.config.settings import ChunkingSettings
from sota_rag.ingestion.chunker import Chunk, DocumentChunker
from sota_rag.ingestion.parsers.base import ParsedDocument, SectionContent


@pytest.fixture
def mock_nlp():
    """KoreanNLP Mock - GPU 없이 테스트 가능하도록."""
    nlp = MagicMock()
    # 문장 분리: 마침표 기준 단순 분리
    nlp.split_sentences.side_effect = lambda text: [
        s.strip() for s in text.split(".") if s.strip()
    ]
    # 토큰 수: 공백 기준 단어 수
    nlp.get_token_count.side_effect = lambda text: len(text.split())
    return nlp


@pytest.fixture
def chunker(mock_nlp) -> DocumentChunker:
    settings = ChunkingSettings(
        method="sentence",
        chunk_size=20,      # 단어 기준 20개
        chunk_overlap=5,
        max_chunk_size=40,
    )
    return DocumentChunker(korean_nlp=mock_nlp, settings=settings)


class TestChunkText:
    """chunk_text() 테스트."""

    def test_basic_chunking(self, chunker: DocumentChunker):
        """기본 청킹 동작 테스트."""
        text = "첫 번째 문장입니다. 두 번째 문장입니다. 세 번째 문장입니다."
        chunks = chunker.chunk_text(text)
        assert len(chunks) >= 1
        for chunk in chunks:
            assert isinstance(chunk, Chunk)
            assert len(chunk.content) > 0

    def test_empty_text(self, chunker: DocumentChunker):
        """빈 텍스트 처리."""
        chunks = chunker.chunk_text("")
        assert chunks == []

    def test_metadata_propagation(self, chunker: DocumentChunker):
        """메타데이터 전파 테스트."""
        text = "테스트 문장입니다."
        metadata = {"source_file": "/data/test.pdf", "section_title": "1장"}
        chunks = chunker.chunk_text(text, metadata=metadata)

        for chunk in chunks:
            assert chunk.metadata.get("source_file") == "/data/test.pdf"
            assert chunk.metadata.get("section_title") == "1장"

    def test_token_count_recorded(self, chunker: DocumentChunker):
        """토큰 수 기록 테스트."""
        text = "단어 여러 개가 있는 문장입니다."
        chunks = chunker.chunk_text(text)
        for chunk in chunks:
            assert chunk.token_count >= 0


class TestChunkDocument:
    """chunk_document() 테스트."""

    def test_chunk_index_assigned(self, chunker: DocumentChunker):
        """chunk_index와 total_chunks 메타데이터 할당."""
        doc = ParsedDocument(
            content="첫 번째 문장입니다. 두 번째 문장입니다.",
            metadata={"source_file": "/data/test.pdf"},
        )
        chunks = chunker.chunk_document(doc)

        for i, chunk in enumerate(chunks):
            assert chunk.metadata["chunk_index"] == i
            assert chunk.metadata["total_chunks"] == len(chunks)

    def test_section_chunking(self, chunker: DocumentChunker):
        """섹션 단위 청킹 테스트."""
        doc = ParsedDocument(
            content="전체 내용",
            metadata={"source_file": "/data/test.pdf"},
            sections=[
                SectionContent(title="섹션 1", content="섹션 1 내용입니다.", level=1),
                SectionContent(title="섹션 2", content="섹션 2 내용입니다.", level=1),
            ],
        )
        chunks = chunker.chunk_document(doc)

        # section_title이 메타데이터에 있어야 함
        section_titles = {c.metadata.get("section_title") for c in chunks}
        assert "섹션 1" in section_titles or "섹션 2" in section_titles

    def test_empty_document(self, chunker: DocumentChunker):
        """빈 문서 처리."""
        doc = ParsedDocument(content="", metadata={})
        chunks = chunker.chunk_document(doc)
        assert chunks == []
