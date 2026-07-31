"""한국어 최적 청킹 모듈.

Kiwi 문장 분리를 기반으로 의미 단위 청킹.

기본 설정 (configs/default.yaml, [2026-07-30] 임베더 max_length=512 서브워드
토큰 한계에 맞춰 조정됨 — 형태소 수와 서브워드 토큰 수 단위가 다르므로 실제
값은 configs/default.yaml의 chunking 섹션 주석 참조):
    chunk_size: 320 토큰(형태소)
    chunk_overlap: 48 토큰 (~15%)
    max_chunk_size: 272 토큰 (= chunk_size - chunk_overlap)
    sentence_splitter: kiwi
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from sota_rag.config.settings import ChunkingSettings
from sota_rag.ingestion.parsers.base import ParsedDocument
from sota_rag.utils.korean_nlp import KoreanNLP
from sota_rag.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class Chunk:
    """문서 청크.

    Attributes:
        content: 청크 텍스트
        metadata: 청크 메타데이터
        token_count: 토큰 수 (KoreanNLP 기준)
    """

    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    token_count: int = 0


class DocumentChunker:
    """한국어 문장 기반 청킹.

    전략:
        1. ParsedDocument를 Kiwi로 문장 단위 분리
        2. 문장들을 chunk_size 토큰 이내로 그룹핑
        3. chunk_overlap 토큰만큼 이전 청크의 마지막 문장들을 다음 청크에 포함
        4. max_chunk_size 초과 시 문장 중간 분할 (비상)
    """

    def __init__(self, korean_nlp: KoreanNLP, settings: ChunkingSettings) -> None:
        """
        Args:
            korean_nlp: KoreanNLP 인스턴스
            settings: ChunkingSettings (chunk_size, chunk_overlap, max_chunk_size)
        """
        self._nlp = korean_nlp
        self._settings = settings

    def chunk_text(
        self,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> list[Chunk]:
        """텍스트를 직접 청킹.

        Args:
            text: 청킹할 텍스트
            metadata: 청크에 부여할 메타데이터

        Returns:
            Chunk 리스트
        """
        if not text.strip():
            return []

        base_metadata = metadata or {}
        sentences = self._nlp.split_sentences(text)

        if not sentences:
            return []

        return self._group_sentences(sentences, base_metadata)

    def chunk_document(self, document: ParsedDocument) -> list[Chunk]:
        """ParsedDocument를 청크 리스트로 분할.

        섹션이 있으면 섹션별로 청킹 후 section_title 메타데이터 부여.
        섹션이 없으면 전체 텍스트를 단일 대상으로 청킹.

        Args:
            document: ParsedDocument

        Returns:
            Chunk 리스트 (전체, chunk_index / total_chunks 메타데이터 포함)
        """
        base_meta = {
            "source_file": document.metadata.get("source_file", ""),
            "file_type": document.metadata.get("file_type", ""),
            "file_name": document.metadata.get("file_name", ""),
        }

        raw_chunks: list[Chunk] = []

        if document.sections:
            # 섹션 단위로 청킹
            for section in document.sections:
                if not section.content.strip():
                    continue
                section_meta = {
                    **base_meta,
                    "section_title": section.title,
                }
                if section.page_number is not None:
                    section_meta["page_number"] = section.page_number
                raw_chunks.extend(self.chunk_text(section.content, section_meta))
        elif document.pages:
            # 페이지 단위로 청킹
            for page in document.pages:
                if not page.text.strip():
                    continue
                page_meta = {
                    **base_meta,
                    "page_number": page.page_number,
                }
                raw_chunks.extend(self.chunk_text(page.text, page_meta))
        else:
            # 전체 텍스트 청킹
            raw_chunks.extend(self.chunk_text(document.content, base_meta))

        # chunk_index / total_chunks 메타데이터 부여
        total = len(raw_chunks)
        for i, chunk in enumerate(raw_chunks):
            chunk.metadata["chunk_index"] = i
            chunk.metadata["total_chunks"] = total

        logger.info(
            "document_chunked",
            source=base_meta.get("source_file", ""),
            total_chunks=total,
        )

        return raw_chunks

    def _group_sentences(
        self,
        sentences: list[str],
        base_metadata: dict[str, Any],
    ) -> list[Chunk]:
        """문장 리스트를 chunk_size 기준으로 그룹핑.

        오버랩 처리: 이전 청크의 마지막 문장들을 다음 청크 앞에 붙임.

        Args:
            sentences: 문장 리스트
            base_metadata: 기본 메타데이터

        Returns:
            Chunk 리스트
        """
        chunk_size = self._settings.chunk_size
        chunk_overlap = self._settings.chunk_overlap
        max_chunk_size = self._settings.max_chunk_size

        # 각 문장의 토큰 수 미리 계산
        token_counts = [self._nlp.get_token_count(s) for s in sentences]

        chunks: list[Chunk] = []
        current_sentences: list[str] = []
        current_tokens = 0
        i = 0

        while i < len(sentences):
            sent = sentences[i]
            sent_tokens = token_counts[i]

            # 단일 문장이 max_chunk_size 초과하는 경우 강제 분할
            if sent_tokens > max_chunk_size:
                if current_sentences:
                    chunks.append(self._make_chunk(current_sentences, current_tokens, base_metadata))
                    current_sentences, current_tokens = [], 0

                # 문장을 max_chunk_size 단위로 강제 분할
                words = sent.split()
                sub_chunk_words: list[str] = []
                sub_token_count = 0
                for word in words:
                    word_tokens = self._nlp.get_token_count(word)
                    if sub_token_count + word_tokens > max_chunk_size and sub_chunk_words:
                        chunks.append(
                            self._make_chunk([" ".join(sub_chunk_words)], sub_token_count, base_metadata)
                        )
                        sub_chunk_words, sub_token_count = [], 0
                    sub_chunk_words.append(word)
                    sub_token_count += word_tokens
                if sub_chunk_words:
                    chunks.append(
                        self._make_chunk([" ".join(sub_chunk_words)], sub_token_count, base_metadata)
                    )
                i += 1
                continue

            # 현재 청크에 추가하면 chunk_size 초과하는지 확인
            if current_tokens + sent_tokens > chunk_size and current_sentences:
                chunks.append(self._make_chunk(current_sentences, current_tokens, base_metadata))

                # 오버랩: 이전 청크의 마지막 문장들을 다음 청크에 포함
                overlap_sentences, overlap_tokens = self._get_overlap_sentences(
                    current_sentences, token_counts, chunk_overlap
                )
                current_sentences = overlap_sentences
                current_tokens = overlap_tokens

            current_sentences.append(sent)
            current_tokens += sent_tokens
            i += 1

        # 마지막 청크
        if current_sentences:
            chunks.append(self._make_chunk(current_sentences, current_tokens, base_metadata))

        return chunks

    def _make_chunk(
        self,
        sentences: list[str],
        token_count: int,
        base_metadata: dict[str, Any],
    ) -> Chunk:
        """문장 리스트로 Chunk 생성."""
        content = " ".join(sentences)
        return Chunk(
            content=content,
            metadata=dict(base_metadata),
            token_count=token_count,
        )

    def _get_overlap_sentences(
        self,
        sentences: list[str],
        all_token_counts: list[int],
        overlap_tokens: int,
    ) -> tuple[list[str], int]:
        """오버랩 문장 추출.

        마지막 문장들을 역순으로 추가하여 overlap_tokens 이내로 구성.

        Args:
            sentences: 현재 청크의 문장 리스트
            all_token_counts: 전체 문장 토큰 수 (인덱스 무관하게 사용 시 직접 계산)
            overlap_tokens: 목표 오버랩 토큰 수

        Returns:
            (오버랩 문장 리스트, 오버랩 토큰 수)
        """
        overlap: list[str] = []
        tokens = 0

        for sent in reversed(sentences):
            t = self._nlp.get_token_count(sent)
            if tokens + t > overlap_tokens:
                break
            overlap.insert(0, sent)
            tokens += t

        return overlap, tokens
