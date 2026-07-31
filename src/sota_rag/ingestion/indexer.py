"""벡터 인덱싱 모듈.

청킹된 문서를 Dense + Sparse 벡터로 변환 후 Qdrant에 저장.
전체 인덱싱 흐름:
    원본 파일 → 파서 → ParsedDocument → 청커 → Chunks → 인덱서 → Qdrant
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from sota_rag.ingestion.chunker import Chunk, DocumentChunker
from sota_rag.ingestion.parsers.base import BaseParser
from sota_rag.models.embedder import Embedder
from sota_rag.retriever.sparse_retriever import SparseRetriever
from sota_rag.retriever.vectorstore import Document, QdrantVectorStore
from sota_rag.utils.logging import get_logger

logger = get_logger(__name__)

# 벡터 업서트 배치 크기
_UPSERT_BATCH_SIZE = 50


@dataclass
class IndexResult:
    """인덱싱 결과."""

    file_path: str
    num_chunks: int
    success: bool
    error: str | None = None
    duration_ms: float = 0.0


class DocumentIndexer:
    """문서 벡터 인덱싱.

    파서 선택 → 파싱 → 청킹 → Dense/Sparse 벡터화 → Qdrant 업서트.
    재인덱싱 시 기존 청크 전체 삭제 후 재생성 (전체 교체 전략).
    """

    def __init__(
        self,
        embedder: Embedder,
        sparse_retriever: SparseRetriever,
        vectorstore: QdrantVectorStore,
        chunker: DocumentChunker,
        parsers: list[BaseParser],
    ) -> None:
        """
        Args:
            embedder: Dense 벡터 생성용 Embedder
            sparse_retriever: Sparse 벡터 생성용 SparseRetriever
            vectorstore: QdrantVectorStore
            chunker: DocumentChunker
            parsers: [PDFParser, DOCXParser, TextParser] 등
        """
        self._embedder = embedder
        self._sparse = sparse_retriever
        self._vectorstore = vectorstore
        self._chunker = chunker
        self._parsers = parsers

    def _select_parser(self, file_path: str) -> BaseParser | None:
        """파일 확장자에 맞는 파서 선택."""
        for parser in self._parsers:
            if parser.supports(file_path):
                return parser
        return None

    def _chunks_to_documents(self, chunks: list[Chunk]) -> list[Document]:
        """Chunk 리스트를 Document 리스트로 변환 (벡터 포함).

        배치 임베딩으로 Dense 벡터 생성.
        각 청크별 Sparse 벡터 생성 (CPU, 빠름).

        Args:
            chunks: Chunk 리스트

        Returns:
            벡터가 채워진 Document 리스트
        """
        texts = [chunk.content for chunk in chunks]

        # Dense 벡터 배치 생성
        logger.info("embedding_chunks", count=len(texts))
        dense_vectors = self._embedder.encode_passages(texts)

        documents = []
        for i, chunk in enumerate(chunks):
            # Sparse 벡터 생성
            sparse_vector = self._sparse.build_sparse_vector(chunk.content)

            doc = Document(
                content=chunk.content,
                metadata=chunk.metadata,
                dense_vector=dense_vectors[i],
                sparse_vector=sparse_vector if sparse_vector else None,
            )
            documents.append(doc)

        return documents

    def index_file(self, file_path: str) -> IndexResult:
        """단일 파일 인덱싱.

        1. 파일 형식에 맞는 파서 선택
        2. 파싱 → 청킹
        3. Dense + Sparse 벡터 생성
        4. Qdrant에 업서트

        Args:
            file_path: 인덱싱할 파일 경로

        Returns:
            IndexResult
        """
        start = time.perf_counter()
        path = Path(file_path)

        if not path.exists():
            return IndexResult(
                file_path=file_path,
                num_chunks=0,
                success=False,
                error=f"파일을 찾을 수 없습니다: {file_path}",
            )

        parser = self._select_parser(file_path)
        if parser is None:
            return IndexResult(
                file_path=file_path,
                num_chunks=0,
                success=False,
                error=f"지원하지 않는 파일 형식: {path.suffix}",
            )

        try:
            logger.info("indexing_file", file=file_path)

            # 파싱
            parsed_doc = parser.parse(file_path)

            # 청킹
            chunks = self._chunker.chunk_document(parsed_doc)
            if not chunks:
                return IndexResult(
                    file_path=file_path,
                    num_chunks=0,
                    success=False,
                    error="파싱 후 청크가 생성되지 않았습니다.",
                )

            # 벡터 변환
            documents = self._chunks_to_documents(chunks)

            # Qdrant 업서트
            self._vectorstore.upsert_documents(documents, batch_size=_UPSERT_BATCH_SIZE)

            duration_ms = (time.perf_counter() - start) * 1000
            logger.info(
                "file_indexed",
                file=file_path,
                chunks=len(chunks),
                duration_ms=round(duration_ms, 1),
            )

            return IndexResult(
                file_path=file_path,
                num_chunks=len(chunks),
                success=True,
                duration_ms=round(duration_ms, 1),
            )

        except Exception as e:
            duration_ms = (time.perf_counter() - start) * 1000
            logger.error("indexing_failed", file=file_path, error=str(e))
            return IndexResult(
                file_path=file_path,
                num_chunks=0,
                success=False,
                error=str(e),
                duration_ms=round(duration_ms, 1),
            )

    def reindex_file(self, file_path: str) -> IndexResult:
        """기존 인덱스 삭제 후 재인덱싱 (전체 교체 전략).

        Args:
            file_path: 재인덱싱할 파일 경로

        Returns:
            IndexResult
        """
        logger.info("reindexing_file", file=file_path)

        # 기존 청크 삭제
        try:
            self._vectorstore.delete_by_source(file_path)
        except Exception as e:
            logger.warning("delete_existing_chunks_failed", file=file_path, error=str(e))

        # 재인덱싱
        return self.index_file(file_path)

    def index_directory(
        self,
        dir_path: str,
        pattern: str = "**/*",
        overwrite: bool = True,
    ) -> list[IndexResult]:
        """디렉토리 내 모든 파일 일괄 인덱싱.

        Args:
            dir_path: 디렉토리 경로
            pattern: glob 패턴 (기본: "**/*")
            overwrite: True이면 재인덱싱 (기존 삭제 후 재생성)

        Returns:
            IndexResult 리스트
        """
        directory = Path(dir_path)
        if not directory.exists():
            logger.error("directory_not_found", dir=dir_path)
            return []

        # 지원되는 파일만 필터링
        files = [
            f for f in directory.glob(pattern)
            if f.is_file() and self._select_parser(str(f)) is not None
        ]

        logger.info("batch_indexing_start", directory=dir_path, file_count=len(files))

        results = []
        for i, file_path in enumerate(files, start=1):
            logger.info(
                "indexing_progress",
                current=i,
                total=len(files),
                file=str(file_path),
            )
            if overwrite:
                result = self.reindex_file(str(file_path))
            else:
                result = self.index_file(str(file_path))
            results.append(result)

        success_count = sum(1 for r in results if r.success)
        logger.info(
            "batch_indexing_done",
            total=len(results),
            success=success_count,
            failed=len(results) - success_count,
        )

        return results
