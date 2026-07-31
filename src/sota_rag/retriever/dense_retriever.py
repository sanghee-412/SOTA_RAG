"""Dense 벡터 검색 모듈.

Embedder를 사용하여 쿼리를 벡터화하고, Qdrant에서 코사인 유사도 검색.
"""

from __future__ import annotations

from sota_rag.models.embedder import Embedder
from sota_rag.retriever.vectorstore import QdrantVectorStore, SearchResult
from sota_rag.utils.logging import get_logger

logger = get_logger(__name__)


class DenseRetriever:
    """Dense (벡터 유사도) 검색기.

    PwC-Embedding_expr 임베딩으로 쿼리를 벡터화 후 Qdrant 코사인 유사도 검색.
    """

    def __init__(self, embedder: Embedder, vectorstore: QdrantVectorStore) -> None:
        """
        Args:
            embedder: Embedder 인스턴스
            vectorstore: QdrantVectorStore 인스턴스
        """
        self._embedder = embedder
        self._vectorstore = vectorstore

    def retrieve(
        self,
        query: str,
        top_k: int = 100,
        filters: dict | None = None,
    ) -> list[SearchResult]:
        """Dense 벡터 유사도 검색.

        1. 쿼리를 PwC-Embedding_expr로 Dense 벡터 인코딩
        2. Qdrant에서 코사인 유사도 상위 top_k개 검색
        3. SearchResult(document, score, rank) 리스트 반환

        Args:
            query: 사용자 쿼리 텍스트
            top_k: 반환할 상위 문서 수
            filters: 검색 필터 조건

        Returns:
            score 내림차순 SearchResult 리스트
        """
        query_vector = self._embedder.encode_query(query)

        results = self._vectorstore.search_dense(
            query_vector=query_vector,
            top_k=top_k,
            filters=filters,
        )

        # rank 재설정
        for i, result in enumerate(results):
            result.rank = i

        logger.debug("dense_retrieve_done", query_len=len(query), results=len(results))
        return results
