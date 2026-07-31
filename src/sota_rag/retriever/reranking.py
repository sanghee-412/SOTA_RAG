"""Cross-Encoder 리랭킹 모듈.

하이브리드 검색 결과를 Cross-Encoder로 정밀 재정렬.
전체 검색 흐름을 하나로 통합:
    하이브리드 검색 (Top-100) → Cross-Encoder 리랭킹 → Top-5
"""

from __future__ import annotations

from sota_rag.models.reranker import RankedDocument, Reranker
from sota_rag.retriever.hybrid_retriever import HybridRetriever
from sota_rag.utils.logging import get_logger

logger = get_logger(__name__)


class RerankingRetriever:
    """리랭킹 포함 최종 검색기.

    하이브리드 검색으로 후보를 폭넓게 추출한 후,
    Cross-Encoder로 정밀하게 재정렬하여 최종 Top-K 반환.
    """

    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        reranker: Reranker,
    ) -> None:
        """
        Args:
            hybrid_retriever: HybridRetriever 인스턴스
            reranker: Reranker 인스턴스
        """
        self._hybrid = hybrid_retriever
        self._reranker = reranker

    def retrieve_and_rerank(
        self,
        query: str,
        initial_top_k: int = 100,
        final_top_k: int = 5,
        filters: dict | None = None,
    ) -> list[RankedDocument]:
        """하이브리드 검색 후 Cross-Encoder 리랭킹.

        1. 하이브리드 검색으로 initial_top_k개 후보 추출
        2. Cross-Encoder로 정밀 재정렬
        3. 상위 final_top_k개 반환

        Args:
            query: 사용자 쿼리
            initial_top_k: 1단계 검색 후보 수 (기본 100)
            final_top_k: 최종 반환 문서 수 (기본 5)
            filters: 검색 필터 조건

        Returns:
            relevance_score 내림차순 RankedDocument 리스트
        """
        # 1단계: 하이브리드 검색
        search_results = self._hybrid.retrieve(
            query=query,
            top_k=initial_top_k,
            filters=filters,
        )

        if not search_results:
            logger.warning("no_search_results", query=query[:50])
            return []

        # 2단계: Cross-Encoder 리랭킹
        documents = [result.document for result in search_results]
        ranked = self._reranker.rerank(
            query=query,
            documents=documents,
            top_k=final_top_k,
        )

        logger.info(
            "reranking_done",
            candidates=len(documents),
            final=len(ranked),
        )

        return ranked
