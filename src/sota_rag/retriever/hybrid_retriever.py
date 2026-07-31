"""하이브리드 검색 모듈.

Dense + Sparse 검색 결과를 RRF (Reciprocal Rank Fusion)로 병합.

RRF 공식 (가중): score(d) = Σ w_i / (k + rank_i(d))
  - k=60: 원 논문 권장값
  - w_i: 목록별 가중치 (settings.retriever.dense_weight/sparse_weight, 기본 균등 1.0)
  - 각 검색 결과 목록에서의 순위(0-indexed) 기반
"""

from __future__ import annotations

from sota_rag.retriever.dense_retriever import DenseRetriever
from sota_rag.retriever.sparse_retriever import SparseRetriever
from sota_rag.retriever.vectorstore import SearchResult
from sota_rag.utils.logging import get_logger

logger = get_logger(__name__)


class HybridRetriever:
    """Dense + Sparse 하이브리드 검색기.

    두 검색을 독립적으로 실행 후 RRF 퓨전으로 병합.
    """

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        sparse_retriever: SparseRetriever,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
    ) -> None:
        """
        Args:
            dense_retriever: DenseRetriever 인스턴스
            sparse_retriever: SparseRetriever 인스턴스
            rrf_k: RRF 파라미터 k (원 논문 권장값 60)
            dense_weight: RRF 융합 시 Dense 결과에 적용할 가중치
            sparse_weight: RRF 융합 시 Sparse 결과에 적용할 가중치
        """
        self._dense = dense_retriever
        self._sparse = sparse_retriever
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight

    @staticmethod
    def reciprocal_rank_fusion(
        results_list: list[list[SearchResult]],
        k: int = 60,
        weights: list[float] | None = None,
    ) -> list[SearchResult]:
        """가중 RRF 알고리즘.

        score(d) = Σ w_i / (k + rank_i(d))

        weights가 None이면 모든 목록에 동일 가중치(1.0)를 적용(기존 비가중 RRF와 동일).
        중복 문서 자동 병합 (document ID 기준).

        Args:
            results_list: 여러 검색 결과 목록
            k: RRF k 파라미터
            weights: results_list와 같은 순서의 가중치 리스트 (None이면 균등 가중치)

        Returns:
            RRF 점수 내림차순으로 정렬된 SearchResult 리스트
        """
        if weights is None:
            weights = [1.0] * len(results_list)
        elif len(weights) != len(results_list):
            raise ValueError("weights의 길이는 results_list의 길이와 같아야 합니다.")

        # doc_id → (최신 document 객체, 누적 RRF 점수)
        doc_scores: dict[str, tuple[SearchResult, float]] = {}

        for results, weight in zip(results_list, weights):
            for rank, result in enumerate(results):
                doc_id = result.document.id
                rrf_score = weight / (k + rank + 1)  # rank는 0-indexed

                if doc_id in doc_scores:
                    prev_result, prev_score = doc_scores[doc_id]
                    doc_scores[doc_id] = (prev_result, prev_score + rrf_score)
                else:
                    doc_scores[doc_id] = (result, rrf_score)

        # RRF 점수 기준 내림차순 정렬
        sorted_items = sorted(doc_scores.values(), key=lambda x: x[1], reverse=True)

        fused = []
        for rank, (result, rrf_score) in enumerate(sorted_items):
            fused.append(SearchResult(document=result.document, score=rrf_score, rank=rank))

        return fused

    def retrieve(
        self,
        query: str,
        top_k: int = 100,
        filters: dict | None = None,
    ) -> list[SearchResult]:
        """하이브리드 검색 + RRF 퓨전.

        1. Dense 검색 (PwC-Embedding_expr) → Top-K 후보
        2. Sparse 검색 (BM25-Kiwi) → Top-K 후보
        3. RRF 퓨전으로 두 결과 병합 + 재정렬
        4. 병합된 Top-K 반환

        Args:
            query: 사용자 쿼리
            top_k: 최종 반환 문서 수
            filters: 검색 필터 조건

        Returns:
            RRF 점수 내림차순 SearchResult 리스트
        """
        # Dense 검색
        dense_results = self._dense.retrieve(query=query, top_k=top_k, filters=filters)
        logger.debug("dense_results", count=len(dense_results))

        # Sparse 검색
        sparse_results = self._sparse.retrieve(query=query, top_k=top_k, filters=filters)
        logger.debug("sparse_results", count=len(sparse_results))

        # RRF 퓨전
        fused = self.reciprocal_rank_fusion(
            results_list=[dense_results, sparse_results],
            k=self.rrf_k,
            weights=[self.dense_weight, self.sparse_weight],
        )

        logger.info(
            "hybrid_retrieve_done",
            dense=len(dense_results),
            sparse=len(sparse_results),
            fused=len(fused),
            returned=min(top_k, len(fused)),
        )

        return fused[:top_k]
