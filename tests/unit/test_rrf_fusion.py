"""RRF 퓨전 단위 테스트."""

from __future__ import annotations

import pytest

from sota_rag.retriever.hybrid_retriever import HybridRetriever
from sota_rag.retriever.vectorstore import Document, SearchResult


def make_results(doc_ids: list[str], base_score: float = 1.0) -> list[SearchResult]:
    """테스트용 SearchResult 리스트 생성."""
    return [
        SearchResult(
            document=Document(content=f"doc_{doc_id}", id=doc_id),
            score=base_score - (i * 0.01),
            rank=i,
        )
        for i, doc_id in enumerate(doc_ids)
    ]


class TestRRFFusion:
    """RRF 알고리즘 테스트."""

    def test_basic_fusion(self):
        """기본 RRF 퓨전 동작 테스트."""
        dense = make_results(["doc1", "doc2", "doc3"])
        sparse = make_results(["doc2", "doc3", "doc4"])

        fused = HybridRetriever.reciprocal_rank_fusion([dense, sparse], k=60)

        assert len(fused) > 0
        # 두 검색에서 모두 상위에 등장한 doc2, doc3이 높은 순위여야 함
        top_ids = [r.document.id for r in fused[:3]]
        assert "doc2" in top_ids or "doc3" in top_ids

    def test_no_duplicates(self):
        """결과에 중복 문서가 없어야 함."""
        dense = make_results(["doc1", "doc2", "doc3"])
        sparse = make_results(["doc1", "doc2", "doc4"])  # doc1, doc2 중복

        fused = HybridRetriever.reciprocal_rank_fusion([dense, sparse], k=60)
        doc_ids = [r.document.id for r in fused]
        assert len(doc_ids) == len(set(doc_ids)), "중복 문서 존재"

    def test_rrf_score_formula(self):
        """RRF 점수 계산이 1/(k+rank+1) 공식을 따르는지 확인."""
        # 단일 결과 목록에서 순위 0의 점수는 1/(k+0+1) = 1/61
        k = 60
        results = make_results(["doc1"])
        fused = HybridRetriever.reciprocal_rank_fusion([results], k=k)

        expected_score = 1.0 / (k + 0 + 1)
        assert abs(fused[0].score - expected_score) < 1e-6

    def test_empty_results(self):
        """빈 결과 목록 처리."""
        fused = HybridRetriever.reciprocal_rank_fusion([], k=60)
        assert fused == []

    def test_one_empty_list(self):
        """한 목록이 비어있어도 동작."""
        dense = make_results(["doc1", "doc2"])
        fused = HybridRetriever.reciprocal_rank_fusion([dense, []], k=60)
        assert len(fused) == 2

    def test_document_in_both_lists_scores_higher(self):
        """두 검색 목록에 모두 있는 문서가 더 높은 점수를 받아야 함."""
        # doc_shared는 두 목록 모두에서 rank 0
        shared_doc = Document(content="공통 문서", id="shared")
        unique_dense = Document(content="Dense 전용", id="unique_dense")
        unique_sparse = Document(content="Sparse 전용", id="unique_sparse")

        dense = [
            SearchResult(document=shared_doc, score=1.0, rank=0),
            SearchResult(document=unique_dense, score=0.9, rank=1),
        ]
        sparse = [
            SearchResult(document=shared_doc, score=1.0, rank=0),
            SearchResult(document=unique_sparse, score=0.9, rank=1),
        ]

        fused = HybridRetriever.reciprocal_rank_fusion([dense, sparse], k=60)

        # shared가 최상위여야 함
        assert fused[0].document.id == "shared"

    def test_rank_assignment(self):
        """퓨전 결과의 rank가 올바르게 할당되어야 함."""
        dense = make_results(["doc1", "doc2", "doc3"])
        sparse = make_results(["doc2", "doc3", "doc4"])

        fused = HybridRetriever.reciprocal_rank_fusion([dense, sparse], k=60)

        for i, result in enumerate(fused):
            assert result.rank == i, f"rank 불일치: expected {i}, got {result.rank}"

    def test_weighted_fusion_score_formula(self):
        """[2026-07-30] 가중 RRF: score(d) = Σ w_i/(k+rank+1) 공식이 실제 반영되는지 확인.

        production 설정값(dense_weight=0.6, sparse_weight=0.4)으로 검증.
        """
        k = 60
        dense = make_results(["doc1", "doc2"])  # rank 0, 1
        sparse = make_results(["doc2", "doc3"])  # rank 0, 1

        fused = HybridRetriever.reciprocal_rank_fusion(
            [dense, sparse], k=k, weights=[0.6, 0.4]
        )
        scores = {r.document.id: r.score for r in fused}

        # doc1: dense에서만 rank 0 → 0.6/(60+0+1)
        assert scores["doc1"] == pytest.approx(0.6 / (k + 1))
        # doc2: dense rank 1 + sparse rank 0 → 0.6/(60+2) + 0.4/(60+1)
        assert scores["doc2"] == pytest.approx(0.6 / (k + 2) + 0.4 / (k + 1))
        # doc3: sparse에서만 rank 1 → 0.4/(60+2)
        assert scores["doc3"] == pytest.approx(0.4 / (k + 2))

    def test_unequal_weights_change_ranking_order(self):
        """가중치가 다르면 균등 가중치일 때와 다른 순위가 나올 수 있어야 함(기능이 실제로 동작함을 증명)."""
        # dense는 doc_a를 1등으로, sparse는 doc_b를 1등으로 꼽는 상황
        dense = make_results(["doc_a", "doc_b"])
        sparse = make_results(["doc_b", "doc_a"])

        equal = HybridRetriever.reciprocal_rank_fusion([dense, sparse], k=60, weights=[1.0, 1.0])
        dense_favored = HybridRetriever.reciprocal_rank_fusion(
            [dense, sparse], k=60, weights=[0.9, 0.1]
        )

        # 균등 가중치면 doc_a/doc_b가 동점 (둘 다 rank0+rank1 조합)
        equal_scores = {r.document.id: r.score for r in equal}
        assert equal_scores["doc_a"] == pytest.approx(equal_scores["doc_b"])

        # dense를 강하게 가중하면 dense에서 rank0인 doc_a가 확실히 1위여야 함
        assert dense_favored[0].document.id == "doc_a"

    def test_weights_length_mismatch_raises(self):
        """weights 길이가 results_list 길이와 다르면 ValueError."""
        dense = make_results(["doc1"])
        sparse = make_results(["doc2"])
        with pytest.raises(ValueError):
            HybridRetriever.reciprocal_rank_fusion([dense, sparse], k=60, weights=[1.0])
