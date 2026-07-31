"""통합 테스트: 검색 체인 (Qdrant Mock)."""

from __future__ import annotations

import numpy as np
import pytest

from sota_rag.retriever.hybrid_retriever import HybridRetriever
from sota_rag.retriever.vectorstore import Document, SearchResult


class TestRetrieverChain:
    """검색 체인 통합 테스트 (Mock 기반)."""

    def test_hybrid_rrf_with_mock_retrievers(self, mock_vectorstore, mock_embedder):
        """Dense + Sparse → RRF 퓨전 통합 테스트."""
        from sota_rag.retriever.dense_retriever import DenseRetriever
        from sota_rag.retriever.sparse_retriever import SparseRetriever
        from unittest.mock import MagicMock

        # Mock 검색기 설정
        dense_retriever = MagicMock()
        sparse_retriever = MagicMock()

        # 검색 결과 생성
        docs = [
            Document(content=f"문서 {i}", id=f"doc_{i}")
            for i in range(5)
        ]
        dense_results = [SearchResult(document=docs[i], score=1.0 - i*0.1, rank=i) for i in range(5)]
        sparse_results = [SearchResult(document=docs[4-i], score=1.0 - i*0.1, rank=i) for i in range(5)]

        dense_retriever.retrieve.return_value = dense_results
        sparse_retriever.retrieve.return_value = sparse_results

        # 하이브리드 검색
        hybrid = HybridRetriever(
            dense_retriever=dense_retriever,
            sparse_retriever=sparse_retriever,
            rrf_k=60,
        )

        results = hybrid.retrieve(query="테스트 쿼리", top_k=5)

        assert len(results) > 0
        assert len(results) <= 5
        # 순위 0이 가장 높은 점수여야 함
        for i in range(len(results) - 1):
            assert results[i].score >= results[i+1].score

    def test_reranking_retriever_with_mock(self, mock_embedder, mock_reranker):
        """리랭킹 포함 검색 통합 테스트."""
        from sota_rag.retriever.reranking import RerankingRetriever
        from unittest.mock import MagicMock

        hybrid_retriever = MagicMock()
        docs = [Document(content=f"문서 {i}", id=f"doc_{i}") for i in range(5)]
        hybrid_retriever.retrieve.return_value = [
            SearchResult(document=doc, score=0.9 - i*0.1, rank=i)
            for i, doc in enumerate(docs)
        ]

        reranking_retriever = RerankingRetriever(
            hybrid_retriever=hybrid_retriever,
            reranker=mock_reranker,
        )

        results = reranking_retriever.retrieve_and_rerank(
            query="테스트 쿼리",
            initial_top_k=5,
            final_top_k=3,
        )

        assert len(results) <= 3
        # relevance_score 기준 정렬
        for i in range(len(results) - 1):
            assert results[i].relevance_score >= results[i+1].relevance_score
