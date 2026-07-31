"""Sparse (BM25) 검색 모듈.

Kiwi 형태소 분석으로 토큰을 추출하고, Qdrant의 Sparse 벡터 검색 수행.

임베딩 모델(PwC-Embedding_expr)은 Dense 벡터만 제공하고 Sparse 임베딩은
지원하지 않으므로, Sparse 검색은 Kiwi 형태소 분석 기반 BM25로 별도 구성.
"""

from __future__ import annotations

import hashlib

from sota_rag.retriever.vectorstore import QdrantVectorStore, SearchResult
from sota_rag.utils.korean_nlp import KoreanNLP
from sota_rag.utils.logging import get_logger

logger = get_logger(__name__)

# 스파스 벡터 토큰 공간 크기 (충돌 최소화를 위해 큰 값 사용)
_VOCAB_SIZE = 2**20  # 약 100만


def _token_to_id(token: str) -> int:
    """토큰 문자열을 정수 인덱스로 변환 (murmur-hash 유사).

    MD5 해시의 앞 4바이트를 정수로 변환 후 VOCAB_SIZE로 모듈로.
    mmh3 미설치 환경을 고려하여 hashlib 사용.

    Args:
        token: 토큰 문자열

    Returns:
        0 ~ _VOCAB_SIZE - 1 범위의 정수
    """
    h = int(hashlib.md5(token.encode("utf-8")).hexdigest()[:8], 16)
    return h % _VOCAB_SIZE


def build_sparse_vector(tokens: list[str]) -> dict[int, float]:
    """토큰 리스트를 Qdrant SparseVector 형식 dict로 변환.

    TF(Term Frequency) 가중치를 사용.

    Args:
        tokens: 형태소 분석된 토큰 리스트

    Returns:
        {token_id: tf_weight} dict
    """
    if not tokens:
        return {}

    # TF 계산
    tf: dict[str, int] = {}
    for tok in tokens:
        tf[tok] = tf.get(tok, 0) + 1

    # token → int 인덱스 매핑 + TF 정규화
    sparse: dict[int, float] = {}
    total = len(tokens)
    for tok, count in tf.items():
        idx = _token_to_id(tok)
        weight = count / total  # 정규화된 TF
        # 충돌 시 값 합산
        sparse[idx] = sparse.get(idx, 0.0) + weight

    return sparse


class SparseRetriever:
    """Kiwi + Qdrant Sparse 벡터 기반 BM25 검색기.

    인덱싱 시:
        - 문서 텍스트 → Kiwi 형태소 분석 → 핵심 토큰 추출
        - 토큰별 TF 가중치 계산
        - Qdrant Sparse 벡터로 저장

    검색 시:
        - 쿼리 → Kiwi 형태소 분석 → 핵심 토큰 추출
        - Qdrant Sparse 벡터 검색
    """

    def __init__(self, korean_nlp: KoreanNLP, vectorstore: QdrantVectorStore) -> None:
        """
        Args:
            korean_nlp: KoreanNLP 인스턴스
            vectorstore: QdrantVectorStore 인스턴스
        """
        self._nlp = korean_nlp
        self._vectorstore = vectorstore

    def build_sparse_vector(self, text: str) -> dict[int, float]:
        """텍스트를 Qdrant SparseVector 형식 dict로 변환.

        Args:
            text: 변환할 텍스트

        Returns:
            {token_id: weight} dict (Qdrant SparseVector 형식)
        """
        tokens = self._nlp.extract_bm25_tokens(text)
        return build_sparse_vector(tokens)

    def retrieve(
        self,
        query: str,
        top_k: int = 100,
        filters: dict | None = None,
    ) -> list[SearchResult]:
        """Sparse (BM25) 검색.

        1. 쿼리를 Kiwi 형태소 분석 → 핵심 토큰 추출
        2. Qdrant Sparse 벡터 검색

        Args:
            query: 사용자 쿼리 텍스트
            top_k: 반환할 상위 문서 수
            filters: 검색 필터 조건

        Returns:
            score 내림차순 SearchResult 리스트
        """
        sparse_vector = self.build_sparse_vector(query)

        if not sparse_vector:
            logger.warning("sparse_vector_empty", query=query[:50])
            return []

        results = self._vectorstore.search_sparse(
            sparse_vector=sparse_vector,
            top_k=top_k,
            filters=filters,
        )

        # rank 재설정
        for i, result in enumerate(results):
            result.rank = i

        logger.debug("sparse_retrieve_done", query_len=len(query), results=len(results))
        return results
