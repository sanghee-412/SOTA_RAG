"""pytest 공통 fixture.

GPU가 없는 개발 환경(노트북)에서도 단위 테스트가 동작하도록
모든 GPU 의존 컴포넌트를 Mock으로 교체.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from sota_rag.config.settings import (
    ChunkingSettings,
    EmbeddingSettings,
    InputGuardrailSettings,
    LLMSettings,
    OutputGuardrailSettings,
    QdrantSettings,
    RerankerSettings,
    RetrieverSettings,
    Settings,
)


# ─── 설정 Fixtures ───

@pytest.fixture
def embedding_settings() -> EmbeddingSettings:
    return EmbeddingSettings(
        model_name="test-embedder",
        device="cpu",
        use_fp16=False,
        max_length=128,
        batch_size=4,
        embedding_dim=1024,
    )


@pytest.fixture
def reranker_settings() -> RerankerSettings:
    return RerankerSettings(
        model_name="test-reranker",
        device="cpu",
        use_fp16=False,
        top_k=3,
    )


@pytest.fixture
def chunking_settings() -> ChunkingSettings:
    return ChunkingSettings(
        method="sentence",
        chunk_size=50,
        chunk_overlap=10,
        max_chunk_size=100,
    )


@pytest.fixture
def llm_settings() -> LLMSettings:
    return LLMSettings(
        base_url="http://localhost:8000/v1",
        model_name="test-model",
        max_tokens=512,
        temperature=0.7,
        top_p=0.8,
        timeout=30,
    )


@pytest.fixture
def test_settings(
    embedding_settings,
    reranker_settings,
    chunking_settings,
    llm_settings,
) -> Settings:
    return Settings(
        embedding=embedding_settings,
        reranker=reranker_settings,
        llm=llm_settings,
        chunking=chunking_settings,
    )


# ─── Mock Fixtures ───

@pytest.fixture
def mock_embedder(embedding_settings):
    """임베딩 모델 Mock."""
    embedder = MagicMock()
    embedder.settings = embedding_settings
    embedder.embedding_dim = 1024
    embedder.encode_query.return_value = np.random.rand(1024).astype(np.float32)
    embedder.encode_passages.side_effect = lambda texts: np.random.rand(len(texts), 1024).astype(np.float32)
    embedder.encode_single.return_value = np.random.rand(1024).astype(np.float32)
    return embedder


@pytest.fixture
def mock_reranker():
    """리랭커 Mock."""
    from sota_rag.models.reranker import RankedDocument
    from sota_rag.retriever.vectorstore import Document

    reranker = MagicMock()
    reranker.rerank.side_effect = lambda query, documents, top_k=5: [
        RankedDocument(document=doc, relevance_score=0.9 - (i * 0.1), original_rank=i)
        for i, doc in enumerate(documents[:top_k])
    ]
    return reranker


@pytest.fixture
def mock_llm_client():
    """LLM 클라이언트 Mock."""
    from sota_rag.models.llm_client import LLMResponse, TokenUsage

    client = AsyncMock()
    client.generate.return_value = LLMResponse(
        content="테스트 답변입니다. [출처 1] 참조.",
        usage=TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
        model="test-model",
        finish_reason="stop",
    )
    client.health_check.return_value = True
    return client


@pytest.fixture
def mock_vectorstore():
    """Qdrant 벡터스토어 Mock."""
    from sota_rag.retriever.vectorstore import Document, SearchResult

    vs = MagicMock()
    vs.health_check.return_value = True

    # 샘플 검색 결과 생성
    sample_docs = [
        Document(
            content=f"테스트 문서 내용 {i}",
            metadata={
                "source_file": f"/data/doc{i}.pdf",
                "page_number": i,
                "section_title": f"섹션 {i}",
                "chunk_index": i,
                "total_chunks": 5,
            },
        )
        for i in range(5)
    ]
    sample_results = [
        SearchResult(document=doc, score=0.9 - (i * 0.1), rank=i)
        for i, doc in enumerate(sample_docs)
    ]
    vs.search_dense.return_value = sample_results
    vs.search_sparse.return_value = sample_results
    vs.upsert_documents.return_value = None
    vs.delete_by_source.return_value = None
    return vs


@pytest.fixture
def sample_documents():
    """샘플 Document 리스트."""
    from sota_rag.retriever.vectorstore import Document

    return [
        Document(
            content=f"이것은 테스트 문서 {i}의 내용입니다. RAG 시스템의 검색 결과입니다.",
            metadata={
                "source_file": f"/data/test_doc_{i}.pdf",
                "page_number": i + 1,
                "section_title": f"테스트 섹션 {i}",
                "chunk_index": i,
                "total_chunks": 5,
            },
        )
        for i in range(5)
    ]
