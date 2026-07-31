"""E2E 테스트: FastAPI 엔드포인트.

실제 서버를 띄우지 않고 TestClient로 API를 테스트.
모든 서비스는 Mock으로 교체하여 GPU/Qdrant 없이 실행.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from sota_rag.guardrails.base import GuardrailAction, GuardrailResult
from sota_rag.models.llm_client import LLMResponse, TokenUsage
from sota_rag.models.reranker import RankedDocument
from sota_rag.pipeline.rag_pipeline import RAGResponse
from sota_rag.retriever.vectorstore import Document


def make_mock_rag_response() -> RAGResponse:
    """테스트용 RAGResponse 생성."""
    doc = Document(
        content="테스트 문서 내용",
        metadata={
            "source_file": "/data/test.pdf",
            "page_number": 1,
            "section_title": "테스트 섹션",
        },
    )
    return RAGResponse(
        answer="테스트 답변입니다. [출처 1] 참조.",
        sources=[RankedDocument(document=doc, relevance_score=0.9, original_rank=0)],
        guardrail_results=[
            GuardrailResult(
                action=GuardrailAction.PASS,
                confidence=1.0,
                reason="안전한 입력",
            )
        ],
        metadata={
            "total_time_ms": 100.0,
            "retrieval_time_ms": 50.0,
            "generation_time_ms": 50.0,
        },
    )


@pytest.fixture
def app_with_mocks():
    """Mock이 주입된 FastAPI 앱 생성."""
    mock_pipeline = AsyncMock()
    mock_pipeline.process.return_value = make_mock_rag_response()

    mock_indexer = MagicMock()
    from sota_rag.ingestion.indexer import IndexResult
    mock_indexer.reindex_file.return_value = IndexResult(
        file_path="/data/test.pdf",
        num_chunks=5,
        success=True,
        duration_ms=100.0,
    )
    mock_indexer.index_directory.return_value = [
        IndexResult(file_path="/data/test.pdf", num_chunks=5, success=True, duration_ms=100.0)
    ]

    # dependencies 모듈의 싱글톤 교체
    import sota_rag.api.dependencies as deps
    deps._rag_pipeline = mock_pipeline
    deps._document_indexer = mock_indexer
    deps._llm_client = AsyncMock()
    deps._model_manager = MagicMock()
    deps._model_manager.get_model_status.return_value = {
        "embedder": True,
        "reranker": True,
        "injection_detector": False,
        "hallucination_detector": False,
    }
    deps._model_manager.get_vram_usage.return_value = {
        "used_gb": 2.1,
        "free_gb": 40.9,
        "total_gb": 44.0,
        "utilization_pct": 4.8,
    }

    from sota_rag.api.app import create_app

    # lifespan 이벤트 비활성화 (테스트 환경에서는 직접 초기화하지 않음)
    from contextlib import asynccontextmanager
    from fastapi import FastAPI

    @asynccontextmanager
    async def no_lifespan(app):
        yield

    app = FastAPI(lifespan=no_lifespan)
    from sota_rag.api.routes.health import router as health_router
    from sota_rag.api.routes.ingest import router as ingest_router
    from sota_rag.api.routes.query import router as query_router

    app.include_router(query_router)
    app.include_router(ingest_router)
    app.include_router(health_router)

    return app


class TestQueryEndpoint:
    """질의 API 테스트."""

    def test_query_success(self, app_with_mocks):
        """기본 질의 요청 성공."""
        with TestClient(app_with_mocks) as client:
            response = client.post(
                "/api/v1/query",
                json={"query": "테스트 질문입니다."},
            )
        assert response.status_code == 200
        data = response.json()
        assert "answer" in data
        assert "sources" in data
        assert "guardrails" in data

    def test_query_empty_query_fails(self, app_with_mocks):
        """빈 쿼리 요청 실패."""
        with TestClient(app_with_mocks) as client:
            response = client.post(
                "/api/v1/query",
                json={"query": ""},
            )
        assert response.status_code == 422  # Pydantic 유효성 검사 실패

    def test_query_too_long_fails(self, app_with_mocks):
        """너무 긴 쿼리 요청 실패."""
        with TestClient(app_with_mocks) as client:
            response = client.post(
                "/api/v1/query",
                json={"query": "a" * 2001},
            )
        assert response.status_code == 422


class TestIngestEndpoint:
    """문서 수집 API 테스트."""

    def test_ingest_file_success(self, app_with_mocks):
        """파일 인덱싱 요청 성공."""
        with TestClient(app_with_mocks) as client:
            response = client.post(
                "/api/v1/ingest",
                json={"file_path": "/data/test.pdf"},
            )
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["num_chunks"] == 5

    def test_ingest_batch_success(self, app_with_mocks):
        """디렉토리 일괄 인덱싱 요청 성공."""
        with TestClient(app_with_mocks) as client:
            response = client.post(
                "/api/v1/ingest/batch",
                json={"directory_path": "/data"},
            )
        assert response.status_code == 200
        assert isinstance(response.json(), list)


class TestHealthEndpoint:
    """헬스체크 API 테스트."""

    def test_health_check(self, app_with_mocks):
        """기본 헬스체크."""
        with TestClient(app_with_mocks) as client:
            response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"
