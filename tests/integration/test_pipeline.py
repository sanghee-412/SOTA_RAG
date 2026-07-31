"""통합 테스트: 전체 파이프라인 (LLM Mock).

GPU/Qdrant 없이 전체 파이프라인 흐름을 검증.
실제 모델 컴포넌트는 Mock으로 교체.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch, AsyncMock

import pytest

from sota_rag.guardrails.base import GuardrailAction, GuardrailResult
from sota_rag.guardrails.input.pii_detector import PIIDetector
from sota_rag.guardrails.output.citation_verifier import CitationVerifier
from sota_rag.guardrails.output.pii_filter import OutputPIIFilter
from sota_rag.models.llm_client import LLMResponse, TokenUsage
from sota_rag.models.reranker import RankedDocument
from sota_rag.pipeline.prompt_builder import PromptBuilder
from sota_rag.pipeline.rag_pipeline import RAGPipeline, RAGRequest
from sota_rag.retriever.vectorstore import Document


def make_ranked_doc(content: str, source: str = "/data/test.pdf") -> RankedDocument:
    doc = Document(
        content=content,
        metadata={"source_file": source, "page_number": 1, "section_title": "테스트"},
    )
    return RankedDocument(document=doc, relevance_score=0.9, original_rank=0)


@pytest.fixture
def mock_retriever():
    retriever = MagicMock()
    retriever.retrieve_and_rerank.return_value = [
        make_ranked_doc("테스트 문서 내용입니다."),
        make_ranked_doc("두 번째 문서 내용입니다."),
    ]
    return retriever


@pytest.fixture
def mock_llm():
    client = AsyncMock()
    client.generate.return_value = LLMResponse(
        content="테스트 답변입니다. [출처 1] 참조.",
        usage=TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
        model="test-model",
        finish_reason="stop",
    )
    return client


@pytest.fixture
def pipeline(mock_retriever, mock_llm) -> RAGPipeline:
    pii_detector = PIIDetector()
    output_pii = OutputPIIFilter(pii_detector=pii_detector)
    citation_verifier = CitationVerifier()

    return RAGPipeline(
        reranking_retriever=mock_retriever,
        llm_client=mock_llm,
        input_guardrails=[pii_detector],
        output_guardrails=[output_pii, citation_verifier],
        prompt_builder=PromptBuilder(),
        initial_top_k=10,
    )


@pytest.mark.asyncio
class TestRAGPipeline:
    """RAG 파이프라인 통합 테스트."""

    async def test_basic_query(self, pipeline: RAGPipeline):
        """기본 질의 처리 테스트."""
        request = RAGRequest(query="테스트 질문입니다.")
        response = await pipeline.process(request)

        assert response.answer != ""
        assert not response.is_blocked
        assert len(response.sources) > 0

    async def test_pii_in_query_masked(self, pipeline: RAGPipeline):
        """쿼리의 PII 마스킹 테스트."""
        request = RAGRequest(query="010-1234-5678로 연락하면 어디인가요?")
        response = await pipeline.process(request)

        # 차단되지 않고 처리되어야 함
        assert not response.is_blocked

        # PII MASK 가드레일 결과 존재
        mask_results = [
            gr for gr in response.guardrail_results
            if gr.action == GuardrailAction.MASK
        ]
        assert len(mask_results) >= 1

    async def test_empty_retrieval_returns_no_results_message(self, mock_llm):
        """검색 결과 없을 때 적절한 메시지 반환."""
        empty_retriever = MagicMock()
        empty_retriever.retrieve_and_rerank.return_value = []

        pipeline = RAGPipeline(
            reranking_retriever=empty_retriever,
            llm_client=mock_llm,
            input_guardrails=[],
            output_guardrails=[],
            prompt_builder=PromptBuilder(),
        )

        request = RAGRequest(query="아무것도 없는 질문")
        response = await pipeline.process(request)

        assert "찾을 수 없" in response.answer
        assert len(response.sources) == 0

    async def test_metadata_recorded(self, pipeline: RAGPipeline):
        """실행 메타데이터 기록 테스트."""
        request = RAGRequest(query="메타데이터 테스트")
        response = await pipeline.process(request)

        assert "total_time_ms" in response.metadata
        assert "retrieval_time_ms" in response.metadata
        assert "generation_time_ms" in response.metadata

    async def test_guardrail_results_returned(self, pipeline: RAGPipeline):
        """가드레일 결과 반환 테스트."""
        request = RAGRequest(query="일반 질문")
        response = await pipeline.process(request)

        assert isinstance(response.guardrail_results, list)
