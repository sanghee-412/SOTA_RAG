"""RAG 파이프라인 메인 오케스트레이터.

모든 구성요소를 연결하여 전체 RAG 흐름을 관리:
  입력 → 입력 가드레일 → 검색 → 리랭킹 → 프롬프트 구성 → LLM 생성 → 출력 가드레일 → 응답

커스텀 프레임워크로 직접 구현 (LangChain 미사용).
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

from sota_rag.guardrails.base import BaseGuardrail, GuardrailAction, GuardrailResult
from sota_rag.models.llm_client import LLMClient
from sota_rag.models.reranker import RankedDocument
from sota_rag.pipeline.prompt_builder import PromptBuilder
from sota_rag.retriever.reranking import RerankingRetriever
from sota_rag.utils.logging import get_logger

logger = get_logger(__name__)

# 할루시네이션 탐지 시 재생성 최대 횟수
_MAX_REGENERATION = 1

# 차단 시 반환할 기본 메시지
_BLOCKED_MESSAGE = (
    "요청이 보안 정책에 의해 차단되었습니다. "
    "적절한 질문으로 다시 시도해주세요."
)


@dataclass
class RAGRequest:
    """RAG 요청."""

    query: str
    chat_history: list[dict] | None = None
    filters: dict | None = None
    max_sources: int | None = None  # None이면 RAGPipeline의 default_max_sources 사용


@dataclass
class RAGResponse:
    """RAG 응답."""

    answer: str
    sources: list[RankedDocument]
    guardrail_results: list[GuardrailResult]
    metadata: dict[str, Any] = field(default_factory=dict)
    is_blocked: bool = False


class RAGPipeline:
    """전체 RAG 파이프라인 오케스트레이터.

    완전 비동기(async) 구현으로 FastAPI와 완벽 호환.
    각 단계에서 예외 발생 시 graceful degradation 적용.
    """

    def __init__(
        self,
        reranking_retriever: RerankingRetriever,
        llm_client: LLMClient,
        input_guardrails: list[BaseGuardrail],
        output_guardrails: list[BaseGuardrail],
        prompt_builder: PromptBuilder,
        initial_top_k: int = 100,
        default_max_sources: int = 5,
    ) -> None:
        """
        Args:
            reranking_retriever: RerankingRetriever 인스턴스
            llm_client: LLMClient 인스턴스
            input_guardrails: 입력 가드레일 리스트 [PIIDetector, PromptInjectionDetector]
            output_guardrails: 출력 가드레일 리스트 [HallucinationDetector, OutputPIIFilter, CitationVerifier]
            prompt_builder: PromptBuilder 인스턴스
            initial_top_k: 1단계 검색 후보 수
            default_max_sources: RAGRequest.max_sources가 None일 때 사용할 기본값
                (settings.reranker.top_k에서 전달됨)
        """
        self._retriever = reranking_retriever
        self._llm = llm_client
        self._input_guardrails = input_guardrails
        self._output_guardrails = output_guardrails
        self._prompt_builder = prompt_builder
        self._initial_top_k = initial_top_k
        self._default_max_sources = default_max_sources

    async def process(self, request: RAGRequest) -> RAGResponse:
        """전체 RAG 파이프라인 실행.

        흐름:
        1. 입력 가드레일 (PII 마스킹 → 인젝션 탐지)
        2. 검색 + 리랭킹 (하이브리드 Top-100 → Cross-Encoder Top-5)
        3. 프롬프트 구성
        4. LLM 생성
        5. 출력 가드레일 (할루시네이션 → PII → 인용 검증)
        6. 응답 반환

        Args:
            request: RAGRequest

        Returns:
            RAGResponse
        """
        total_start = time.perf_counter()
        all_guardrail_results: list[GuardrailResult] = []
        metadata: dict[str, Any] = {}

        # ─── Step 1: 입력 가드레일 ───
        processed_query, input_gr_results = await self._run_input_guardrails(request.query)
        all_guardrail_results.extend(input_gr_results)

        # 인젝션 탐지로 차단된 경우 즉시 반환
        blocked = next((r for r in input_gr_results if r.is_blocked), None)
        if blocked:
            logger.warning("request_blocked", reason=blocked.reason)
            return RAGResponse(
                answer=_BLOCKED_MESSAGE,
                sources=[],
                guardrail_results=all_guardrail_results,
                metadata={"blocked": True, "block_reason": blocked.reason},
                is_blocked=True,
            )

        # ─── Step 2: 검색 + 리랭킹 ───
        # 검색은 원문 쿼리(request.query)를 사용한다. 마스킹된 쿼리(processed_query)로
        # 검색하면 예: "j****@example.test 관련 문서"처럼 마스킹된 텍스트가 실제 문서
        # 내용과 매칭되지 않아 검색이 실패한다. PII 마스킹은 로깅·프롬프트 노출 방지가
        # 목적이며 검색 정확도를 해치면 안 되므로, 검색에는 원문을 그대로 사용하고
        # LLM에게 보여줄 프롬프트(Step 3)에만 마스킹된 버전을 사용한다.
        # 동기(블로킹) 호출이므로 별도 스레드에서 실행해 이벤트 루프를 막지 않음
        final_top_k = request.max_sources if request.max_sources is not None else self._default_max_sources
        retrieval_start = time.perf_counter()
        ranked_docs = await asyncio.to_thread(
            self._retriever.retrieve_and_rerank,
            query=request.query,
            initial_top_k=self._initial_top_k,
            final_top_k=final_top_k,
            filters=request.filters,
        )
        retrieval_ms = (time.perf_counter() - retrieval_start) * 1000
        metadata["retrieval_time_ms"] = round(retrieval_ms, 1)

        if not ranked_docs:
            logger.warning("no_documents_retrieved", query=request.query[:50])
            return RAGResponse(
                answer="제공된 문서에서 관련 정보를 찾을 수 없습니다.",
                sources=[],
                guardrail_results=all_guardrail_results,
                metadata=metadata,
            )

        # ─── Step 3: 프롬프트 구성 ───
        messages = self._prompt_builder.build_messages(
            query=processed_query,
            context_documents=ranked_docs,
            chat_history=request.chat_history,
        )

        # ─── Step 4: LLM 생성 (할루시네이션 재생성 포함) ───
        # 청크별 원문(헤더 없이)을 개별 전제로 사용 → 출처별 독립 NLI 검증
        # (하나로 이어붙인 문자열을 쓰면 512토큰 절단으로 뒤쪽 출처가 버려짐)
        context_documents = [rd.document.content for rd in ranked_docs]

        generation_start = time.perf_counter()
        answer, gen_metadata, output_gr_results = await self._generate_with_hallucination_check(
            messages=messages,
            context_documents=context_documents,
            ranked_docs=ranked_docs,
        )
        generation_ms = (time.perf_counter() - generation_start) * 1000
        metadata["generation_time_ms"] = round(generation_ms, 1)
        metadata.update(gen_metadata)
        all_guardrail_results.extend(output_gr_results)

        # ─── Step 5: 출력 PII 필터 + 인용 검증 ───
        answer, post_gr_results = await self._run_post_guardrails(
            answer=answer,
            ranked_docs=ranked_docs,
        )
        all_guardrail_results.extend(post_gr_results)

        total_ms = (time.perf_counter() - total_start) * 1000
        metadata["total_time_ms"] = round(total_ms, 1)

        logger.info(
            "rag_pipeline_done",
            retrieval_ms=metadata.get("retrieval_time_ms"),
            generation_ms=metadata.get("generation_time_ms"),
            total_ms=metadata.get("total_time_ms"),
            num_sources=len(ranked_docs),
        )

        return RAGResponse(
            answer=answer,
            sources=ranked_docs,
            guardrail_results=all_guardrail_results,
            metadata=metadata,
        )

    async def _run_input_guardrails(
        self,
        text: str,
    ) -> tuple[str, list[GuardrailResult]]:
        """입력 가드레일 체인 실행.

        순서: PIIDetector → PromptInjectionDetector
        PII 탐지 시 마스킹된 텍스트로 계속 진행.
        인젝션 탐지 시 즉시 차단 (상위에서 처리).

        Args:
            text: 원본 입력 텍스트

        Returns:
            (처리된 텍스트, 가드레일 결과 리스트)
        """
        results: list[GuardrailResult] = []
        current_text = text

        for guardrail in self._input_guardrails:
            try:
                # 동기(블로킹) 호출이므로 별도 스레드에서 실행해 이벤트 루프를 막지 않음
                result = await asyncio.to_thread(guardrail.check, current_text)
                result.details["guardrail_name"] = guardrail.name
                results.append(result)

                if result.action == GuardrailAction.MASK and result.modified_text:
                    current_text = result.modified_text
                elif result.action == GuardrailAction.BLOCK:
                    break  # 차단 시 이후 가드레일 건너뜀
            except Exception as e:
                logger.error("input_guardrail_error", guardrail=guardrail.name, error=str(e))
                # graceful degradation: 오류 발생 시 경고 후 계속
                results.append(
                    GuardrailResult(
                        action=GuardrailAction.WARN,
                        confidence=0.0,
                        reason=f"{guardrail.name} 오류: {str(e)}",
                        details={"guardrail_name": guardrail.name},
                    )
                )

        return current_text, results

    async def _generate_with_hallucination_check(
        self,
        messages: list[dict],
        context_documents: list[str],
        ranked_docs: list[RankedDocument],
    ) -> tuple[str, dict, list[GuardrailResult]]:
        """LLM 생성 + 할루시네이션 탐지 (최대 1회 재생성).

        Args:
            messages: OpenAI 형식 메시지
            context_documents: 청크별 원문 텍스트 리스트 (할루시네이션 검증용,
                각 청크가 개별 전제로 사용됨)
            ranked_docs: 리랭킹 문서 (재생성 시 재사용)

        Returns:
            (answer, metadata, guardrail_results)
        """
        gr_results: list[GuardrailResult] = []
        metadata: dict = {}

        # 할루시네이션 탐지기가 없으면 직접 생성
        hallucination_guardrail = next(
            (g for g in self._output_guardrails if "Hallucination" in g.name),
            None,
        )

        for attempt in range(_MAX_REGENERATION + 1):
            llm_response = await self._llm.generate(messages=messages)
            answer = llm_response.content

            if attempt == 0:
                metadata["tokens_used"] = {
                    "prompt": llm_response.usage.prompt_tokens,
                    "completion": llm_response.usage.completion_tokens,
                    "total": llm_response.usage.total_tokens,
                }
                metadata["model"] = llm_response.model
                metadata["finish_reason"] = llm_response.finish_reason

            # 할루시네이션 탐지
            if hallucination_guardrail is not None:
                try:
                    # 동기(블로킹) 호출이므로 별도 스레드에서 실행해 이벤트 루프를 막지 않음
                    hall_result = await asyncio.to_thread(
                        hallucination_guardrail.check, answer, context_documents=context_documents
                    )
                    hall_result.details["guardrail_name"] = hallucination_guardrail.name
                    gr_results.append(hall_result)
                    metadata["hallucination_check"] = {
                        "action": hall_result.action.value,
                        "confidence": hall_result.confidence,
                        "reason": hall_result.reason,
                    }

                    if hall_result.action == GuardrailAction.REGENERATE and attempt < _MAX_REGENERATION:
                        logger.warning(
                            "hallucination_regenerating",
                            attempt=attempt + 1,
                            reason=hall_result.reason,
                        )
                        continue  # 재생성

                    break  # PASS, WARN, 또는 재생성 한도 초과
                except Exception as e:
                    logger.error("hallucination_check_error", error=str(e))
                    break
            else:
                break

        return answer, metadata, gr_results

    async def _run_post_guardrails(
        self,
        answer: str,
        ranked_docs: list[RankedDocument],
    ) -> tuple[str, list[GuardrailResult]]:
        """출력 PII 필터 + 인용 검증 실행.

        할루시네이션 탐지는 _generate_with_hallucination_check에서 처리하므로 제외.

        Args:
            answer: LLM 생성 답변
            ranked_docs: 리랭킹 문서 (인용 검증용)

        Returns:
            (처리된 답변, 가드레일 결과 리스트)
        """
        results: list[GuardrailResult] = []
        current_answer = answer

        for guardrail in self._output_guardrails:
            if "Hallucination" in guardrail.name:
                continue  # 이미 처리됨

            try:
                # 동기(블로킹) 호출이므로 별도 스레드에서 실행해 이벤트 루프를 막지 않음
                if "Citation" in guardrail.name:
                    result = await asyncio.to_thread(
                        guardrail.check,
                        current_answer,
                        source_documents=[rd.document for rd in ranked_docs],
                    )
                else:
                    result = await asyncio.to_thread(guardrail.check, current_answer)

                result.details["guardrail_name"] = guardrail.name
                results.append(result)

                if result.action == GuardrailAction.MASK and result.modified_text:
                    current_answer = result.modified_text
            except Exception as e:
                logger.error("output_guardrail_error", guardrail=guardrail.name, error=str(e))
                results.append(
                    GuardrailResult(
                        action=GuardrailAction.WARN,
                        confidence=0.0,
                        reason=f"{guardrail.name} 오류: {str(e)}",
                        details={"guardrail_name": guardrail.name},
                    )
                )

        return current_answer, results
