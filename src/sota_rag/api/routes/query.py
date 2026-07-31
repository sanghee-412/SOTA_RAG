"""질의 API 라우터.

POST /api/v1/query  →  RAG 질의응답
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from sota_rag.api.dependencies import get_rag_pipeline
from sota_rag.api.schemas import GuardrailInfo, QueryRequest, QueryResponse, SourceDocument
from sota_rag.pipeline.rag_pipeline import RAGPipeline, RAGRequest
from sota_rag.utils.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1", tags=["query"])


@router.post("/query", response_model=QueryResponse)
async def query(
    request: QueryRequest,
    pipeline: RAGPipeline = Depends(get_rag_pipeline),
) -> QueryResponse:
    """RAG 질의응답 엔드포인트.

    1. QueryRequest → RAGRequest 변환
    2. pipeline.process() 호출
    3. RAGResponse → QueryResponse 변환
    """
    logger.info("query_received", query_len=len(request.query))

    rag_request = RAGRequest(
        query=request.query,
        chat_history=request.chat_history,
        filters=request.filters,
        max_sources=request.max_sources,
    )

    try:
        rag_response = await pipeline.process(rag_request)
    except Exception as e:
        logger.error("query_failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"질의 처리 중 오류 발생: {str(e)}")

    # 소스 문서 변환
    sources = []
    for ranked_doc in rag_response.sources:
        doc = ranked_doc.document
        sources.append(
            SourceDocument(
                content=doc.content,
                source_file=doc.metadata.get("source_file", ""),
                page_number=doc.metadata.get("page_number"),
                section_title=doc.metadata.get("section_title"),
                relevance_score=ranked_doc.relevance_score,
            )
        )

    # 가드레일 결과 변환
    guardrails = [
        GuardrailInfo(
            name=gr.details.get("guardrail_name", "guardrail"),
            action=gr.action.value,
            confidence=gr.confidence,
            reason=gr.reason,
        )
        for gr in rag_response.guardrail_results
    ]

    return QueryResponse(
        answer=rag_response.answer,
        sources=sources,
        guardrails=guardrails,
        metadata=rag_response.metadata,
        is_blocked=rag_response.is_blocked,
    )
