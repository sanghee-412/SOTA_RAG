"""헬스체크 라우터.

GET /health     →  간단한 상태 확인 (200/503)
GET /readiness  →  상세 준비 상태 확인 (각 구성요소별)
"""

from __future__ import annotations

from fastapi import APIRouter, Response

from sota_rag.api.dependencies import get_llm_client, get_model_manager, get_vectorstore
from sota_rag.api.schemas import HealthResponse
from sota_rag.utils.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(tags=["health"])


@router.get("/health")
async def health() -> dict:
    """간단한 헬스체크.

    서버가 응답 가능한 상태인지만 확인.
    200 OK 반환이면 서버 프로세스가 살아있음.
    """
    return {"status": "ok"}


@router.get("/readiness", response_model=HealthResponse)
async def readiness(response: Response) -> HealthResponse:
    """상세 준비 상태 확인.

    각 구성요소(vLLM 서버, Qdrant, 모델)의 상태를 확인.
    모두 정상이면 200, 일부 이상이면 503.
    """
    # vLLM 서버 연결 확인
    vllm_ok = False
    try:
        llm_client = get_llm_client()
        vllm_ok = await llm_client.health_check()
    except Exception:
        pass

    # Qdrant 연결 확인 (싱글톤 재사용 — 호출마다 새 클라이언트를 만들지 않음)
    qdrant_ok = False
    try:
        vs = get_vectorstore()
        qdrant_ok = vs.health_check()
    except Exception:
        pass

    # 모델 상태 확인
    models_loaded: dict[str, bool] = {}
    vram_usage = None
    try:
        model_manager = get_model_manager()
        models_loaded = model_manager.get_model_status()
        vram_usage = model_manager.get_vram_usage()
    except Exception:
        pass

    # 전체 상태 판정
    core_models_ok = models_loaded.get("embedder", False) and models_loaded.get("reranker", False)
    all_ok = vllm_ok and qdrant_ok and core_models_ok

    if all_ok:
        status = "healthy"
    elif core_models_ok:
        status = "degraded"
    else:
        status = "unhealthy"

    if status == "unhealthy":
        response.status_code = 503

    return HealthResponse(
        status=status,
        vllm_server=vllm_ok,
        qdrant=qdrant_ok,
        models_loaded=models_loaded,
        vram_usage=vram_usage,
    )
