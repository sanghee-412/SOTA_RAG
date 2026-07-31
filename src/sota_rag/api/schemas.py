"""API 요청/응답 Pydantic 스키마."""

from __future__ import annotations

from pydantic import BaseModel, Field


# ─── 질의 API ───

class QueryRequest(BaseModel):
    """질의 요청."""

    query: str = Field(..., description="사용자 질문", min_length=1, max_length=8000)
    chat_history: list[dict] | None = Field(None, description="이전 대화 기록")
    filters: dict | None = Field(None, description="검색 필터 (예: source_file, section)")
    max_sources: int | None = Field(
        None,
        description="최대 참조 문서 수 (미지정 시 configs/default.yaml의 reranker.top_k 사용)",
        ge=1,
        le=20,
    )


class SourceDocument(BaseModel):
    """참조 문서 정보."""

    content: str
    source_file: str
    page_number: int | None = None
    section_title: str | None = None
    relevance_score: float


class GuardrailInfo(BaseModel):
    """가드레일 판정 정보."""

    name: str
    action: str         # pass, block, mask, warn, regenerate
    confidence: float
    reason: str | None = None


class QueryResponse(BaseModel):
    """질의 응답."""

    answer: str
    sources: list[SourceDocument]
    guardrails: list[GuardrailInfo]
    metadata: dict      # timing, token usage 등
    is_blocked: bool = False


# ─── 문서 수집 API ───

class IngestRequest(BaseModel):
    """단일 파일 수집 요청."""

    file_path: str = Field(..., description="인덱싱할 파일 경로")
    overwrite: bool = Field(True, description="기존 인덱스 덮어쓰기 여부")


class IngestDirectoryRequest(BaseModel):
    """디렉토리 일괄 수집 요청."""

    directory_path: str = Field(..., description="인덱싱할 디렉토리 경로")
    pattern: str = Field("**/*", description="파일 패턴 (glob)")
    overwrite: bool = Field(True, description="기존 인덱스 덮어쓰기 여부")


class IngestResponse(BaseModel):
    """수집 응답."""

    file_path: str
    num_chunks: int
    success: bool
    error: str | None = None
    duration_ms: float


# ─── 헬스체크 ───

class HealthResponse(BaseModel):
    """헬스체크 응답."""

    status: str                         # healthy, degraded, unhealthy
    vllm_server: bool                   # vLLM 서버 연결 상태
    qdrant: bool                        # Qdrant 연결 상태
    models_loaded: dict[str, bool]      # 각 모델 로드 상태
    vram_usage: dict | None = None      # VRAM 사용량
