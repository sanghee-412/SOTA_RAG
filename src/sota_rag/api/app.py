"""FastAPI 앱 팩토리.

앱 생성, 미들웨어, 라이프사이클 관리.

실행 방법:
    uvicorn sota_rag.api.app:create_app --factory --host 0.0.0.0 --port 8080
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from sota_rag.api.dependencies import initialize_services, shutdown_services
from sota_rag.api.routes.health import router as health_router
from sota_rag.api.routes.ingest import router as ingest_router
from sota_rag.api.routes.query import router as query_router
from sota_rag.config.settings import get_settings
from sota_rag.utils.logging import get_logger, setup_logging

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI 라이프사이클 매니저.

    startup: 모든 서비스 초기화 (모델 로드, DB 연결 등)
    shutdown: 리소스 정리
    """
    # Startup
    logger.info("app_startup_begin")
    await initialize_services()
    logger.info("app_startup_complete")

    yield

    # Shutdown
    logger.info("app_shutdown_begin")
    await shutdown_services()
    logger.info("app_shutdown_complete")


def create_app() -> FastAPI:
    """FastAPI 앱 인스턴스 생성.

    1. FastAPI 인스턴스 생성 (제목, 버전, 설명)
    2. CORS 미들웨어 추가
    3. 요청 ID 미들웨어 추가 (X-Request-ID 헤더)
    4. 요청 로깅 미들웨어 추가
    5. 라우터 등록 (query, ingest, health)
    6. lifespan 이벤트 핸들러 등록

    Returns:
        FastAPI 앱 인스턴스
    """
    # 로깅 초기 설정 (서비스 초기화 전에 기본 설정)
    try:
        settings = get_settings()
        setup_logging(level=settings.logging.level, fmt=settings.logging.format)
        cors_origins = settings.api.cors_origins
    except Exception:
        setup_logging()
        cors_origins = ["*"]

    app = FastAPI(
        title="SOTA 한국어 RAG API",
        description=(
            "하이브리드 검색(Dense + Sparse) + Cross-Encoder 리랭킹 + "
            "vLLM 기반 SOTA 한국어 RAG 시스템"
        ),
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # ─── CORS 미들웨어 ───
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ─── 요청 ID 미들웨어 ───
    @app.middleware("http")
    async def add_request_id(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        import structlog
        structlog.contextvars.bind_contextvars(request_id=request_id)

        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        structlog.contextvars.clear_contextvars()
        return response

    # ─── 요청 로깅 미들웨어 ───
    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        import time
        start = time.perf_counter()
        response = await call_next(request)
        duration_ms = (time.perf_counter() - start) * 1000
        logger.info(
            "http_request",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            duration_ms=round(duration_ms, 1),
        )
        return response

    # ─── 전역 예외 핸들러 ───
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.error("unhandled_exception", error=str(exc), path=request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": "내부 서버 오류가 발생했습니다."},
        )

    # ─── 라우터 등록 ───
    app.include_router(query_router)
    app.include_router(ingest_router)
    app.include_router(health_router)

    return app


def main() -> None:
    """uvicorn 직접 실행 엔트리포인트."""
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "sota_rag.api.app:create_app",
        factory=True,
        host=settings.api.host,
        port=settings.api.port,
        workers=settings.api.workers,
        log_config=None,  # structlog으로 대체
    )


if __name__ == "__main__":
    main()
