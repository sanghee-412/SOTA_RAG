"""문서 수집 API 라우터.

POST /api/v1/ingest       →  단일 파일 인덱싱
POST /api/v1/ingest/batch →  디렉토리 일괄 인덱싱
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException

from sota_rag.api.dependencies import get_document_indexer
from sota_rag.api.schemas import IngestDirectoryRequest, IngestRequest, IngestResponse
from sota_rag.ingestion.indexer import DocumentIndexer
from sota_rag.utils.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1", tags=["ingest"])


@router.post("/ingest", response_model=IngestResponse)
async def ingest_file(
    request: IngestRequest,
    indexer: DocumentIndexer = Depends(get_document_indexer),
) -> IngestResponse:
    """단일 파일 인덱싱 엔드포인트.

    Args:
        request.file_path: 인덱싱할 파일 경로
        request.overwrite: 기존 인덱스 덮어쓰기 여부
    """
    logger.info("ingest_file_received", file=request.file_path)

    try:
        if request.overwrite:
            result = await asyncio.to_thread(indexer.reindex_file, request.file_path)
        else:
            result = await asyncio.to_thread(indexer.index_file, request.file_path)
    except Exception as e:
        logger.error("ingest_file_error", file=request.file_path, error=str(e))
        raise HTTPException(status_code=500, detail=f"인덱싱 중 오류: {str(e)}")

    return IngestResponse(
        file_path=result.file_path,
        num_chunks=result.num_chunks,
        success=result.success,
        error=result.error,
        duration_ms=result.duration_ms,
    )


@router.post("/ingest/batch", response_model=list[IngestResponse])
async def ingest_directory(
    request: IngestDirectoryRequest,
    indexer: DocumentIndexer = Depends(get_document_indexer),
) -> list[IngestResponse]:
    """디렉토리 일괄 인덱싱 엔드포인트.

    Args:
        request.directory_path: 인덱싱할 디렉토리 경로
        request.pattern: 파일 glob 패턴 (기본: "**/*")
        request.overwrite: 기존 인덱스 덮어쓰기 여부
    """
    logger.info("ingest_batch_received", directory=request.directory_path)

    try:
        results = await asyncio.to_thread(
            indexer.index_directory,
            request.directory_path,
            request.pattern,
            request.overwrite,
        )
    except Exception as e:
        logger.error("ingest_batch_error", directory=request.directory_path, error=str(e))
        raise HTTPException(status_code=500, detail=f"일괄 인덱싱 중 오류: {str(e)}")

    return [
        IngestResponse(
            file_path=r.file_path,
            num_chunks=r.num_chunks,
            success=r.success,
            error=r.error,
            duration_ms=r.duration_ms,
        )
        for r in results
    ]
