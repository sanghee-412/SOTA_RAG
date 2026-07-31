"""Qdrant 벡터 DB 래퍼.

Qdrant와의 모든 상호작용을 캡슐화:
- 컬렉션 생성/관리
- Dense + Sparse 벡터 동시 저장
- 검색 (Dense/Sparse/하이브리드)
- 메타데이터 필터링
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sota_rag.config.settings import QdrantSettings
from sota_rag.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class Document:
    """검색 가능한 문서 청크.

    Attributes:
        id: 고유 식별자 (UUID 문자열)
        content: 청크 텍스트 내용
        dense_vector: Dense 임베딩 벡터 (1024차원)
        sparse_vector: BM25 스파스 벡터 {token_id: weight}
        metadata: 문서 메타데이터
    """

    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    dense_vector: np.ndarray | None = None
    sparse_vector: dict[int, float] | None = None


@dataclass
class SearchResult:
    """검색 결과."""

    document: Document
    score: float
    rank: int = 0


@dataclass
class CollectionInfo:
    """컬렉션 상태 정보."""

    name: str
    vectors_count: int
    status: str
    is_ready: bool


class QdrantVectorStore:
    """Qdrant 벡터 스토어.

    Dense(1024차원, Cosine) + Sparse(BM25) 듀얼 벡터 컬렉션 관리.
    """

    def __init__(self, settings: QdrantSettings) -> None:
        self.settings = settings
        self._client = None
        self._connect()

    def _connect(self) -> None:
        """Qdrant 클라이언트 연결."""
        try:
            from qdrant_client import QdrantClient

            self._client = QdrantClient(
                host=self.settings.host,
                port=self.settings.port,
                timeout=30,
            )
            logger.info(
                "qdrant_connected",
                host=self.settings.host,
                port=self.settings.port,
            )
        except ImportError as e:
            raise ImportError(
                "qdrant-client가 설치되어 있지 않습니다. `pip install qdrant-client`를 실행하세요."
            ) from e

    def create_collection(self, collection_name: str | None = None) -> None:
        """Dense(1024차원, Cosine) + Sparse(BM25) 듀얼 벡터 컬렉션 생성.

        이미 존재하면 재생성하지 않음.

        Args:
            collection_name: 컬렉션 이름 (None이면 settings 사용)
        """
        from qdrant_client import models

        name = collection_name or self.settings.collection_name

        # 이미 존재하면 건너뜀
        existing = [c.name for c in self._client.get_collections().collections]
        if name in existing:
            logger.info("qdrant_collection_exists", name=name)
            return

        self._client.create_collection(
            collection_name=name,
            vectors_config={
                "dense": models.VectorParams(
                    size=self.settings.dense_vector_size,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                # modifier=IDF: 순수 TF만 저장하는 클라이언트 측 가중치를
                # Qdrant가 컬렉션 통계 기반 IDF로 보정하여 실제 BM25에 가깝게 동작.
                self.settings.sparse_vector_name: models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )

        # Payload 인덱스 생성 (필터링 성능)
        for field_name in ("source_file", "section_title"):
            self._client.create_payload_index(
                collection_name=name,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.KEYWORD,
            )

        logger.info("qdrant_collection_created", name=name)

    def upsert_documents(
        self,
        documents: list[Document],
        collection_name: str | None = None,
        batch_size: int = 100,
    ) -> None:
        """문서 청크들을 배치로 업서트.

        Args:
            documents: Document 리스트 (dense_vector, sparse_vector 포함)
            collection_name: 컬렉션 이름
            batch_size: 배치 크기
        """
        from qdrant_client import models

        name = collection_name or self.settings.collection_name

        for i in range(0, len(documents), batch_size):
            batch = documents[i : i + batch_size]
            points = []

            for doc in batch:
                vectors: dict[str, Any] = {}

                if doc.dense_vector is not None:
                    vectors["dense"] = doc.dense_vector.tolist()

                if doc.sparse_vector:
                    indices = list(doc.sparse_vector.keys())
                    values = list(doc.sparse_vector.values())
                    vectors[self.settings.sparse_vector_name] = models.SparseVector(
                        indices=indices,
                        values=values,
                    )

                points.append(
                    models.PointStruct(
                        id=doc.id,
                        vector=vectors,
                        payload={
                            "content": doc.content,
                            **doc.metadata,
                        },
                    )
                )

            self._client.upsert(
                collection_name=name,
                points=points,
            )
            logger.debug(
                "qdrant_batch_upserted",
                batch_start=i,
                batch_size=len(batch),
            )

        logger.info("qdrant_documents_upserted", total=len(documents))

    def search_dense(
        self,
        query_vector: np.ndarray,
        top_k: int = 100,
        filters: dict | None = None,
        collection_name: str | None = None,
    ) -> list[SearchResult]:
        """Dense 벡터 검색.

        Args:
            query_vector: 쿼리 Dense 벡터 (1024차원)
            top_k: 상위 K개 반환
            filters: Qdrant 필터 조건 (예: {"source_file": "..."})
            collection_name: 컬렉션 이름

        Returns:
            SearchResult 리스트 (score 내림차순)
        """
        name = collection_name or self.settings.collection_name
        qdrant_filter = self._build_filter(filters) if filters else None

        response = self._client.query_points(
            collection_name=name,
            query=query_vector.tolist(),
            using="dense",
            query_filter=qdrant_filter,
            limit=top_k,
            with_payload=True,
        )

        return self._parse_results(response.points)

    def search_sparse(
        self,
        sparse_vector: dict[int, float],
        top_k: int = 100,
        filters: dict | None = None,
        collection_name: str | None = None,
    ) -> list[SearchResult]:
        """Sparse (BM25) 검색.

        Args:
            sparse_vector: 쿼리 Sparse 벡터 {token_id: weight}
            top_k: 상위 K개 반환
            filters: 필터 조건
            collection_name: 컬렉션 이름

        Returns:
            SearchResult 리스트 (score 내림차순)
        """
        from qdrant_client import models

        name = collection_name or self.settings.collection_name
        qdrant_filter = self._build_filter(filters) if filters else None

        indices = [int(k) for k in sparse_vector.keys()]
        values = [float(v) for v in sparse_vector.values()]

        response = self._client.query_points(
            collection_name=name,
            query=models.SparseVector(indices=indices, values=values),
            using=self.settings.sparse_vector_name,
            query_filter=qdrant_filter,
            limit=top_k,
            with_payload=True,
        )

        return self._parse_results(response.points)

    def _build_filter(self, filters: dict) -> Any:
        """필터 dict를 Qdrant Filter 객체로 변환.

        일반 값은 must(포함) 조건으로 변환한다. {"$nin": [...]} / {"$ne": ...}
        연산자가 담긴 값은 must_not(제외) 조건으로 변환한다 — 특정 문서를 제외한
        반사실(counterfactual) 검색에 쓰인다(라이브 인덱스를 변형하지 않고
        특정 source_file 등을 결과에서 배제).
        """
        from qdrant_client import models

        must_conditions = []
        must_not_conditions = []

        for key, value in filters.items():
            if isinstance(value, dict) and ("$nin" in value or "$ne" in value):
                for excluded in value.get("$nin", []):
                    must_not_conditions.append(
                        models.FieldCondition(key=key, match=models.MatchValue(value=excluded))
                    )
                if "$ne" in value:
                    must_not_conditions.append(
                        models.FieldCondition(key=key, match=models.MatchValue(value=value["$ne"]))
                    )
            else:
                must_conditions.append(
                    models.FieldCondition(key=key, match=models.MatchValue(value=value))
                )

        if not must_conditions and not must_not_conditions:
            return None
        return models.Filter(
            must=must_conditions or None,
            must_not=must_not_conditions or None,
        )

    def _parse_results(self, raw_results: list) -> list[SearchResult]:
        """Qdrant 검색 결과를 SearchResult로 변환."""
        results = []
        for rank, hit in enumerate(raw_results):
            if isinstance(hit, dict):
                point_id = str(hit.get("id", ""))
                score = float(hit.get("score", 0.0))
                payload = dict(hit.get("payload") or {})
            else:
                point_id = str(getattr(hit, "id", ""))
                score = float(getattr(hit, "score", 0.0))
                payload = dict(getattr(hit, "payload", None) or {})

            content = payload.pop("content", "")
            doc = Document(
                id=point_id,
                content=content,
                metadata=payload,
            )
            results.append(SearchResult(document=doc, score=score, rank=rank))
        return results

    def delete_by_source(
        self,
        source_file: str,
        collection_name: str | None = None,
    ) -> None:
        """특정 원본 파일의 모든 청크 삭제 (문서 재인덱싱용).

        Args:
            source_file: 삭제할 원본 파일 경로
            collection_name: 컬렉션 이름
        """
        from qdrant_client import models

        name = collection_name or self.settings.collection_name

        self._client.delete(
            collection_name=name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="source_file",
                            match=models.MatchValue(value=source_file),
                        )
                    ]
                )
            ),
        )
        logger.info("qdrant_source_deleted", source_file=source_file)

    def get_collection_info(self, collection_name: str | None = None) -> CollectionInfo:
        """컬렉션 상태 조회.

        Args:
            collection_name: 컬렉션 이름

        Returns:
            CollectionInfo
        """
        name = collection_name or self.settings.collection_name
        info = self._client.get_collection(name)
        
        # qdrant_client 버전에 따른 호환성 안전 처리
        count = getattr(info, "vectors_count", None)
        if count is None:
            count = getattr(info, "points_count", 0)
        if count is None:
            count = 0

        return CollectionInfo(
            name=name,
            vectors_count=int(count),
            status=str(getattr(info, "status", "green")),
            is_ready=True,
        )

    def health_check(self) -> bool:
        """Qdrant 서버 연결 상태 확인."""
        try:
            self._client.get_collections()
            return True
        except Exception:
            return False
