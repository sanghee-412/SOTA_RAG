"""Qdrant 컬렉션 초기화 스크립트.

Dense(1024차원, Cosine) + Sparse(BM25) 듀얼 벡터 컬렉션 생성.
Payload 인덱스 설정 (source_file, section_title).

사용법:
    python scripts/create_collection.py
    python scripts/create_collection.py --reset  # 기존 컬렉션 삭제 후 재생성
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# src 디렉토리를 Python 경로에 추가하여 로컬 패키지(sota_rag)를 우선적으로 찾도록 설정
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Qdrant 컬렉션 초기화")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="기존 컬렉션 삭제 후 재생성",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="설정 파일 경로 (기본: configs/default.yaml)",
    )
    args = parser.parse_args()

    # 설정 로드
    try:
        from sota_rag.config.settings import get_settings
        settings = get_settings(args.config)
    except Exception as e:
        print(f"[ERROR] 설정 로드 실패: {e}", file=sys.stderr)
        sys.exit(1)

    # Qdrant 연결
    try:
        from qdrant_client import QdrantClient
        client = QdrantClient(host=settings.qdrant.host, port=settings.qdrant.port)
        print(f"[OK] Qdrant 연결: {settings.qdrant.host}:{settings.qdrant.port}")
    except Exception as e:
        print(f"[ERROR] Qdrant 연결 실패: {e}", file=sys.stderr)
        sys.exit(1)

    collection_name = settings.qdrant.collection_name

    # 기존 컬렉션 삭제 (--reset)
    if args.reset:
        existing = [c.name for c in client.get_collections().collections]
        if collection_name in existing:
            client.delete_collection(collection_name)
            print(f"[OK] 기존 컬렉션 삭제: {collection_name}")

    # 컬렉션 생성
    try:
        from sota_rag.retriever.vectorstore import QdrantVectorStore
        vectorstore = QdrantVectorStore(settings.qdrant)
        vectorstore.create_collection(collection_name)

        # 상태 확인
        info = vectorstore.get_collection_info(collection_name)
        print(f"[OK] 컬렉션 생성 완료:")
        print(f"     이름: {info.name}")
        print(f"     Dense 벡터: {settings.qdrant.dense_vector_size}차원 (Cosine)")
        print(f"     Sparse 벡터: {settings.qdrant.sparse_vector_name}")
        print(f"     상태: {info.status}")
    except Exception as e:
        import traceback
        print(f"[ERROR] 컬렉션 생성 실패: {e}", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
