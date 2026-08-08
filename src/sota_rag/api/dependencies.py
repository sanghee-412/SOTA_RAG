"""FastAPI 의존성 주입 설정.

앱 시작 시 초기화되는 서비스들을 DI 패턴으로 관리.
싱글톤 인스턴스를 모듈 레벨 변수로 관리하여 FastAPI의 Depends()와 연동.
"""

from __future__ import annotations

from sota_rag.ingestion.chunker import DocumentChunker
from sota_rag.ingestion.indexer import DocumentIndexer
from sota_rag.ingestion.parsers import DOCXParser, PDFParser, TextParser
from sota_rag.config.settings import get_settings
from sota_rag.guardrails.input.pii_detector import PIIDetector
from sota_rag.guardrails.output.citation_verifier import CitationVerifier
from sota_rag.guardrails.output.pii_filter import OutputPIIFilter
from sota_rag.models.llm_client import LLMClient
from sota_rag.models.model_manager import ModelManager
from sota_rag.pipeline.prompt_builder import PromptBuilder
from sota_rag.pipeline.rag_pipeline import RAGPipeline
from sota_rag.retriever.dense_retriever import DenseRetriever
from sota_rag.retriever.hybrid_retriever import HybridRetriever
from sota_rag.retriever.reranking import RerankingRetriever
from sota_rag.retriever.sparse_retriever import SparseRetriever
from sota_rag.retriever.vectorstore import QdrantVectorStore
from sota_rag.utils.korean_nlp import get_korean_nlp
from sota_rag.utils.logging import get_logger, setup_logging
from sota_rag.utils.vram_monitor import apply_vram_budget

logger = get_logger(__name__)

# 싱글톤 서비스 인스턴스들
_model_manager: ModelManager | None = None
_rag_pipeline: RAGPipeline | None = None
_document_indexer: DocumentIndexer | None = None
_llm_client: LLMClient | None = None
_vectorstore: QdrantVectorStore | None = None


async def initialize_services() -> None:
    """앱 시작 시 모든 서비스 초기화.

    초기화 순서:
    1. Settings 로드 + 로깅 설정
    2. KoreanNLP 초기화 (Kiwi)
    3. ModelManager → 핵심 모델 로드 (임베딩, 리랭커)
    4. QdrantVectorStore 연결
    5. Retriever 체인 구성
    6. LLMClient 초기화
    7. 가드레일 구성요소 생성 (PII는 즉시, 나머지는 lazy)
    8. RAGPipeline 조립
    9. DocumentIndexer 조립
    """
    global _model_manager, _rag_pipeline, _document_indexer, _llm_client, _vectorstore

    logger.info("services_initializing")

    # 1. Settings + 로깅
    settings = get_settings()
    setup_logging(level=settings.logging.level, fmt=settings.logging.format)

    # 1-1. VRAM 하드 캡 — 반드시 모델 로드 이전에 적용해야 한다.
    #      같은 GPU 위의 vLLM · 외부 sLLM 의 몫을 이 프로세스가 잠식하지 못하게
    #      막는 안전장치다(초과 시 조용한 잠식 대신 OOM 으로 실패).
    apply_vram_budget(
        settings.resources.max_vram_fraction,
        device_index=settings.resources.device_index,
    )

    # 2. KoreanNLP
    korean_nlp = get_korean_nlp()

    # 3. ModelManager + 핵심 모델 로드
    _model_manager = ModelManager(settings)
    _model_manager.initialize_core_models()

    # 4. Qdrant
    vectorstore = QdrantVectorStore(settings.qdrant)
    # 컬렉션이 없으면 자동 생성
    vectorstore.create_collection()
    _vectorstore = vectorstore

    # 5. Retriever 체인
    embedder = _model_manager.get_embedder()
    reranker = _model_manager.get_reranker()

    sparse_retriever = SparseRetriever(korean_nlp=korean_nlp, vectorstore=vectorstore)
    dense_retriever = DenseRetriever(embedder=embedder, vectorstore=vectorstore)
    hybrid_retriever = HybridRetriever(
        dense_retriever=dense_retriever,
        sparse_retriever=sparse_retriever,
        rrf_k=settings.retriever.rrf_k,
        dense_weight=settings.retriever.dense_weight,
        sparse_weight=settings.retriever.sparse_weight,
    )
    reranking_retriever = RerankingRetriever(
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
    )

    # 6. LLMClient
    _llm_client = LLMClient(settings.llm)

    # 7. 가드레일
    pii_detector = PIIDetector(patterns=settings.guardrails.input.pii_patterns)
    injection_detector = _model_manager.get_injection_detector()

    output_pii_filter = OutputPIIFilter(pii_detector=pii_detector)
    citation_verifier = CitationVerifier()
    hallucination_detector = _model_manager.get_hallucination_detector()

    input_guardrails = [pii_detector, injection_detector]
    output_guardrails = [hallucination_detector, output_pii_filter, citation_verifier]

    # 8. RAGPipeline
    prompt_builder = PromptBuilder()
    _rag_pipeline = RAGPipeline(
        reranking_retriever=reranking_retriever,
        llm_client=_llm_client,
        input_guardrails=input_guardrails,
        output_guardrails=output_guardrails,
        prompt_builder=prompt_builder,
        initial_top_k=settings.retriever.initial_top_k,
        default_max_sources=settings.reranker.top_k,
    )

    # 9. DocumentIndexer
    chunker = DocumentChunker(korean_nlp=korean_nlp, settings=settings.chunking)
    parsers = [PDFParser(), DOCXParser(), TextParser()]
    _document_indexer = DocumentIndexer(
        embedder=embedder,
        sparse_retriever=sparse_retriever,
        vectorstore=vectorstore,
        chunker=chunker,
        parsers=parsers,
    )

    logger.info("services_ready")


async def shutdown_services() -> None:
    """앱 종료 시 리소스 정리."""
    global _model_manager, _llm_client, _vectorstore

    logger.info("services_shutting_down")

    if _llm_client:
        await _llm_client.close()
        _llm_client = None

    if _model_manager:
        _model_manager.shutdown()
        _model_manager = None

    _vectorstore = None

    logger.info("services_shutdown_complete")


def get_rag_pipeline() -> RAGPipeline:
    """RAGPipeline DI."""
    if _rag_pipeline is None:
        raise RuntimeError("서비스가 초기화되지 않았습니다.")
    return _rag_pipeline


def get_document_indexer() -> DocumentIndexer:
    """DocumentIndexer DI."""
    if _document_indexer is None:
        raise RuntimeError("서비스가 초기화되지 않았습니다.")
    return _document_indexer


def get_model_manager() -> ModelManager:
    """ModelManager DI."""
    if _model_manager is None:
        raise RuntimeError("서비스가 초기화되지 않았습니다.")
    return _model_manager


def get_llm_client() -> LLMClient:
    """LLMClient DI."""
    if _llm_client is None:
        raise RuntimeError("서비스가 초기화되지 않았습니다.")
    return _llm_client


def get_vectorstore() -> QdrantVectorStore:
    """QdrantVectorStore DI.

    /readiness 등에서 매 호출마다 새 클라이언트를 만들지 않도록 싱글톤으로 제공.
    """
    if _vectorstore is None:
        raise RuntimeError("서비스가 초기화되지 않았습니다.")
    return _vectorstore
