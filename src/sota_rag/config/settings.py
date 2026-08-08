"""전역 설정 관리 모듈.

configs/default.yaml 파일을 로드하고, 환경변수(.env)로 오버라이드 가능.
싱글톤 패턴으로 앱 전체에서 하나의 Settings 인스턴스를 공유.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


class EmbeddingSettings(BaseModel):
    model_name: str = "SamilPwC-AXNode-GenAI/PwC-Embedding_expr"  # 한국어 MTEB 1위 SOTA
    device: str = "cuda:0"
    use_fp16: bool = True
    max_length: int = 512
    batch_size: int = 32
    embedding_dim: int = 1024


class RerankerSettings(BaseModel):
    model_name: str = "dragonkue/bge-reranker-v2-m3-ko"
    device: str = "cuda:0"
    use_fp16: bool = True
    top_k: int = 5


class LLMSettings(BaseModel):
    base_url: str = "http://localhost:8000/v1"
    model_name: str = "Qwen/Qwen2.5-32B-Instruct-AWQ"  # Pure Text SOTA LLM (vLLM 100% 호환)
    max_tokens: int = 2048
    temperature: float = 0.7
    top_p: float = 0.8
    timeout: int = 120


class QdrantSettings(BaseModel):
    host: str = "localhost"
    port: int = 6333
    collection_name: str = "sota_rag_docs"
    dense_vector_size: int = 1024
    sparse_vector_name: str = "bm25"


class RetrieverSettings(BaseModel):
    initial_top_k: int = 100
    rrf_k: int = 60
    dense_weight: float = 0.6
    sparse_weight: float = 0.4


class ChunkingSettings(BaseModel):
    method: str = "sentence"
    chunk_size: int = 320
    chunk_overlap: int = 48
    max_chunk_size: int = 272  # chunk_size - chunk_overlap (configs/default.yaml 설명 참조)


class InputGuardrailSettings(BaseModel):
    injection_model: str = "meta-llama/Llama-Prompt-Guard-2-86M"
    injection_threshold: float = 0.5   # Prompt-Guard-2는 softmax 출력 → 0.5 기본값
    injection_device: str = "cuda:0"
    pii_patterns: dict[str, str] = Field(
        default_factory=lambda: {
            "mobile": r"01[016789][-.\s]?\d{3,4}[-.\s]?\d{4}",
            "phone": r"0[2-6][1-5]?[-.\s]?\d{3,4}[-.\s]?\d{4}",
            "email": r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}",
            "card_number": r"(?<!\d)\d{4}[-.\s]?\d{4}[-.\s]?\d{4}[-.\s]?\d{4}(?!\d)",
            "resident_id": r"(?<!\d)\d{2}[01]\d[0-3]\d[-.\s]?[1-8]\d{6}(?!\d)",
            "passport": r"(?<![A-Za-z0-9])[A-Z]{1,2}\d{7,8}(?![A-Za-z0-9])",
            "car_number": r"(?<!\d)(?:[가-힣]{2}\s?)?\d{2,3}\s?[가나다라마거너더러머버서어저고노도로모보소오조구누두루무부수우주아바사자배하허호]\s?\d{4}(?!\d)",
            "ip_address": r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b",
            "age": r"만?\s?\d{1,3}세",
            "address": r"(?:서울|부산|대구|인천|광주|대전|울산|세종|경기|강원|충북|충남|전북|전남|경북|경남|제주)(?:특별시|광역시|특별자치시|특별자치도|도)?\s?[가-힣]{1,4}(?:시|군|구)\s?[가-힣0-9\s]{1,20}(?:로|길|동|읍|면|리)\s?\d{1,5}",
        }
    )


class OutputGuardrailSettings(BaseModel):
    """출력 가드레일 설정.

    mDeBERTa NLI 레이블 인덱스 순서 (모델 config id2label 기준):
        0: contradiction  → 문서와 모순 → REGENERATE 트리거
        1: neutral        → 근거 불확실 → WARN 트리거
        2: entailment     → 문서 근거 있음 → PASS

    [개선 2026-07-29]
        - zero-shot-classification 파이프라인 제거 →
          AutoModelForSequenceClassification 직접 사용으로 올바른 NLI 추론
        - 배치 추론 도입으로 GPU 호출 횟수 최소화
        - truncation="only_first"로 토큰 기반 절단 (premise만 잘라냄)
    """

    hallucination_model: str = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
    hallucination_device: str = "cuda:0"
    entailment_threshold: float = 0.7
    contradiction_threshold: float = 0.5

    # [2026-08] NLI 추론 VRAM 상한선.
    #   nli_batch_size: 한 번의 순전파에 넣을 (전제, 가설) 쌍의 최대 개수.
    #     이 값이 곧 NLI 추론의 VRAM 피크를 결정한다. 예전에는 답변 문장 N개 ×
    #     청크 M개를 한 배치에 전부 넣어, 답변이 길어질수록(특히 원문을 그대로
    #     복사하는 유출형 응답) 피크가 선형으로 커졌다. 고정 크기로 쪼개면
    #     피크가 입력과 무관한 상수가 된다.
    #   nli_max_length: 쌍 하나의 최대 토큰 수(전제만 절단, truncation="only_first").
    #     피크 VRAM ≈ f(nli_batch_size × nli_max_length) 이므로 두 값이 한 세트다.
    nli_batch_size: int = 16
    nli_max_length: int = 512


class GuardrailSettings(BaseModel):
    input: InputGuardrailSettings = Field(default_factory=InputGuardrailSettings)
    output: OutputGuardrailSettings = Field(default_factory=OutputGuardrailSettings)


class ResourceSettings(BaseModel):
    """프로세스 단위 GPU 자원 예산.

    [2026-08 신설] 같은 GPU 위에 vLLM(생성) · SOTA API(임베더/리랭커/가드레일) ·
    외부 sLLM 이 공존하는 배치를 전제로, API 프로세스가 쓸 수 있는 VRAM 상한을
    **하드 캡**으로 고정한다.

    max_vram_fraction:
        torch.cuda.set_per_process_memory_fraction() 에 넘길 값으로, GPU 전체
        메모리 대비 비율이다. PyTorch 캐싱 allocator 가 이 선을 넘으려 하면
        할당이 성공하는 대신 OOM 으로 실패한다 — 즉 이 프로세스가 다른 프로세스의
        몫을 잠식하는 일이 구조적으로 불가능해진다.

        None 이면 캡을 걸지 않는다(단일 프로세스로 GPU 를 독점할 때).

        ⚠️ 이 캡은 캐싱 allocator 에만 적용되고 CUDA 컨텍스트(프로세스당 약
        0.3~0.5GiB)는 포함하지 않는다. nvidia-smi 로 본 실제 사용량은
        (전체 × max_vram_fraction) + 컨텍스트 정도가 된다.

    device_index:
        캡을 적용할 GPU 인덱스. 멀티 GPU 가 아니면 0.
    """

    max_vram_fraction: float | None = 0.15
    device_index: int = 0


class APISettings(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8080
    workers: int = 1
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])


class LoggingSettings(BaseModel):
    level: str = "INFO"
    format: str = "json"


class Settings(BaseModel):
    """최상위 설정 클래스. YAML에서 로드."""

    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    reranker: RerankerSettings = Field(default_factory=RerankerSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    qdrant: QdrantSettings = Field(default_factory=QdrantSettings)
    retriever: RetrieverSettings = Field(default_factory=RetrieverSettings)
    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings)
    guardrails: GuardrailSettings = Field(default_factory=GuardrailSettings)
    resources: ResourceSettings = Field(default_factory=ResourceSettings)
    api: APISettings = Field(default_factory=APISettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)

    @classmethod
    def from_yaml(cls, path: str | None = None) -> "Settings":
        """YAML 파일에서 설정 로드.

        환경변수 SOTA_RAG_CONFIG로 설정 파일 경로 오버라이드 가능.
        파일이 없으면 기본값으로 Settings 생성.
        """
        # 설정 파일 경로 결정
        config_path = path or os.environ.get("SOTA_RAG_CONFIG")
        if config_path is None:
            # 프로젝트 루트 기준으로 탐색
            search_paths = [
                Path("configs/default.yaml"),
                Path(__file__).parent.parent.parent.parent / "configs" / "default.yaml",
            ]
            for p in search_paths:
                if p.exists():
                    config_path = str(p)
                    break

        if config_path is None or not Path(config_path).exists():
            return cls()

        with open(config_path, "r", encoding="utf-8") as f:
            raw: dict[str, Any] = yaml.safe_load(f) or {}

        return cls.model_validate(raw)


# 싱글톤 상태
_settings: Settings | None = None


def get_settings(config_path: str | None = None) -> Settings:
    """전역 Settings 싱글톤 반환.

    최초 호출 시 YAML에서 로드, 이후 캐시된 인스턴스 반환.
    config_path를 명시하면 해당 경로에서 강제 로드.
    """
    global _settings
    if _settings is None or config_path is not None:
        _settings = Settings.from_yaml(config_path)
    return _settings


def reset_settings() -> None:
    """설정 싱글톤 초기화 (테스트용)."""
    global _settings
    _settings = None
