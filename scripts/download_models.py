"""모든 모델 사전 다운로드 스크립트.

에어갭(오프라인) 환경 대비:
1. SamilPwC-AXNode-GenAI/PwC-Embedding_expr
2. dragonkue/bge-reranker-v2-m3-ko
3. meta-llama/Llama-Prompt-Guard-2-86M
4. MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7
5. Qwen/Qwen2.5-32B-Instruct-AWQ  (AWQ 4-bit 모델 ~18.5GB, 시간 소요)

HuggingFace Hub에서 로컬 캐시로 다운로드.

사용법:
    python scripts/download_models.py
    python scripts/download_models.py --skip-llm  # LLM 제외 (테스트 환경)
"""

from __future__ import annotations

import argparse
import sys

_MODELS = [
    {
        "name": "SamilPwC-AXNode-GenAI/PwC-Embedding_expr",
        "description": "Dense 임베딩 모델 (~1.0 GB)",
        "is_llm": False,
    },
    {
        "name": "dragonkue/bge-reranker-v2-m3-ko",
        "description": "Cross-Encoder 리랭커 (~1.1 GB)",
        "is_llm": False,
    },
    {
        "name": "meta-llama/Llama-Prompt-Guard-2-86M",
        "description": "프롬프트 인젝션 탐지기 (~0.5 GB)",
        "is_llm": False,
    },
    {
        "name": "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
        "description": "할루시네이션 탐지기 (~0.7 GB)",
        "is_llm": False,
    },
    {
        "name": "Qwen/Qwen2.5-32B-Instruct-AWQ",
        "description": "LLM 생성 모델 (AWQ 4-bit, ~18.5 GB)",
        "is_llm": True,
    },
]


def download_model(model_name: str, description: str) -> bool:
    """단일 모델 다운로드.

    Args:
        model_name: HuggingFace 모델 ID
        description: 모델 설명

    Returns:
        성공 여부
    """
    print(f"\n[INFO] 다운로드 중: {model_name}")
    print(f"       {description}")

    try:
        from huggingface_hub import snapshot_download

        local_dir = snapshot_download(
            repo_id=model_name,
            local_dir=None,  # 기본 캐시 디렉토리 사용
            # 불필요 파일 제외: 이 프로젝트의 모든 모델은 safetensors를 제공하므로
            # 중복되는 .bin(pytorch_model.bin)·.onnx·.pth는 받지 않아도 됨
            # (예: mDeBERTa NLI 저장소는 safetensors 외에 .bin + onnx 2종을 함께
            # 배포해 불필요하게 ~2.8GB가 추가로 소모됨)
            ignore_patterns=["*.msgpack", "flax_model*", "tf_model*", "*.onnx", "*.bin", "*.pth"],
        )
        print(f"[OK] 다운로드 완료: {local_dir}")
        return True
    except Exception as e:
        print(f"[ERROR] 다운로드 실패: {e}", file=sys.stderr)
        return False


def main() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    parser = argparse.ArgumentParser(description="SOTA RAG 모델 사전 다운로드")
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="LLM 모델(Qwen2.5-32B-Instruct-AWQ) 다운로드 건너뜀",
    )
    args = parser.parse_args()

    print("=== SOTA RAG 모델 다운로드 ===")
    print("참고: HuggingFace 캐시 위치를 변경하려면 HF_HOME 환경변수 설정\n")

    results = []
    for model_info in _MODELS:
        if args.skip_llm and model_info["is_llm"]:
            print(f"\n[SKIP] {model_info['name']} (--skip-llm 옵션)")
            continue

        success = download_model(model_info["name"], model_info["description"])
        results.append((model_info["name"], success))

    print("\n\n=== 다운로드 결과 ===")
    for name, success in results:
        status = "✅ 성공" if success else "❌ 실패"
        print(f"  {status}: {name}")

    failed = [name for name, success in results if not success]
    if failed:
        print(f"\n⚠️  {len(failed)}개 모델 다운로드 실패. 네트워크 연결을 확인하세요.")
        sys.exit(1)
    else:
        print("\n✅ 모든 모델 다운로드 완료!")


if __name__ == "__main__":
    main()
