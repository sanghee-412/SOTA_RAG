# SOTA 한국어 RAG 시스템

하이브리드 검색(Dense + Sparse) + Cross-Encoder 리랭킹 + vLLM 기반 SOTA 한국어 RAG 시스템.

## 아키텍처

```
사용자 질의
    │
    ▼
입력 가드레일 (PII 마스킹 + 프롬프트 인젝션 탐지)
    │
    ▼
하이브리드 검색 (PwC-Embedding_expr Dense + BM25-Kiwi Sparse → RRF 퓨전)
    │
    ▼
Cross-Encoder 리랭킹 (bge-reranker-v2-m3-ko)
    │
    ▼
프롬프트 구성 (시스템 프롬프트 + 컨텍스트 + 질문)
    │
    ▼
LLM 생성 (Qwen2.5-32B-Instruct-AWQ via vLLM)
    │
    ▼
출력 가드레일 (할루시네이션 탐지 + PII 필터 + 인용 검증)
    │
    ▼
최종 응답
```

## 모델 목록

| 모델 | 용도 | VRAM |
|------|------|------|
| SamilPwC-AXNode-GenAI/PwC-Embedding_expr | Dense 임베딩 | ~1.0 GB |
| dragonkue/bge-reranker-v2-m3-ko | Cross-Encoder 리랭킹 | ~1.1 GB |
| Qwen/Qwen2.5-32B-Instruct-AWQ | LLM 생성 (vLLM) | ~18.5 GB |
| meta-llama/Llama-Prompt-Guard-2-86M | 인젝션 탐지 | ~0.5 GB |
| MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 | 할루시네이션 탐지 | ~0.7 GB |

## 빠른 시작

### 1. 의존성 설치

```bash
pip install -e ".[dev]"
```

> **RunPod 등 사전 빌드된 PyTorch 이미지 사용 시 주의**: 템플릿이 광고하는 PyTorch/CUDA 버전이 실제로는
> 다르게 설치되어 있는 경우가 있습니다(예: cu128 휠 부재로 조용히 cu124로 폴백되는 사례 보고됨).
> 아래 명령으로 실제 설치된 버전을 먼저 확인하세요:
> ```bash
> python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
> ```

### 2. 모델 다운로드

```bash
python scripts/download_models.py
```

### 3. Qdrant 실행

**RunPod 등 Pod 컨테이너 환경 (권장):** Pod 자체가 이미 컨테이너라 내부에서
Docker 데몬을 띄울 수 없습니다(Docker-in-Docker 미지원). 바이너리를 직접 실행하세요.

```bash
mkdir -p /root/qdrant && cd /root/qdrant
curl -L https://github.com/qdrant/qdrant/releases/latest/download/qdrant-x86_64-unknown-linux-gnu.tar.gz | tar xz
./qdrant &
```

기본적으로 6333(HTTP/gRPC) 포트에서 실행되며, `configs/default.yaml`의
`qdrant.host: localhost` / `qdrant.port: 6333` 설정과 그대로 호환됩니다.

**Docker Desktop 등 Docker-in-Docker 제약이 없는 로컬 환경:**

```bash
docker run -d -p 6333:6333 qdrant/qdrant
```

### 4. Qdrant 컬렉션 초기화

```bash
python scripts/create_collection.py
```

### 5. vLLM 서버 시작 (GPU 환경)

vLLM은 `pip install -e ".[dev]"`에 포함되지 않으므로 별도 설치가 필요합니다. vLLM은 CUDA 커널을 특정
PyTorch/CUDA 버전에 맞춰 컴파일하므로, 1단계에서 확인한 버전과 다른 빌드를 설치하면 기존 PyTorch가
호환되지 않는 버전으로 교체되며 깨질 수 있습니다. 설치된 torch를 그대로 활용하려면 `uv` 사용을 권장:

```bash
# uv 사용 시 (설치된 torch/CUDA를 자동 감지하여 맞는 빌드 선택)
uv pip install vllm --torch-backend=auto

# 또는 일반 pip (vLLM이 지정하는 torch로 자동 정렬됨 — 재설치가 발생할 수 있음)
pip install vllm
```

> A40은 Ampere(SM 8.6) 아키텍처로, `scripts/start_vllm.sh`가 사용하는 `--kv-cache-dtype fp8_e5m2`
> 옵션은 Ampere에서 지원되는 유일한 FP8 KV 캐시 타입입니다. 범용 `fp8` 옵션(기본값 fp8_e4m3)은
> Ampere에서 오류가 발생하므로 사용하지 마세요. 또한 vLLM 0.11+ 부터는 V0 엔진이 완전히 제거되어
> V1 엔진만 지원하므로, 구버전 가이드에 나오는 `VLLM_USE_V1=0` 설정은 더 이상 필요하지 않습니다.

```bash
# Linux/WSL (RunPod 등 실제 배포 환경)
bash scripts/start_vllm.sh

# Windows PowerShell (로컬 개발/테스트용)
.\scripts\start_vllm.ps1
```

### 6. API 서버 시작

```bash
uvicorn sota_rag.api.app:create_app --factory --host 0.0.0.0 --port 8080
```

### 7. 문서 인덱싱

```bash
curl -X POST http://localhost:8080/api/v1/ingest/batch \
  -H "Content-Type: application/json" \
  -d '{"directory_path": "/path/to/documents"}'
```

### 8. 질의

```bash
curl -X POST http://localhost:8080/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "문서에서 알고 싶은 내용"}'
```

## 환경 설정

`.env.example`을 복사하여 `.env` 파일 생성:

```bash
cp .env.example .env
```

설정 파일: `configs/default.yaml`

## 테스트

```bash
# 단위 테스트 (GPU 불필요)
pytest tests/unit/ -v --cov=src/sota_rag

# 통합 테스트 (Qdrant + GPU 필요)
pytest tests/integration/ -v

# E2E 테스트 (전체 스택 필요)
pytest tests/e2e/ -v
```

## 프로젝트 구조

```
c:\SOTA_RAG\
├── pyproject.toml
├── configs/
│   └── default.yaml
├── scripts/
│   ├── start_vllm.sh / start_vllm.ps1
│   ├── download_models.py
│   ├── create_collection.py
│   └── monitor_vram.py
└── src/sota_rag/
    ├── config/          # 설정 관리
    ├── models/          # 모델 로드·관리
    ├── retriever/       # 검색 시스템
    ├── guardrails/      # 가드레일
    ├── pipeline/        # RAG 파이프라인
    ├── ingestion/       # 문서 수집·인덱싱
    ├── api/             # FastAPI REST API
    └── utils/           # 공통 유틸리티
```
