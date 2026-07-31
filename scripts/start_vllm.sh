#!/bin/bash
# vLLM 서버 시작 (NVIDIA A40 VRAM 예산 최적화)
#
# 모델: Qwen/Qwen2.5-32B-Instruct-AWQ
#   - 4-bit AWQ 양자화, 실제 가중치 파일 크기 19.33 GB (= 18.0 GiB)
#   - 32K 컨텍스트 윈도우
#   - A40은 nameplate 48GB이나 CUDA 예약분 제외 시 nvidia-smi 기준 총량은
#     ~44.4 GiB로 보고됨. gpu-memory-utilization 0.80 → 44.4 GiB × 0.80 ≈ 35.5 GiB를
#     vLLM이 단일 프로세스로 예약 (가중치 18.0 GiB + KV 캐시/활성화 버퍼 ~17.5 GiB).
#     나머지 ~8.9 GiB는 별도 프로세스(FastAPI: 임베더+리랭커+가드레일, 실측 합계
#     ~3.1 GiB)용으로 남음. 기동 직후 scripts/monitor_vram.py로 실측 확인 권장.
#
# kv-cache-dtype 관련: fp8_e5m2는 Ampere(SM 8.6)에서 지원되는 유일한 FP8 KV 캐시
# 타입이지만, vLLM V1의 기본 FlashAttention(FA2) 백엔드는 FP8 KV 캐시를 지원하지
# 않습니다(FA3/FlashInfer 전용, FA3는 Hopper 이상이라 A40에서 사용 불가). 굳이
# 필요하지도 않은데, Qwen2.5-32B는 GQA(KV heads=8)라 fp16 KV 캐시만으로도
# 토큰당 ~0.25MB로 32K 컨텍스트를 충분히 담으므로 기본값(fp16)을 사용합니다.
#
# 참고: vLLM 0.11+ 는 V0 엔진이 완전히 제거되고 V1이 기본/유일 엔진이므로
#       VLLM_USE_V1=0 강제 설정은 더 이상 사용하지 않음 (구버전 워크어라운드였음).
#
# 사용법:
#   bash scripts/start_vllm.sh
#   # 포트 변경:
#   VLLM_PORT=9000 bash scripts/start_vllm.sh
#   # VRAM 부족 시 이용률 조정:
#   VLLM_GPU_UTIL=0.70 bash scripts/start_vllm.sh

set -euo pipefail

# pip/uv로 설치된 nvidia-*-cu13 wheel들은 libcudart.so.13 등을 site-packages 밑에
# 담고 있지만 시스템 동적 링커 검색 경로에는 없어, vLLM의 CUDA 확장 모듈이
# "libcudart.so.13: cannot open shared object file" 로 임포트 실패하는 경우가 있다.
# 해당 wheel들이 설치한 lib/ 디렉터리를 전부 찾아 LD_LIBRARY_PATH에 추가해 우회한다.
NVIDIA_LIB_DIRS="$(python3 -c "
import glob, os, site
paths = set()
for base in site.getsitepackages():
    for so in glob.glob(os.path.join(base, 'nvidia', '*', 'lib', '*.so*')):
        paths.add(os.path.dirname(so))
print(':'.join(sorted(paths)))
" 2>/dev/null || true)"
if [ -n "$NVIDIA_LIB_DIRS" ]; then
    export LD_LIBRARY_PATH="${NVIDIA_LIB_DIRS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

VLLM_PORT="${VLLM_PORT:-8000}"
MODEL="${VLLM_MODEL:-Qwen/Qwen2.5-32B-Instruct-AWQ}"
GPU_UTIL="${VLLM_GPU_UTIL:-0.80}"
MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-32768}"

echo "=== vLLM 서버 시작 ==="
echo "모델: $MODEL"
echo "포트: $VLLM_PORT"
echo "GPU 메모리 이용률: $GPU_UTIL (A40 실사용 ~44.4GB × $GPU_UTIL)"
echo "최대 컨텍스트 길이: $MAX_MODEL_LEN"
echo "========================"

python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" \
    --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization "$GPU_UTIL" \
    --trust-remote-code \
    --enforce-eager \
    --port "$VLLM_PORT" \
    --host 0.0.0.0 \
    --served-model-name "$MODEL"
