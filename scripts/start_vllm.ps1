# vLLM 서버 시작 (Windows PowerShell — 로컬 개발/테스트용)
# scripts/start_vllm.sh와 동일 설정 (기본값 근거는 그 파일 상단 주석 참조).
# 로컬 GPU의 VRAM 용량이 A40과 다르면 $env:VLLM_GPU_UTIL로 조정하세요.
#
# 사용법:
#   .\scripts\start_vllm.ps1
#   # 포트 변경:
#   $env:VLLM_PORT = "9000"; .\scripts\start_vllm.ps1

if ($env:VLLM_PORT) { $VllmPort = $env:VLLM_PORT } else { $VllmPort = "8000" }
if ($env:VLLM_MODEL) { $Model = $env:VLLM_MODEL } else { $Model = "Qwen/Qwen2.5-32B-Instruct-AWQ" }
if ($env:VLLM_GPU_UTIL) { $GpuUtil = $env:VLLM_GPU_UTIL } else { $GpuUtil = "0.80" }
if ($env:VLLM_MAX_MODEL_LEN) { $MaxModelLen = $env:VLLM_MAX_MODEL_LEN } else { $MaxModelLen = "32768" }

Write-Host "=== vLLM 서버 시작 ===" -ForegroundColor Cyan
Write-Host "모델: $Model"
Write-Host "포트: $VllmPort"
Write-Host "GPU 메모리 이용률: $GpuUtil"
Write-Host "최대 컨텍스트 길이: $MaxModelLen"
Write-Host "========================" -ForegroundColor Cyan

python -m vllm.entrypoints.openai.api_server `
    --model $Model `
    --max-model-len $MaxModelLen `
    --gpu-memory-utilization $GpuUtil `
    --trust-remote-code `
    --enforce-eager `
    --port $VllmPort `
    --host 0.0.0.0 `
    --served-model-name $Model
