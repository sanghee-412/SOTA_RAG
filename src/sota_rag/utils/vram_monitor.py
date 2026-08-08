"""pynvml 기반 VRAM 모니터링 유틸리티.

nvidia-ml-py를 사용하여 GPU 메모리 사용량 실시간 추적.
GPU가 없는 환경(노트북 개발 환경 등)에서도 안전하게 동작.
"""

from __future__ import annotations

from dataclasses import dataclass

from sota_rag.utils.logging import get_logger

logger = get_logger(__name__)

# pynvml 가용 여부를 런타임에 확인
try:
    import pynvml  # nvidia-ml-py

    pynvml.nvmlInit()
    _NVML_AVAILABLE = True
except Exception:
    _NVML_AVAILABLE = False


@dataclass
class VRAMInfo:
    """VRAM 사용량 정보."""

    used_gb: float
    free_gb: float
    total_gb: float
    utilization_pct: float
    device_name: str = "Unknown"


class VRAMMonitor:
    """GPU VRAM 모니터링.

    GPU가 없는 환경에서는 더미 값을 반환하여 개발 환경에서도 코드가 동작.
    """

    def __init__(self, device_index: int = 0) -> None:
        self.device_index = device_index
        self._handle = None
        if _NVML_AVAILABLE:
            try:
                self._handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            except Exception as e:
                logger.warning("nvml_device_handle_failed", error=str(e))

    def get_usage(self) -> VRAMInfo:
        """현재 VRAM 사용량 조회.

        Returns:
            VRAMInfo 데이터클래스 (GPU 없으면 모든 값 0)
        """
        if self._handle is None:
            return VRAMInfo(
                used_gb=0.0,
                free_gb=0.0,
                total_gb=0.0,
                utilization_pct=0.0,
                device_name="N/A (no GPU)",
            )

        try:
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
            device_name = pynvml.nvmlDeviceGetName(self._handle)
            if isinstance(device_name, bytes):
                device_name = device_name.decode("utf-8")

            gb = 1024**3
            used_gb = mem_info.used / gb
            free_gb = mem_info.free / gb
            total_gb = mem_info.total / gb
            utilization_pct = (used_gb / total_gb * 100) if total_gb > 0 else 0.0

            return VRAMInfo(
                used_gb=round(used_gb, 2),
                free_gb=round(free_gb, 2),
                total_gb=round(total_gb, 2),
                utilization_pct=round(utilization_pct, 1),
                device_name=device_name,
            )
        except Exception as e:
            logger.error("vram_query_failed", error=str(e))
            return VRAMInfo(0.0, 0.0, 0.0, 0.0)

    def log_usage(self, label: str = "") -> VRAMInfo:
        """현재 VRAM 상태를 로그에 기록.

        Args:
            label: 로그 컨텍스트 레이블

        Returns:
            현재 VRAMInfo
        """
        info = self.get_usage()
        logger.info(
            "vram_usage",
            label=label,
            used_gb=info.used_gb,
            free_gb=info.free_gb,
            total_gb=info.total_gb,
            utilization_pct=info.utilization_pct,
            device=info.device_name,
        )
        return info

    def check_available(self, required_gb: float) -> bool:
        """필요한 VRAM이 확보 가능한지 확인.

        Args:
            required_gb: 필요한 VRAM (GB)

        Returns:
            True이면 여유 VRAM이 충분함
        """
        info = self.get_usage()
        return info.free_gb >= required_gb


# 기본 모니터 싱글톤
_default_monitor: VRAMMonitor | None = None


def get_vram_monitor(device_index: int = 0) -> VRAMMonitor:
    """기본 VRAM 모니터 싱글톤 반환."""
    global _default_monitor
    if _default_monitor is None:
        _default_monitor = VRAMMonitor(device_index)
    return _default_monitor


def apply_vram_budget(
    max_fraction: float | None,
    device_index: int = 0,
) -> float | None:
    """이 프로세스가 쓸 수 있는 VRAM 상한을 하드 캡으로 고정한다.

    [2026-08 신설] 같은 GPU 에 vLLM · SOTA API · 외부 sLLM 이 공존하는 배치에서,
    API 프로세스가 다른 프로세스의 몫을 잠식하지 못하게 막는 안전장치다.

    torch.cuda.set_per_process_memory_fraction() 은 PyTorch 캐싱 allocator 가
    예약할 수 있는 총량을 GPU 전체 메모리 대비 비율로 제한한다. 이 선을 넘는
    할당 요청은 조용히 다른 프로세스 메모리를 빼앗는 대신 **OOM 으로 실패**한다.
    즉 상한이 희망이 아니라 보장이 된다.

    반드시 모델 로드 **이전에** 호출해야 한다. 이미 캡보다 많이 할당된 뒤에
    호출하면 이후 할당부터만 막히므로 의미가 없다.

    Args:
        max_fraction: GPU 전체 대비 허용 비율(0 < x <= 1). None 이면 캡을 걸지
            않고 그대로 반환한다(단일 프로세스로 GPU 를 독점하는 경우).
        device_index: 캡을 적용할 GPU 인덱스.

    Returns:
        float | None: 실제로 적용된 비율. 적용하지 않았으면 None.

    Note:
        이 캡은 캐싱 allocator 에만 적용되고 CUDA 컨텍스트(프로세스당 약
        0.3~0.5GiB)는 포함하지 않는다. nvidia-smi 상의 실제 사용량은
        (전체 × max_fraction) + 컨텍스트 정도로 보면 된다.
    """
    if max_fraction is None:
        logger.info("vram_budget_disabled", reason="max_vram_fraction is None")
        return None

    if not 0.0 < max_fraction <= 1.0:
        logger.warning(
            "vram_budget_invalid_fraction",
            max_fraction=max_fraction,
            action="skipped",
        )
        return None

    try:
        import torch
    except ImportError:
        logger.warning("vram_budget_skipped", reason="torch not installed")
        return None

    if not torch.cuda.is_available():
        logger.info("vram_budget_skipped", reason="cuda not available")
        return None

    try:
        torch.cuda.set_per_process_memory_fraction(max_fraction, device_index)
    except Exception as e:
        # 캡 적용 실패가 서버 기동 자체를 막아서는 안 된다(예산 초과 위험만 남김).
        logger.error("vram_budget_apply_failed", error=str(e), max_fraction=max_fraction)
        return None

    total_gb = 0.0
    try:
        total_gb = torch.cuda.get_device_properties(device_index).total_memory / 1024**3
    except Exception:
        pass

    logger.info(
        "vram_budget_applied",
        max_fraction=max_fraction,
        device_index=device_index,
        total_gb=round(total_gb, 2),
        budget_gb=round(total_gb * max_fraction, 2),
        note="CUDA 컨텍스트(~0.3~0.5GiB)는 이 예산에 포함되지 않음",
    )
    return max_fraction
