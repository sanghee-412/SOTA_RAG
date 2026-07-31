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
