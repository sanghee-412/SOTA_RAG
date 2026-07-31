"""VRAM 실시간 모니터링 스크립트.

nvidia-smi 대용. pynvml로 1초 간격 모니터링.
보고서 주의사항: "첫 배포 시 nvidia-smi로 실제 VRAM 사용량을 반드시 모니터링"

사용법:
    python scripts/monitor_vram.py
    python scripts/monitor_vram.py --interval 2  # 2초 간격
    python scripts/monitor_vram.py --count 30    # 30회 후 종료
"""

from __future__ import annotations

import argparse
import sys
import time


def monitor(interval: float = 1.0, count: int | None = None) -> None:
    """VRAM 모니터링 루프.

    Args:
        interval: 갱신 주기 (초)
        count: 측정 횟수 (None이면 Ctrl+C까지 무한)
    """
    try:
        from sota_rag.utils.vram_monitor import VRAMMonitor
        monitor_instance = VRAMMonitor(device_index=0)
    except Exception as e:
        print(f"[ERROR] VRAM 모니터 초기화 실패: {e}", file=sys.stderr)
        sys.exit(1)

    # 헤더 출력
    print(f"{'시간':20} | {'장치':30} | {'사용(GB)':10} | {'여유(GB)':10} | {'전체(GB)':10} | {'이용률':8}")
    print("-" * 100)

    n = 0
    try:
        while count is None or n < count:
            info = monitor_instance.get_usage()
            now = time.strftime("%Y-%m-%d %H:%M:%S")
            print(
                f"{now:20} | {info.device_name:30} | "
                f"{info.used_gb:10.2f} | {info.free_gb:10.2f} | "
                f"{info.total_gb:10.2f} | {info.utilization_pct:7.1f}%",
                flush=True,
            )
            n += 1
            if count is None or n < count:
                time.sleep(interval)
    except KeyboardInterrupt:
        print("\n\n[INFO] 모니터링 종료")


def main() -> None:
    parser = argparse.ArgumentParser(description="VRAM 실시간 모니터링")
    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="갱신 주기 (초, 기본: 1.0)",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=None,
        help="측정 횟수 (기본: 무제한)",
    )
    args = parser.parse_args()

    print(f"=== VRAM 모니터링 (간격: {args.interval}초) ===")
    print("종료: Ctrl+C\n")
    monitor(interval=args.interval, count=args.count)


if __name__ == "__main__":
    main()
