"""가드레일 추상 베이스 클래스.

모든 가드레일 구성요소가 구현해야 할 공통 인터페이스 정의.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum


class GuardrailAction(Enum):
    """가드레일 판정 결과 액션."""

    PASS = "pass"               # 안전 → 통과
    BLOCK = "block"             # 위험 → 차단
    MASK = "mask"               # PII 탐지 → 마스킹 후 통과
    WARN = "warn"               # 불확실 → 경고 표시 후 통과
    REGENERATE = "regenerate"   # 할루시네이션 → 재생성


@dataclass
class GuardrailResult:
    """가드레일 판정 결과.

    Attributes:
        action: 판정 액션 (PASS, BLOCK, MASK, WARN, REGENERATE)
        confidence: 판정 확신도 (0.0 ~ 1.0)
        reason: 판정 사유 설명 (한국어)
        modified_text: 마스킹/수정된 텍스트 (action=MASK일 때)
        details: 추가 상세 정보 dict
    """

    action: GuardrailAction
    confidence: float = 1.0
    reason: str = ""
    modified_text: str | None = None
    details: dict = field(default_factory=dict)

    @property
    def is_safe(self) -> bool:
        """안전하게 통과 가능한지 여부."""
        return self.action in (GuardrailAction.PASS, GuardrailAction.MASK, GuardrailAction.WARN)

    @property
    def is_blocked(self) -> bool:
        """차단 여부."""
        return self.action == GuardrailAction.BLOCK


class BaseGuardrail(ABC):
    """가드레일 추상 베이스 클래스."""

    @abstractmethod
    def check(self, text: str, **kwargs) -> GuardrailResult:
        """텍스트를 검사하고 판정 결과 반환.

        Args:
            text: 검사할 텍스트
            **kwargs: 추가 컨텍스트 (가드레일 유형별 상이)

        Returns:
            GuardrailResult
        """
        ...

    @property
    def name(self) -> str:
        """가드레일 이름."""
        return self.__class__.__name__
