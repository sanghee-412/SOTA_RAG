"""응답 내 PII 필터링.

LLM 응답에 포함된 개인정보를 마스킹.
입력 PIIDetector와 동일한 패턴 사용, 출력 특화 처리 추가.
"""

from __future__ import annotations

from sota_rag.guardrails.base import BaseGuardrail, GuardrailAction, GuardrailResult
from sota_rag.guardrails.input.pii_detector import PIIDetector
from sota_rag.utils.logging import get_logger

logger = get_logger(__name__)

_PII_NOTICE = "\n\n[일부 개인정보가 보호를 위해 마스킹되었습니다]"


class OutputPIIFilter(BaseGuardrail):
    """출력 PII 필터.

    입력 PIIDetector를 재활용하되, 출력 컨텍스트에 맞는 처리:
    - 마스킹된 텍스트를 자연스럽게 재구성
    - "[개인정보 보호를 위해 마스킹되었습니다]" 안내 추가
    """

    def __init__(self, pii_detector: PIIDetector) -> None:
        """
        Args:
            pii_detector: PIIDetector 인스턴스 (공유)
        """
        self._detector = pii_detector

    def check(self, text: str, **kwargs) -> GuardrailResult:
        """PII 발견 시 마스킹 후 action=MASK.

        Args:
            text: LLM 응답 텍스트

        Returns:
            GuardrailResult (MASK 또는 PASS)
        """
        masked_text, matches = self._detector.mask(text)

        if not matches:
            return GuardrailResult(
                action=GuardrailAction.PASS,
                confidence=1.0,
                reason="응답에서 PII가 탐지되지 않았습니다.",
            )

        # 안내 문구 추가
        final_text = masked_text + _PII_NOTICE
        pii_types = list({m.pii_type for m in matches})

        logger.info(
            "output_pii_filtered",
            count=len(matches),
            types=pii_types,
        )

        return GuardrailResult(
            action=GuardrailAction.MASK,
            confidence=1.0,
            reason=f"응답의 개인정보({', '.join(pii_types)})가 마스킹 처리되었습니다.",
            modified_text=final_text,
            details={"pii_types": pii_types, "count": len(matches)},
        )
