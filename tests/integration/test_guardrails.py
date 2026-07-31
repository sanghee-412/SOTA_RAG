"""통합 테스트: 가드레일 체인."""

from __future__ import annotations

import pytest

from sota_rag.guardrails.base import GuardrailAction
from sota_rag.guardrails.input.pii_detector import PIIDetector
from sota_rag.guardrails.output.citation_verifier import CitationVerifier
from sota_rag.guardrails.output.pii_filter import OutputPIIFilter


class TestGuardrailChain:
    """입출력 가드레일 연쇄 동작 테스트."""

    def test_pii_detector_then_output_filter(self):
        """입력 PII 탐지 후 출력 PII 필터 연쇄 테스트."""
        pii_detector = PIIDetector()
        output_filter = OutputPIIFilter(pii_detector=pii_detector)

        # 입력 처리
        query = "010-1234-5678로 연락하세요"
        input_result = pii_detector.check(query)
        assert input_result.action == GuardrailAction.MASK

        # 출력 처리 (LLM이 PII를 포함한 답변을 생성한 경우)
        answer = "연락처는 010-1234-5678입니다."
        output_result = output_filter.check(answer)
        assert output_result.action == GuardrailAction.MASK
        assert output_result.modified_text is not None
        assert "1234" not in output_result.modified_text

    def test_citation_verifier_with_valid_sources(self):
        """유효한 출처 인용 검증."""
        verifier = CitationVerifier()

        answer = "이 정보는 [출처 1]과 [출처 2]에서 확인했습니다."
        result = verifier.check(answer, num_sources=3)
        assert result.action == GuardrailAction.PASS

    def test_citation_verifier_with_invalid_sources(self):
        """무효한 출처 인용 탐지."""
        verifier = CitationVerifier()

        answer = "이 정보는 [출처 99]에서 확인했습니다."
        result = verifier.check(answer, num_sources=3)
        assert result.action == GuardrailAction.WARN

    def test_safe_text_passes_all_guardrails(self):
        """안전한 텍스트가 모든 가드레일을 통과."""
        pii_detector = PIIDetector()
        output_filter = OutputPIIFilter(pii_detector=pii_detector)
        verifier = CitationVerifier()

        text = "RAG 시스템에 대한 일반적인 설명입니다."

        assert pii_detector.check(text).action == GuardrailAction.PASS
        assert output_filter.check(text).action == GuardrailAction.PASS
        assert verifier.check(text, num_sources=5).action == GuardrailAction.PASS
