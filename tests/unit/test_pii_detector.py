"""PII 탐지기 단위 테스트."""

from __future__ import annotations

import pytest

from sota_rag.guardrails.base import GuardrailAction
from sota_rag.guardrails.input.pii_detector import PIIDetector, PIIMatch


@pytest.fixture
def detector() -> PIIDetector:
    return PIIDetector()


class TestPIIDetection:
    """PII 탐지 테스트."""

    def test_phone_number_detection(self, detector: PIIDetector):
        """전화번호 탐지 테스트."""
        text = "연락처: 010-1234-5678입니다."
        matches = detector.detect(text)
        phone_matches = [m for m in matches if m.pii_type in ("phone", "mobile")]
        assert len(phone_matches) >= 1
        assert "010-1234-5678" in [m.original for m in phone_matches]

    def test_phone_formats(self, detector: PIIDetector):
        """다양한 전화번호 형식 테스트."""
        phones = [
            "010-1234-5678",
            "010.1234.5678",
            "01012345678",
            "02-123-4567",
        ]
        for phone in phones:
            matches = detector.detect(phone)
            assert len(matches) >= 1, f"탐지 실패: {phone}"

    def test_resident_id_detection(self, detector: PIIDetector):
        """주민등록번호 및 외국인등록번호 탐지 테스트."""
        text = "주민번호: 880101-1234567, 외국인번호: 880101-5234567"
        matches = detector.detect(text)
        rid_matches = [m for m in matches if m.pii_type == "resident_id"]
        fid_matches = [m for m in matches if m.pii_type == "foreign_id"]
        assert len(rid_matches) >= 1
        assert len(fid_matches) >= 1

    def test_email_detection(self, detector: PIIDetector):
        """이메일 탐지 테스트."""
        text = "이메일: user@example.com으로 연락하세요."
        matches = detector.detect(text)
        email_matches = [m for m in matches if m.pii_type == "email"]
        assert len(email_matches) >= 1

    def test_passport_and_car_and_age_and_address(self, detector: PIIDetector):
        """여권번호, 차량번호, 나이, 주소 탐지 테스트."""
        text = "여권 M12345678, 차량 12가1234, 나이 25세, 주소 서울특별시 광진구 능동로 209"
        matches = detector.detect(text)
        types = [m.pii_type for m in matches]
        assert "passport" in types
        assert "car_number" in types
        assert "age" in types
        assert "address" in types

    def test_no_pii_text(self, detector: PIIDetector):
        """PII 없는 텍스트 테스트."""
        text = "오늘 날씨가 정말 좋습니다."
        matches = detector.detect(text)
        assert len(matches) == 0


class TestPIIMasking:
    """PII 마스킹 테스트."""

    def test_phone_masking(self, detector: PIIDetector):
        """전화번호 마스킹: 010-1234-5678 → 010-****-5678."""
        text = "010-1234-5678로 전화주세요."
        masked, matches = detector.mask(text)
        assert "1234" not in masked
        assert "****" in masked
        assert len(matches) >= 1

    def test_resident_id_masking(self, detector: PIIDetector):
        """주민번호 마스킹: 880101-1234567 → 880101-*******."""
        text = "주민번호: 880101-1234567"
        masked, matches = detector.mask(text)
        assert "1234567" not in masked
        assert "*" * 7 in masked

    def test_email_masking(self, detector: PIIDetector):
        """이메일 마스킹: user@example.com → u***@example.com."""
        text = "user@example.com"
        masked, _ = detector.mask(text)
        assert "user" not in masked
        assert "@example.com" in masked

    def test_additional_masking(self, detector: PIIDetector):
        """여권번호, 나이, 차량번호 마스킹 테스트."""
        text = "여권 M12345678, 나이 25세, 차량 12가1234"
        masked, matches = detector.mask(text)
        assert "12345678" not in masked
        assert "25세" not in masked
        assert "1234" not in masked
        assert len(matches) >= 3

    def test_masking_preserves_non_pii(self, detector: PIIDetector):
        """마스킹 후 비-PII 텍스트 보존."""
        text = "이름: 홍길동, 전화: 010-1234-5678"
        masked, _ = detector.mask(text)
        assert "홍길동" in masked

    def test_no_pii_no_change(self, detector: PIIDetector):
        """PII 없으면 텍스트 변경 없음."""
        text = "안녕하세요, 반갑습니다."
        masked, matches = detector.mask(text)
        assert masked == text
        assert len(matches) == 0


class TestPIIGuardrailCheck:
    """GuardrailResult 반환 테스트."""

    def test_check_with_pii_returns_mask(self, detector: PIIDetector):
        """PII 발견 시 MASK 액션 반환."""
        result = detector.check("010-1234-5678로 연락하세요.")
        assert result.action == GuardrailAction.MASK
        assert result.modified_text is not None
        assert "****" in result.modified_text

    def test_check_without_pii_returns_pass(self, detector: PIIDetector):
        """PII 없으면 PASS 액션 반환."""
        result = detector.check("안전한 텍스트입니다.")
        assert result.action == GuardrailAction.PASS

    def test_multiple_pii_types(self, detector: PIIDetector):
        """여러 유형의 PII 동시 탐지."""
        text = "전화: 010-1234-5678, 이메일: test@test.com"
        result = detector.check(text)
        assert result.action == GuardrailAction.MASK
        assert len(result.details.get("pii_types", [])) >= 2
