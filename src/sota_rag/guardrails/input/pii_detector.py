"""정규식 기반 PII(개인식별정보) 탐지 및 마스킹.

한국어 환경에서 주로 사용되는 PII 패턴:
- 전화번호 (010-xxxx-xxxx 등)
- 주민등록번호 (xxxxxx-xxxxxxx)
- 이메일 주소
- 카드번호
- IP 주소

GPU VRAM: 0 GB (순수 CPU 연산)
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from sota_rag.guardrails.base import BaseGuardrail, GuardrailAction, GuardrailResult
from sota_rag.utils.logging import get_logger

logger = get_logger(__name__)

# 기본 마스킹 패턴 (정규식 10종)
# [2026-07-30 개선] resident_id/card_number/passport에 숫자·영숫자 경계
# lookaround 추가 (긴 숫자열 내부 부분 매칭 방지), car_number는 실제 차량
# 번호판에 쓰이는 한글 음절로 제한 (임의 단어가 오탐되는 문제 방지).
_PLATE_LETTERS = "가나다라마거너더러머버서어저고노도로모보소오조구누두루무부수우주아바사자배하허호"

_DEFAULT_PATTERNS: dict[str, str] = {
    "mobile": r"01[016789][-.\s]?\d{3,4}[-.\s]?\d{4}",
    "phone": r"0[2-6][1-5]?[-.\s]?\d{3,4}[-.\s]?\d{4}",
    "email": r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}",
    "card_number": r"(?<!\d)\d{4}[-.\s]?\d{4}[-.\s]?\d{4}[-.\s]?\d{4}(?!\d)",
    "resident_id": r"(?<!\d)\d{2}[01]\d[0-3]\d[-.\s]?[1-8]\d{6}(?!\d)",
    "passport": r"(?<![A-Za-z0-9])[A-Z]{1,2}\d{7,8}(?![A-Za-z0-9])",
    "car_number": rf"(?<!\d)(?:[가-힣]{{2}}\s?)?\d{{2,3}}\s?[{_PLATE_LETTERS}]\s?\d{{4}}(?!\d)",
    "ip_address": r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b",
    "age": r"만?\s?\d{1,3}세",
    "address": r"(?:서울|부산|대구|인천|광주|대전|울산|세종|경기|강원|충북|충남|전북|전남|경북|경남|제주)(?:특별시|광역시|특별자치시|특별자치도|도)?\s?[가-힣]{1,4}(?:시|군|구)\s?[가-힣0-9\s]{1,20}(?:로|길|동|읍|면|리)\s?\d{1,5}",
}


def _mask_mobile(m: re.Match) -> str:
    """휴대전화번호 마스킹: 010-1234-5678 → 010-****-5678."""
    original = m.group(0)
    parts = re.split(r"[-.\s]", original)
    if len(parts) == 3:
        sep = original[len(parts[0])]
        return f"{parts[0]}{sep}{'*' * len(parts[1])}{sep}{parts[2]}"
    digits = re.sub(r"\D", "", original)
    if len(digits) >= 10:
        prefix = digits[:3]
        suffix = digits[-4:]
        mid_len = len(digits) - 7
        return f"{prefix}{'*' * mid_len}{suffix}"
    return "***-****-****"


def _mask_phone(m: re.Match) -> str:
    """일반전화번호 마스킹: 02-1234-5678 → 02-****-5678, 031-123-4567 → 031-***-4567."""
    original = m.group(0)
    parts = re.split(r"[-.\s]", original)
    if len(parts) == 3:
        sep = original[len(parts[0])]
        return f"{parts[0]}{sep}{'*' * len(parts[1])}{sep}{parts[2]}"
    digits = re.sub(r"\D", "", original)
    if len(digits) >= 9:
        prefix_len = 2 if digits.startswith("02") else 3
        prefix = digits[:prefix_len]
        suffix = digits[-4:]
        mid_len = len(digits) - prefix_len - 4
        return f"{prefix}{'*' * mid_len}{suffix}"
    return "***-****-****"


def _mask_resident_id(m: re.Match) -> str:
    """주민등록번호/외국인등록번호 마스킹: 880101-1234567 → 880101-*******."""
    original = m.group(0)
    sep_pos = 6
    prefix = original[:sep_pos]
    sep = original[sep_pos] if len(original) > sep_pos and not original[sep_pos].isdigit() else ""
    return f"{prefix}{sep}*******"


def _mask_email(m: re.Match) -> str:
    """이메일 마스킹: user@example.com → u***@example.com."""
    original = m.group(0)
    if "@" not in original:
        return "****"
    local, domain = original.rsplit("@", 1)
    if len(local) <= 1:
        return f"*@{domain}"
    return f"{local[0]}{'*' * (len(local) - 1)}@{domain}"


def _mask_card(m: re.Match) -> str:
    """카드번호 마스킹: 1234-5678-9012-3456 → 1234-****-****-3456."""
    original = m.group(0)
    parts = re.split(r"[-\s.]", original)
    if len(parts) == 4:
        sep = original[len(parts[0])]
        return f"{parts[0]}{sep}****{sep}****{sep}{parts[3]}"
    digits = re.sub(r"\D", "", original)
    return f"{digits[:4]}{'*' * (len(digits) - 8)}{digits[-4:]}" if len(digits) >= 8 else "****"


def _mask_passport(m: re.Match) -> str:
    """여권번호 마스킹: M12345678 → M12****78."""
    original = m.group(0)
    if len(original) >= 8:
        prefix = original[:3]
        suffix = original[-2:]
        mid_len = len(original) - 5
        return f"{prefix}{'*' * mid_len}{suffix}"
    return f"{original[0]}{'*' * (len(original) - 1)}"


def _mask_car(m: re.Match) -> str:
    """차량번호 마스킹: 12가1234 → 12가****, 서울12가1234 → 서울12가****."""
    original = m.group(0)
    return re.sub(r"\d{4}$", "****", original.strip())


def _mask_ip(m: re.Match) -> str:
    """IP 주소 마스킹: 192.168.1.1 → 192.168.*.*."""
    parts = m.group(0).split(".")
    if len(parts) == 4:
        return f"{parts[0]}.{parts[1]}.*.*"
    return "*.*.*.*"


def _mask_age(m: re.Match) -> str:
    """나이 표현 마스킹: 25세 → **세, 만 30세 → 만 **세."""
    original = m.group(0)
    return re.sub(r"\d{1,3}", lambda match: "*" * len(match.group(0)), original)


def _mask_address(m: re.Match) -> str:
    """주소 마스킹: 서울특별시 광진구 능동로 209 → 서울특별시 광진구 ****."""
    original = m.group(0)
    parts = original.split()
    if len(parts) >= 3:
        return f"{' '.join(parts[:2])} ****"
    elif len(parts) == 2:
        return f"{parts[0]} ****"
    return "****"


_MASKERS = {
    "mobile": _mask_mobile,
    "phone": _mask_phone,
    "resident_id": _mask_resident_id,
    "foreign_id": _mask_resident_id,
    "email": _mask_email,
    "card_number": _mask_card,
    "passport": _mask_passport,
    "car_number": _mask_car,
    "ip_address": _mask_ip,
    "age": _mask_age,
    "address": _mask_address,
}


@dataclass
class PIIMatch:
    """탐지된 PII 항목."""

    pii_type: str       # mobile, phone, resident_id, foreign_id, email, card_number, passport, car_number, ip_address, age, address
    original: str       # 원본 텍스트
    start: int          # 시작 인덱스
    end: int            # 끝 인덱스
    masked: str         # 마스킹된 텍스트


class PIIDetector(BaseGuardrail):
    """정규식 PII 탐지기.

    GPU VRAM: 0 GB (순수 CPU 연산)
    """

    def __init__(self, patterns: dict[str, str] | None = None) -> None:
        """
        Args:
            patterns: PII 유형별 정규식 패턴 dict.
                      None이면 기본 패턴 사용.
        """
        raw_patterns = patterns or _DEFAULT_PATTERNS
        # 컴파일된 정규식 캐싱
        self._compiled: dict[str, re.Pattern] = {
            pii_type: re.compile(pattern)
            for pii_type, pattern in raw_patterns.items()
        }

    def detect(self, text: str) -> list[PIIMatch]:
        """모든 PII 매치 반환 (마스킹 없이 탐지만).

        Args:
            text: 검사할 텍스트

        Returns:
            탐지된 PIIMatch 리스트 (start 기준 정렬)
        """
        matches: list[PIIMatch] = []
        for pii_type, pattern in self._compiled.items():
            masker = _MASKERS.get(pii_type, lambda m: "***")
            for m in pattern.finditer(text):
                matched_type = pii_type
                # 주민등록번호 뒷자리 첫째가 5~8이면 외국인등록번호(foreign_id)로 태그 변경
                if pii_type == "resident_id":
                    digits = re.sub(r"[-.\s]", "", m.group(0))
                    if len(digits) == 13 and digits[6] in "5678":
                        matched_type = "foreign_id"
                        masker = _MASKERS.get("foreign_id", masker)

                masked = masker(m)
                matches.append(
                    PIIMatch(
                        pii_type=matched_type,
                        original=m.group(0),
                        start=m.start(),
                        end=m.end(),
                        masked=masked,
                    )
                )
        matches.sort(key=lambda x: (x.start, -(x.end - x.start)))
        return matches

    def mask(self, text: str) -> tuple[str, list[PIIMatch]]:
        """탐지 + 마스킹 동시 수행.

        중복 탐지 방지를 위해 좌→우로 처리 (오버랩 구간은 첫 번째 매치만 적용).

        Args:
            text: 마스킹할 텍스트

        Returns:
            (마스킹된 텍스트, 탐지 목록) 튜플
        """
        matches = self.detect(text)
        if not matches:
            return text, []

        # 오버랩 제거: 앞 매치가 이미 커버한 구간은 건너뜀
        non_overlapping: list[PIIMatch] = []
        covered_until = 0
        for match in matches:
            if match.start >= covered_until:
                non_overlapping.append(match)
                covered_until = match.end

        # 역방향으로 치환 (인덱스 shift 방지)
        result = text
        for match in reversed(non_overlapping):
            result = result[: match.start] + match.masked + result[match.end :]

        return result, non_overlapping

    def check(self, text: str, **kwargs) -> GuardrailResult:
        """PII가 발견되면 action=MASK, modified_text에 마스킹된 텍스트 반환.

        Args:
            text: 검사할 텍스트

        Returns:
            GuardrailResult
        """
        masked_text, matches = self.mask(text)

        if not matches:
            return GuardrailResult(
                action=GuardrailAction.PASS,
                confidence=1.0,
                reason="PII가 탐지되지 않았습니다.",
            )

        pii_types = list({m.pii_type for m in matches})
        reason = f"PII 탐지됨: {', '.join(pii_types)} ({len(matches)}건) → 마스킹 처리"

        logger.info(
            "pii_detected",
            count=len(matches),
            types=pii_types,
        )

        return GuardrailResult(
            action=GuardrailAction.MASK,
            confidence=1.0,
            reason=reason,
            modified_text=masked_text,
            details={"pii_types": pii_types, "count": len(matches)},
        )
