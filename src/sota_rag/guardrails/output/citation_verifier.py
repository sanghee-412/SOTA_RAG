"""인용 출처 검증 모듈.

LLM 응답에 포함된 [출처] 태그가 실제 검색된 문서와 매칭되는지 검증.
VRAM: 0 GB (순수 룰 기반)
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from sota_rag.guardrails.base import BaseGuardrail, GuardrailAction, GuardrailResult
from sota_rag.utils.logging import get_logger

logger = get_logger(__name__)

# 인용 태그 패턴: [출처 1], [문서 2], [출처1], [문서2] 등
_CITATION_PATTERN = re.compile(
    r"\[(?:출처|문서|Source|Doc|Ref)[\s]*(\d+)\]",
    re.IGNORECASE,
)


@dataclass
class Citation:
    """파싱된 인용 태그."""

    tag: str        # 원본 태그 (예: "[출처 1]")
    number: int     # 인용 번호 (예: 1)
    start: int      # 텍스트 내 시작 위치
    end: int        # 텍스트 내 끝 위치


@dataclass
class CitationValidation:
    """인용 유효성 검증 결과."""

    citation: Citation
    is_valid: bool
    reason: str


class CitationVerifier(BaseGuardrail):
    """룰 기반 인용 출처 검증기.

    검증 내용:
    1. 응답에서 인용 태그 추출 ([출처 N], [문서 N] 등)
    2. 인용 번호가 실제 제공된 문서 수 범위 내인지 확인
    3. 존재하지 않는 문서를 인용하면 → WARN
    """

    def extract_citations(self, text: str) -> list[Citation]:
        """응답 내 인용 태그 파싱.

        Args:
            text: LLM 응답 텍스트

        Returns:
            Citation 리스트 (start 기준 정렬)
        """
        citations = []
        for m in _CITATION_PATTERN.finditer(text):
            try:
                number = int(m.group(1))
                citations.append(
                    Citation(
                        tag=m.group(0),
                        number=number,
                        start=m.start(),
                        end=m.end(),
                    )
                )
            except ValueError:
                continue
        return citations

    def validate_citations(
        self,
        citations: list[Citation],
        num_sources: int,
    ) -> list[CitationValidation]:
        """각 인용의 유효성 검증.

        Args:
            citations: 파싱된 Citation 리스트
            num_sources: 실제 제공된 문서 수

        Returns:
            CitationValidation 리스트
        """
        validations = []
        for citation in citations:
            if 1 <= citation.number <= num_sources:
                validations.append(
                    CitationValidation(
                        citation=citation,
                        is_valid=True,
                        reason=f"[출처 {citation.number}] 유효한 문서 인용",
                    )
                )
            else:
                validations.append(
                    CitationValidation(
                        citation=citation,
                        is_valid=False,
                        reason=(
                            f"[출처 {citation.number}] 존재하지 않는 문서 번호 "
                            f"(유효 범위: 1~{num_sources})"
                        ),
                    )
                )
        return validations

    def check(self, text: str, **kwargs) -> GuardrailResult:
        """인용 태그 유효성 확인.

        Args:
            text: LLM 응답 텍스트
            **kwargs:
                source_documents (list): 실제 검색된 문서 목록 (len으로 개수 파악)
                num_sources (int): 문서 수 (source_documents 없을 때 사용)

        Returns:
            GuardrailResult (PASS 또는 WARN)
        """
        source_documents = kwargs.get("source_documents", None)
        num_sources = kwargs.get("num_sources", 0)

        if source_documents is not None:
            num_sources = len(source_documents)

        citations = self.extract_citations(text)

        if not citations:
            return GuardrailResult(
                action=GuardrailAction.PASS,
                confidence=1.0,
                reason="인용 태그가 없습니다.",
            )

        if num_sources == 0:
            # 문서 수를 모르면 경고 없이 통과
            return GuardrailResult(
                action=GuardrailAction.PASS,
                confidence=1.0,
                reason=f"인용 태그 {len(citations)}개 발견. 문서 수 미지정으로 검증 생략.",
            )

        validations = self.validate_citations(citations, num_sources)
        invalid = [v for v in validations if not v.is_valid]

        if invalid:
            invalid_tags = [v.citation.tag for v in invalid]
            logger.warning(
                "invalid_citations_found",
                invalid_tags=invalid_tags,
                num_sources=num_sources,
            )
            return GuardrailResult(
                action=GuardrailAction.WARN,
                confidence=0.7,
                reason=(
                    f"존재하지 않는 문서를 인용하는 태그 {len(invalid)}개: "
                    f"{', '.join(invalid_tags)}"
                ),
                details={
                    "invalid_citations": invalid_tags,
                    "valid_count": len(validations) - len(invalid),
                    "invalid_count": len(invalid),
                },
            )

        return GuardrailResult(
            action=GuardrailAction.PASS,
            confidence=1.0,
            reason=f"모든 인용 태그({len(citations)}개)가 유효합니다.",
        )
