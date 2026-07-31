"""인용 출처 검증기 단위 테스트."""

from __future__ import annotations

import pytest

from sota_rag.guardrails.base import GuardrailAction
from sota_rag.guardrails.output.citation_verifier import Citation, CitationVerifier
from sota_rag.retriever.vectorstore import Document


@pytest.fixture
def verifier() -> CitationVerifier:
    return CitationVerifier()


class TestCitationExtraction:
    """인용 태그 추출 테스트."""

    def test_extract_basic_citations(self, verifier: CitationVerifier):
        """기본 [출처 N] 태그 추출."""
        text = "이 내용은 [출처 1]에서 확인할 수 있습니다. [출처 2]도 참조하세요."
        citations = verifier.extract_citations(text)
        assert len(citations) == 2
        assert citations[0].number == 1
        assert citations[1].number == 2

    def test_extract_doc_tag(self, verifier: CitationVerifier):
        """[문서 N] 태그 추출."""
        text = "[문서 3]을 참조하십시오."
        citations = verifier.extract_citations(text)
        assert len(citations) == 1
        assert citations[0].number == 3

    def test_no_citations(self, verifier: CitationVerifier):
        """인용 태그 없는 텍스트."""
        text = "인용 없는 일반 텍스트입니다."
        citations = verifier.extract_citations(text)
        assert len(citations) == 0

    def test_citation_position(self, verifier: CitationVerifier):
        """인용 태그의 위치 정확도 확인."""
        text = "[출처 1]"
        citations = verifier.extract_citations(text)
        assert len(citations) == 1
        assert citations[0].start == 0
        assert citations[0].end == len(text)


class TestCitationValidation:
    """인용 유효성 검증 테스트."""

    def test_valid_citations(self, verifier: CitationVerifier):
        """유효한 인용 번호 검증."""
        citations = [Citation(tag="[출처 1]", number=1, start=0, end=7)]
        validations = verifier.validate_citations(citations, num_sources=3)
        assert all(v.is_valid for v in validations)

    def test_invalid_citation_out_of_range(self, verifier: CitationVerifier):
        """범위 초과 인용 번호 탐지."""
        citations = [Citation(tag="[출처 5]", number=5, start=0, end=7)]
        validations = verifier.validate_citations(citations, num_sources=3)
        assert not validations[0].is_valid

    def test_zero_citation_invalid(self, verifier: CitationVerifier):
        """0번 인용은 무효."""
        citations = [Citation(tag="[출처 0]", number=0, start=0, end=7)]
        validations = verifier.validate_citations(citations, num_sources=3)
        assert not validations[0].is_valid


class TestCitationVerifierCheck:
    """CitationVerifier.check() 테스트."""

    def test_valid_answer_passes(self, verifier: CitationVerifier):
        """유효한 인용이 있는 답변 → PASS."""
        text = "이 내용은 [출처 1]에서 왔습니다."
        result = verifier.check(text, num_sources=3)
        assert result.action == GuardrailAction.PASS

    def test_invalid_citation_warns(self, verifier: CitationVerifier):
        """존재하지 않는 출처 → WARN."""
        text = "이 내용은 [출처 10]에서 왔습니다."
        result = verifier.check(text, num_sources=3)
        assert result.action == GuardrailAction.WARN

    def test_no_citations_passes(self, verifier: CitationVerifier):
        """인용 태그 없으면 PASS."""
        text = "인용 없는 일반 답변입니다."
        result = verifier.check(text, num_sources=3)
        assert result.action == GuardrailAction.PASS

    def test_with_source_documents(self, verifier: CitationVerifier):
        """source_documents 리스트로 검증."""
        docs = [Document(content=f"doc {i}") for i in range(3)]
        text = "[출처 1]을 참조하세요."
        result = verifier.check(text, source_documents=docs)
        assert result.action == GuardrailAction.PASS
