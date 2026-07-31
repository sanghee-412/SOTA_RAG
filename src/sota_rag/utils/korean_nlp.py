"""Kiwi 한국어 NLP 유틸리티.

kiwipiepy를 활용한 한국어 처리:
- 형태소 분석
- 문장 분리
- BM25용 토큰 추출 (명사, 동사/형용사, 부사)
- 쿼리 전처리
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from sota_rag.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class Token:
    """형태소 분석 결과 토큰."""

    form: str    # 표층형
    tag: str     # 품사 태그
    start: int   # 시작 인덱스
    end: int     # 끝 인덱스
    lemma: str   # 기본형


# BM25 추출 대상 품사 태그 접두사
_BM25_TAG_PREFIXES = ("N", "V", "MA")


class KoreanNLP:
    """Kiwi 기반 한국어 NLP 처리기.

    싱글톤으로 운용 (Kiwi 초기화 비용 절약).
    """

    def __init__(self) -> None:
        logger.info("kiwi_initializing")
        try:
            from kiwipiepy import Kiwi

            self._kiwi = Kiwi()
            logger.info("kiwi_ready")
        except ImportError as e:
            raise ImportError(
                "kiwipiepy가 설치되어 있지 않습니다. `pip install kiwipiepy`를 실행하세요."
            ) from e

    def tokenize(self, text: str) -> list[Token]:
        """형태소 분석.

        Args:
            text: 분석할 텍스트

        Returns:
            Token 리스트 (form, tag, start, end, lemma)
        """
        if not text.strip():
            return []

        result = self._kiwi.tokenize(text)
        tokens = []
        for tok in result:
            # kiwipiepy Token 속성: form, tag, start, len
            end = tok.start + tok.len
            tokens.append(
                Token(
                    form=tok.form,
                    tag=str(tok.tag),
                    start=tok.start,
                    end=end,
                    lemma=tok.form,  # kiwipiepy는 기본형=form으로 처리
                )
            )
        return tokens

    def split_sentences(self, text: str) -> list[str]:
        """한국어 문장 분리.

        Kiwi의 split_into_sents를 활용하여 문장 경계를 정확하게 감지.

        Args:
            text: 분리할 텍스트

        Returns:
            문장 리스트
        """
        if not text.strip():
            return []

        try:
            sents = self._kiwi.split_into_sents(text)
            return [s.text.strip() for s in sents if s.text.strip()]
        except Exception as e:
            logger.warning("sentence_split_failed", error=str(e), fallback="newline_split")
            # 폴백: 줄바꿈 기준 분리
            return [line.strip() for line in text.splitlines() if line.strip()]

    def extract_bm25_tokens(self, text: str) -> list[str]:
        """BM25 검색용 핵심 토큰 추출.

        명사(N*), 동사/형용사(V*), 부사(MA*) 태그의 원형(lemma) 반환.
        길이 1 이하의 토큰은 제외.

        Args:
            text: 토큰화할 텍스트

        Returns:
            BM25 토큰 리스트
        """
        if not text.strip():
            return []

        tokens = self.tokenize(text)
        result = []
        for tok in tokens:
            tag = tok.tag
            # 품사 태그 필터: 명사, 동사, 형용사
            if any(tag.startswith(prefix) for prefix in _BM25_TAG_PREFIXES):
                form = tok.form.strip()
                if len(form) > 1:  # 1글자 토큰 제외
                    result.append(form)
        return result

    def preprocess_query(self, query: str) -> str:
        """쿼리 정규화.

        - 유니코드 정규화 (NFC)
        - 연속 공백 제거
        - 불필요 특수문자 제거 (한국어, 영문, 숫자, 기본 구두점 보존)

        Args:
            query: 원본 쿼리

        Returns:
            정규화된 쿼리
        """
        # 유니코드 정규화
        text = unicodedata.normalize("NFC", query)
        # 특수문자 제거 (한글, 영문, 숫자, 공백, 기본 구두점 보존)
        text = re.sub(r"[^\w\s가-힣\?\!\.\,\:\;\'\"\-]", " ", text)
        # 연속 공백 → 단일 공백
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def get_token_count(self, text: str) -> int:
        """텍스트의 대략적 토큰 수 반환.

        Kiwi 형태소 분석 기준 토큰 수.
        청킹 시 크기 기준으로 활용.

        Args:
            text: 대상 텍스트

        Returns:
            토큰 수
        """
        if not text.strip():
            return 0
        return len(self.tokenize(text))


# 싱글톤 인스턴스
_korean_nlp: KoreanNLP | None = None


def get_korean_nlp() -> KoreanNLP:
    """KoreanNLP 싱글톤 반환."""
    global _korean_nlp
    if _korean_nlp is None:
        _korean_nlp = KoreanNLP()
    return _korean_nlp
