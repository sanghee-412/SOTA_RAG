"""문서 파서 추상 베이스 클래스."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path


@dataclass
class PageContent:
    """페이지별 텍스트."""

    page_number: int
    text: str


@dataclass
class SectionContent:
    """섹션별 텍스트."""

    title: str
    content: str
    level: int = 1  # 제목 레벨 (1=H1, 2=H2, ...)
    page_number: int | None = None  # 섹션 시작 페이지 (PDF 등 페이지 정보가 있는 경우만)


@dataclass
class ParsedDocument:
    """파싱된 문서.

    Attributes:
        content: 추출된 전체 텍스트
        metadata: 문서 메타데이터
        pages: 페이지별 텍스트 (PDF 등)
        sections: 섹션별 텍스트 (제목 + 내용)
    """

    content: str
    metadata: dict = field(default_factory=dict)
    pages: list[PageContent] = field(default_factory=list)
    sections: list[SectionContent] = field(default_factory=list)

    def __post_init__(self) -> None:
        # 기본 메타데이터 키 보장
        self.metadata.setdefault("source_file", "")
        self.metadata.setdefault("file_type", "")
        self.metadata.setdefault("created_at", datetime.now().isoformat())


class BaseParser(ABC):
    """문서 파서 추상 인터페이스."""

    @abstractmethod
    def parse(self, file_path: str) -> ParsedDocument:
        """파일을 파싱하여 텍스트 추출.

        Args:
            file_path: 파일 경로

        Returns:
            ParsedDocument
        """
        ...

    @abstractmethod
    def supports(self, file_path: str) -> bool:
        """해당 파일 형식을 지원하는지 여부.

        Args:
            file_path: 파일 경로

        Returns:
            True이면 지원
        """
        ...

    def _get_extension(self, file_path: str) -> str:
        """파일 확장자 반환 (소문자)."""
        return Path(file_path).suffix.lower()
