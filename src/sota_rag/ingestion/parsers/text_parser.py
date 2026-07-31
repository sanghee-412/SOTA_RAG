"""TXT 파서.

줄 단위로 읽어서 빈 줄을 기준으로 섹션 분리.
인코딩 자동 감지 (UTF-8, CP949/EUC-KR 등).
"""

from __future__ import annotations

from pathlib import Path

from sota_rag.ingestion.parsers.base import (
    BaseParser,
    ParsedDocument,
    SectionContent,
)
from sota_rag.utils.logging import get_logger

logger = get_logger(__name__)

# 시도할 인코딩 순서
_ENCODINGS = ("utf-8", "utf-8-sig", "cp949", "euc-kr", "latin-1")


def _read_with_encoding(file_path: Path) -> str:
    """인코딩을 순서대로 시도하여 파일을 읽음."""
    for encoding in _ENCODINGS:
        try:
            return file_path.read_text(encoding=encoding)
        except (UnicodeDecodeError, LookupError):
            continue
    # 최후 수단: 오류 무시
    return file_path.read_text(encoding="utf-8", errors="replace")


class TextParser(BaseParser):
    """텍스트 문서 파서."""

    def supports(self, file_path: str) -> bool:
        """TXT 파일 지원 여부."""
        return self._get_extension(file_path) in (".txt", ".md", ".rst")

    def parse(self, file_path: str) -> ParsedDocument:
        """텍스트 파일을 파싱하여 섹션 분리.

        빈 줄 2개 이상을 섹션 구분자로 처리.
        '#' 또는 '##'으로 시작하는 줄은 제목으로 인식 (마크다운).

        Args:
            file_path: 텍스트 파일 경로

        Returns:
            ParsedDocument
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"파일을 찾을 수 없습니다: {file_path}")

        logger.info("text_parsing", file=file_path)

        content = _read_with_encoding(path)
        lines = content.splitlines()
        sections: list[SectionContent] = []

        current_section_title = path.stem  # 기본 제목 = 파일명
        current_section_content: list[str] = []
        blank_count = 0

        for line in lines:
            stripped = line.strip()

            if not stripped:
                blank_count += 1
                if blank_count >= 2 and current_section_content:
                    # 빈 줄 2개 이상 = 섹션 구분
                    sections.append(
                        SectionContent(
                            title=current_section_title,
                            content="\n".join(current_section_content),
                            level=1,
                        )
                    )
                    current_section_title = ""
                    current_section_content = []
                continue
            else:
                blank_count = 0

            # 마크다운 제목 감지
            if stripped.startswith("# "):
                if current_section_content:
                    sections.append(
                        SectionContent(
                            title=current_section_title,
                            content="\n".join(current_section_content),
                            level=1,
                        )
                    )
                current_section_title = stripped.lstrip("#").strip()
                current_section_content = []
            elif stripped.startswith("## "):
                if current_section_content:
                    sections.append(
                        SectionContent(
                            title=current_section_title,
                            content="\n".join(current_section_content),
                            level=2,
                        )
                    )
                current_section_title = stripped.lstrip("#").strip()
                current_section_content = []
            else:
                current_section_content.append(stripped)

        # 마지막 섹션 저장
        if current_section_content:
            sections.append(
                SectionContent(
                    title=current_section_title or path.stem,
                    content="\n".join(current_section_content),
                    level=1,
                )
            )

        logger.info("text_parsed", file=file_path, sections=len(sections))

        return ParsedDocument(
            content=content,
            metadata={
                "source_file": str(path.resolve()),
                "file_type": path.suffix.lstrip("."),
                "file_name": path.name,
            },
            sections=sections,
        )
