"""python-docx 기반 DOCX 파서.

기능:
- 문단 텍스트 추출
- 스타일 기반 섹션 구조 추출 (Heading 1/2/3 → 섹션)
- 표 텍스트 추출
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

# Heading 스타일명 → 레벨 매핑
_HEADING_STYLE_MAP = {
    "heading 1": 1, "제목 1": 1,
    "heading 2": 2, "제목 2": 2,
    "heading 3": 3, "제목 3": 3,
    "heading 4": 4, "제목 4": 4,
}


class DOCXParser(BaseParser):
    """DOCX 문서 파서."""

    def supports(self, file_path: str) -> bool:
        """DOCX 파일 지원 여부.

        레거시 .doc(바이너리 OLE 포맷)는 python-docx가 읽을 수 없으므로 제외.
        """
        return self._get_extension(file_path) == ".docx"

    def parse(self, file_path: str) -> ParsedDocument:
        """DOCX 파일을 파싱하여 텍스트 추출.

        Args:
            file_path: DOCX 파일 경로

        Returns:
            ParsedDocument (전체 텍스트 + 섹션별)
        """
        try:
            import docx
        except ImportError as e:
            raise ImportError(
                "python-docx가 설치되어 있지 않습니다. `pip install python-docx`를 실행하세요."
            ) from e

        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"파일을 찾을 수 없습니다: {file_path}")

        logger.info("docx_parsing", file=file_path)

        document = docx.Document(str(path))
        sections: list[SectionContent] = []
        all_texts: list[str] = []

        # 첫 제목 이전에 나오는 본문("서두")도 유실 없이 섹션으로 보존
        current_section_title = "서두"
        current_section_content: list[str] = []
        current_section_level = 1  # 현재 열려 있는 섹션 자신의 제목 레벨

        # 문단 처리
        for para in document.paragraphs:
            text = para.text.strip()
            if not text:
                continue

            style_name = para.style.name.lower() if para.style else ""
            heading_level = _HEADING_STYLE_MAP.get(style_name, 0)

            if heading_level > 0:
                # 이전 섹션 저장 (제목이 없어도 내용이 있으면 저장)
                # [2026-07-30 수정] 이전에는 새로 시작하는 헤딩의 레벨(heading_level)로
                # 방금 닫히는 섹션의 level을 계산해 H1/H2가 둘 다 level=1로 뭉개졌음.
                # 닫히는 섹션 자신의 레벨(current_section_level)을 사용해야 함.
                if current_section_content:
                    sections.append(
                        SectionContent(
                            title=current_section_title,
                            content="\n".join(current_section_content),
                            level=current_section_level,
                        )
                    )
                current_section_title = text
                current_section_content = []
                current_section_level = heading_level
                all_texts.append(text)
            else:
                current_section_content.append(text)
                all_texts.append(text)

        # 마지막 섹션 저장
        if current_section_content:
            sections.append(
                SectionContent(
                    title=current_section_title,
                    content="\n".join(current_section_content),
                    level=current_section_level,
                )
            )

        # 표 텍스트 추출
        for table in document.tables:
            table_texts = []
            for row in table.rows:
                row_text = " | ".join(
                    cell.text.strip() for cell in row.cells if cell.text.strip()
                )
                if row_text:
                    table_texts.append(row_text)
            if table_texts:
                all_texts.append("\n".join(table_texts))

        full_content = "\n\n".join(all_texts)
        logger.info("docx_parsed", file=file_path, sections=len(sections))

        return ParsedDocument(
            content=full_content,
            metadata={
                "source_file": str(path.resolve()),
                "file_type": "docx",
                "file_name": path.name,
            },
            sections=sections,
        )
