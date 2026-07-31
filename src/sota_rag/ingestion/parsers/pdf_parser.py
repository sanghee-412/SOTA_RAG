"""PyMuPDF(fitz) 기반 PDF 파서.

기능:
- 텍스트 추출 (페이지별)
- 제목/섹션 구조 추출 (폰트 크기 기반 휴리스틱)
- 표 텍스트 추출
- 이미지 내 텍스트는 미지원 (OCR 별도 필요 시 확장)
"""

from __future__ import annotations

from pathlib import Path

from sota_rag.ingestion.parsers.base import (
    BaseParser,
    PageContent,
    ParsedDocument,
    SectionContent,
)
from sota_rag.utils.logging import get_logger

logger = get_logger(__name__)

_HEADING_FONT_SIZE_THRESHOLD = 14.0  # 이 크기 이상이면 제목으로 판단


class PDFParser(BaseParser):
    """PDF 문서 파서."""

    def supports(self, file_path: str) -> bool:
        """PDF 파일 지원 여부."""
        return self._get_extension(file_path) == ".pdf"

    def parse(self, file_path: str) -> ParsedDocument:
        """PDF 파일을 파싱하여 텍스트 추출.

        Args:
            file_path: PDF 파일 경로

        Returns:
            ParsedDocument (전체 텍스트 + 페이지별 + 섹션별)
        """
        try:
            import fitz  # PyMuPDF
        except ImportError as e:
            raise ImportError(
                "pymupdf가 설치되어 있지 않습니다. `pip install pymupdf`를 실행하세요."
            ) from e

        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"파일을 찾을 수 없습니다: {file_path}")

        logger.info("pdf_parsing", file=file_path)

        doc = fitz.open(str(path))
        pages: list[PageContent] = []
        sections: list[SectionContent] = []
        all_texts: list[str] = []

        # 첫 제목 이전에 나오는 본문("서두")도 유실 없이 섹션으로 보존
        current_section_title = "서두"
        current_section_content: list[str] = []
        current_section_page = 1  # 현재 섹션이 시작된 페이지

        for page_num, page in enumerate(doc, start=1):
            # 페이지 텍스트 추출
            page_text = page.get_text("text")
            if page_text.strip():
                pages.append(PageContent(page_number=page_num, text=page_text))
                all_texts.append(page_text)

            # 섹션 구조 추출 (폰트 크기 기반 휴리스틱)
            blocks = page.get_text("dict").get("blocks", [])
            for block in blocks:
                if block.get("type") != 0:  # 0 = 텍스트 블록
                    continue
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        text = span.get("text", "").strip()
                        font_size = span.get("size", 0)

                        if not text:
                            continue

                        if font_size >= _HEADING_FONT_SIZE_THRESHOLD and len(text) < 100:
                            # 이전 섹션 저장 (제목이 없어도 내용이 있으면 저장)
                            if current_section_content:
                                sections.append(
                                    SectionContent(
                                        title=current_section_title,
                                        content="\n".join(current_section_content),
                                        level=1,
                                        page_number=current_section_page,
                                    )
                                )
                            current_section_title = text
                            current_section_content = []
                            current_section_page = page_num
                        else:
                            current_section_content.append(text)

        # 마지막 섹션 저장
        if current_section_content:
            sections.append(
                SectionContent(
                    title=current_section_title,
                    content="\n".join(current_section_content),
                    level=1,
                    page_number=current_section_page,
                )
            )

        doc.close()

        full_content = "\n\n".join(all_texts)
        page_count = len(pages)

        logger.info("pdf_parsed", file=file_path, pages=page_count)

        return ParsedDocument(
            content=full_content,
            metadata={
                "source_file": str(path.resolve()),
                "file_type": "pdf",
                "file_name": path.name,
                "page_count": page_count,
            },
            pages=pages,
            sections=sections,
        )
