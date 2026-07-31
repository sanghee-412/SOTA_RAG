"""프롬프트 빌더 단위 테스트."""

from __future__ import annotations

import pytest

from sota_rag.models.reranker import RankedDocument
from sota_rag.pipeline.prompt_builder import DEFAULT_SYSTEM_PROMPT, PromptBuilder
from sota_rag.retriever.vectorstore import Document


def make_ranked_doc(content: str, source_file: str = "/data/test.pdf", page: int = 1) -> RankedDocument:
    """테스트용 RankedDocument 생성."""
    doc = Document(
        content=content,
        metadata={"source_file": source_file, "page_number": page, "section_title": "테스트 섹션"},
    )
    return RankedDocument(document=doc, relevance_score=0.9, original_rank=0)


class TestPromptBuilder:
    """프롬프트 빌더 테스트."""

    @pytest.fixture
    def builder(self) -> PromptBuilder:
        return PromptBuilder()

    def test_build_messages_structure(self, builder: PromptBuilder):
        """메시지 구조 테스트."""
        docs = [make_ranked_doc("테스트 내용")]
        messages = builder.build_messages(query="테스트 질문", context_documents=docs)

        assert len(messages) >= 2
        assert messages[0]["role"] == "system"
        assert messages[-1]["role"] == "user"

    def test_system_prompt_included(self, builder: PromptBuilder):
        """시스템 프롬프트 포함 테스트."""
        docs = [make_ranked_doc("내용")]
        messages = builder.build_messages(query="질문", context_documents=docs)

        system_content = messages[0]["content"]
        assert "한국어" in system_content
        assert "출처" in system_content

    def test_context_documents_numbered(self, builder: PromptBuilder):
        """컨텍스트 문서에 [출처 N] 번호 부여 테스트."""
        docs = [
            make_ranked_doc("첫 번째 문서"),
            make_ranked_doc("두 번째 문서"),
        ]
        context = builder.format_context(docs)

        assert "[출처 1]" in context
        assert "[출처 2]" in context

    def test_context_metadata_included(self, builder: PromptBuilder):
        """컨텍스트에 메타데이터 포함 테스트."""
        docs = [make_ranked_doc("내용", source_file="/data/report.pdf", page=5)]
        context = builder.format_context(docs)

        assert "report.pdf" in context
        assert "5" in context

    def test_custom_system_prompt(self):
        """커스텀 시스템 프롬프트 테스트."""
        custom_prompt = "당신은 특별한 어시스턴트입니다."
        builder = PromptBuilder(system_prompt=custom_prompt)
        docs = [make_ranked_doc("내용")]
        messages = builder.build_messages(query="질문", context_documents=docs)

        assert messages[0]["content"] == custom_prompt

    def test_chat_history_included(self, builder: PromptBuilder):
        """대화 기록 포함 테스트."""
        history = [
            {"role": "user", "content": "이전 질문"},
            {"role": "assistant", "content": "이전 답변"},
        ]
        docs = [make_ranked_doc("내용")]
        messages = builder.build_messages(
            query="현재 질문",
            context_documents=docs,
            chat_history=history,
        )

        # system + history(2개) + user = 4개
        assert len(messages) >= 4
        # 히스토리가 시스템 다음에 위치
        assert messages[1]["role"] == "user"
        assert messages[1]["content"] == "이전 질문"

    def test_empty_documents(self, builder: PromptBuilder):
        """빈 문서 목록 처리 테스트."""
        context = builder.format_context([])
        assert len(context) > 0  # 빈 안내 문구라도 반환

    def test_query_included_in_user_message(self, builder: PromptBuilder):
        """사용자 메시지에 질문 포함 테스트."""
        docs = [make_ranked_doc("내용")]
        messages = builder.build_messages(query="특별한 질문 내용", context_documents=docs)
        user_content = messages[-1]["content"]
        assert "특별한 질문 내용" in user_content
