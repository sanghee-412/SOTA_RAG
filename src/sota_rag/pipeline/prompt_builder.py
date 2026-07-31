"""RAG 프롬프트 빌더.

시스템 프롬프트, 컨텍스트 주입, 질문 포맷팅을 관리.
Qwen2.5-32B-Instruct 특화 프롬프트 최적화 포함.

주의: Qwen 계열 모델은 한국어/중국어 혼입 경향이 있으므로
      시스템 프롬프트에 "반드시 한국어로만 답변" 명시.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sota_rag.utils.logging import get_logger

if TYPE_CHECKING:
    from sota_rag.models.reranker import RankedDocument

logger = get_logger(__name__)

# 시스템 프롬프트 (Qwen2.5-32B-Instruct 최적화)
DEFAULT_SYSTEM_PROMPT = """당신은 사내 문서 검색 시스템의 AI 어시스턴트입니다.

## 핵심 지침
1. 반드시 한국어로만 답변하십시오. 중국어나 영어를 혼용하지 마십시오.
2. 제공된 컨텍스트 문서만을 기반으로 답변하십시오.
3. 참조 문서를 꼼꼼히 확인하여 질문과 관련된 내용이 있으면 그 내용을 근거로 답변하고,
   실제로 사용한 문서를 [출처 N] 형식으로 인용하십시오.
4. 참조 문서 전체를 확인해도 질문과 관련된 내용이 전혀 없는 경우(예: 인사말, 잡담, 문서와
   무관한 질문)에만 억지로 문서를 끌어다 붙이지 말고 "제공된 문서에서 해당 정보를 찾을 수
   없습니다"라고 답변하고, 이 경우 [출처 N]을 붙이지 마십시오.
5. 추측이나 개인적 견해를 포함하지 마십시오.
6. 답변은 명확하고 간결하게 작성하십시오."""


class PromptBuilder:
    """RAG 프롬프트 빌더.

    OpenAI 메시지 형식으로 시스템 프롬프트 + 컨텍스트 + 사용자 질문 구성.
    """

    def __init__(self, system_prompt: str | None = None) -> None:
        """
        Args:
            system_prompt: 커스텀 시스템 프롬프트 (None이면 DEFAULT_SYSTEM_PROMPT 사용)
        """
        self._system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT

    def format_context(self, documents: list["RankedDocument"]) -> str:
        """문서 목록을 컨텍스트 문자열로 포맷팅.

        각 문서에 [출처 N] 태그 부여 → 인용 검증과 연동.

        Args:
            documents: RankedDocument 리스트

        Returns:
            포맷팅된 컨텍스트 문자열
        """
        if not documents:
            return "참조 문서가 없습니다."

        parts = []
        for i, ranked_doc in enumerate(documents, start=1):
            doc = ranked_doc.document
            source = doc.metadata.get("source_file", "알 수 없는 파일")
            page = doc.metadata.get("page_number", "")
            section = doc.metadata.get("section_title", "")

            # 출처 정보 구성
            source_info = f"파일: {source}"
            if page:
                source_info += f" | 페이지: {page}"
            if section:
                source_info += f" | 섹션: {section}"

            part = (
                f"--- [출처 {i}] ---\n"
                f"[{source_info}]\n"
                f"{doc.content}"
            )
            parts.append(part)

        return "\n\n".join(parts)

    def format_user_message(self, query: str, context: str) -> str:
        """사용자 메시지 포맷팅.

        컨텍스트와 질문을 명확히 구분하여 LLM이 혼동하지 않도록 구성.

        Args:
            query: 사용자 질문
            context: 포맷팅된 컨텍스트 문자열

        Returns:
            포맷팅된 사용자 메시지
        """
        return (
            f"## 참조 문서\n\n"
            f"{context}\n\n"
            f"---\n\n"
            f"## 질문\n\n"
            f"{query}\n\n"
            f"위 참조 문서 중 질문과 관련된 내용이 있다면 그것을 기반으로 답변하고, "
            f"실제로 사용한 문서만 [출처 N] 형식으로 명시해주세요. "
            f"관련된 문서가 없다면 억지로 인용하지 말고 정보를 찾을 수 없다고 답변해주세요."
        )

    def build_messages(
        self,
        query: str,
        context_documents: list["RankedDocument"],
        system_prompt: str | None = None,
        chat_history: list[dict] | None = None,
    ) -> list[dict]:
        """OpenAI 메시지 형식으로 프롬프트 구성.

        Args:
            query: 사용자 쿼리
            context_documents: 리랭킹된 문서 리스트
            system_prompt: 커스텀 시스템 프롬프트 (None이면 기본 사용)
            chat_history: 이전 대화 기록 [{"role": "...", "content": "..."}]

        Returns:
            OpenAI 메시지 형식 리스트:
            [
                {"role": "system", "content": "...시스템 프롬프트..."},
                {"role": "user", "content": "...이전 대화...", ...},  # 히스토리
                {"role": "user", "content": "...컨텍스트 + 질문..."}
            ]
        """
        messages = []

        # 1. 시스템 프롬프트
        messages.append({
            "role": "system",
            "content": system_prompt or self._system_prompt,
        })

        # 2. 이전 대화 기록 (있는 경우)
        if chat_history:
            messages.extend(chat_history)

        # 3. 컨텍스트 + 현재 질문
        context = self.format_context(context_documents)
        user_message = self.format_user_message(query, context)
        messages.append({
            "role": "user",
            "content": user_message,
        })

        logger.debug(
            "prompt_built",
            num_docs=len(context_documents),
            history_len=len(chat_history) if chat_history else 0,
        )

        return messages
