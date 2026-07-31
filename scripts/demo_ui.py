"""SOTA RAG 대화형 웹 챗봇 데모 UI (Streamlit 기반).

실행 방법:
    streamlit run scripts/demo_ui.py --server.port 8501 --server.address 0.0.0.0
"""

import requests
import streamlit as st

st.set_page_config(
    page_title="SOTA 한국어 RAG 시스템",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 SOTA 한국어 RAG 시스템")
st.caption("하이브리드 검색(Dense + Sparse) + Cross-Encoder 리랭킹 + 2-Stage 가드레일")

# 사이드바 설정
with st.sidebar:
    st.header("⚙️ 시스템 설정")
    api_url = st.text_input("RAG API URL", value="http://localhost:8080/api/v1/query")
    max_sources = st.slider("최대 참조 문서 수", min_value=1, max_value=10, value=5)
    
    st.divider()
    st.markdown("### 🔍 헬스체크")
    if st.button("서버 상태 확인"):
        try:
            res = requests.get("http://localhost:8080/readiness", timeout=5)
            if res.status_code == 200:
                st.success("🟢 API 서버 정상 동작 중")
                st.json(res.json())
            else:
                st.warning(f"🟡 서비스 상태 이상: {res.status_code}")
        except Exception as e:
            st.error(f"🔴 서버 연결 실패: {e}")

# 대화 기록 상태 관리
if "messages" not in st.session_state:
    st.session_state.messages = []

# 이전 메시지 표시
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg and msg["sources"]:
            with st.expander("📄 참조 문서 (Sources)"):
                for src in msg["sources"]:
                    st.markdown(f"**[{src.get('source_file', '문서')}]** (유사도: {src.get('relevance_score', 0):.3f})")
                    st.text(src.get("content", ""))

# 사용자 입력
if prompt := st.chat_input("질문을 입력하세요..."):
    # 사용자 메시지 추가
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 챗봇 답변 생성
    with st.chat_message("assistant"):
        with st.spinner("문서를 검색하고 답변을 생성하는 중입니다..."):
            try:
                payload = {
                    "query": prompt,
                    "max_sources": max_sources,
                }
                response = requests.post(api_url, json=payload, timeout=120)
                
                if response.status_code == 200:
                    data = response.json()
                    answer = data.get("answer", "답변을 가져오지 못했습니다.")
                    sources = data.get("sources", [])
                    guardrails = data.get("guardrails", [])

                    st.markdown(answer)

                    # 참조 문서 표출
                    if sources:
                        with st.expander("📄 참조 문서 (Sources)"):
                            for i, src in enumerate(sources, start=1):
                                st.markdown(f"**[출처 {i}] {src.get('source_file', '문서')}** (점수: {src.get('relevance_score', 0):.3f})")
                                if src.get("section_title"):
                                    st.caption(f"섹션: {src.get('section_title')}")
                                st.text(src.get("content", ""))
                                st.divider()

                    # 가드레일 요약 표출
                    if guardrails:
                        with st.expander("🛡️ 가드레일 검증 결과"):
                            for gr in guardrails:
                                status_emoji = "✅" if gr.get("action") == "pass" else "⚠️"
                                st.write(f"{status_emoji} **{gr.get('name', 'Guardrail')}**: {gr.get('reason', '')}")

                    # 세션에 저장
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                    })
                else:
                    st.error(f"오류가 발생했습니다 (HTTP {response.status_code}): {response.text}")

            except Exception as e:
                st.error(f"API 요청 실패: {e}")
