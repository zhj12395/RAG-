import os
import sys
import json
import time
import requests
from typing import List, Dict, Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
from datetime import datetime

API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8001")
HISTORY_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "data", "chat_history.json")


def init_session_state():
    """初始化会话状态"""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "history" not in st.session_state:
        st.session_state.history = load_history()
    if "api_available" not in st.session_state:
        st.session_state.api_available = False


def load_history() -> List[Dict[str, Any]]:
    """加载历史记录"""
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return []


def save_history(history: List[Dict[str, Any]]):
    """保存历史记录"""
    os.makedirs(os.path.dirname(HISTORY_FILE), exist_ok=True)
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


def check_api() -> bool:
    """检查API是否可用"""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=3)
        if response.status_code == 200:
            data = response.json()
            return data.get("status") == "ok"
    except Exception:
        pass
    return False


def build_history(messages: List[Dict[str, Any]], max_turns: int = 3) -> List[Dict[str, str]]:
    """从会话状态构建历史对话（取最近 max_turns 轮）"""
    history = []
    recent = messages[-(max_turns * 2):]
    for msg in recent:
        role = msg.get("role")
        content = msg.get("content", "")
        if role in ("user", "assistant") and content:
            history.append({"role": role, "content": content})
    return history


def ask_api_stream(question: str, history: List[Dict[str, str]]):
    """调用流式问答API，生成器逐块产出"""
    try:
        response = requests.post(
            f"{API_BASE_URL}/ask/stream",
            json={"question": question, "top_k": 5, "history": history},
            stream=True,
            timeout=120
        )
        if response.status_code != 200:
            yield {"type": "error", "data": f"API错误: {response.status_code} - {response.text}"}
            return

        buffer = ""
        for chunk in response.iter_content(chunk_size=None, decode_unicode=True):
            if not chunk:
                continue
            buffer += chunk
            while "\n\n" in buffer:
                event_str, buffer = buffer.split("\n\n", 1)
                for line in event_str.split("\n"):
                    if line.startswith("data: "):
                        try:
                            event = json.loads(line[6:])
                            yield event
                        except json.JSONDecodeError:
                            continue
    except requests.exceptions.Timeout:
        yield {"type": "error", "data": "⏱️ 请求超时，请稍后重试"}
    except requests.exceptions.ConnectionError:
        yield {"type": "error", "data": "🔌 无法连接到后端服务，请确保 FastAPI 服务已启动"}
    except Exception as e:
        yield {"type": "error", "data": f"❌ 请求出错: {str(e)}"}


def main():
    st.set_page_config(
        page_title="智能无线通信教材问答系统",
        page_icon="📚",
        layout="wide",
    )

    init_session_state()

    st.title("📚 智能无线通信教材问答系统")
    st.markdown("基于 RAG（检索增强生成）的教材智能问答助手")

    with st.sidebar:
        st.header("⚙️ 系统设置")

        api_status = st.empty()
        if check_api():
            api_status.success("✅ 后端服务已连接")
            st.session_state.api_available = True
        else:
            api_status.warning("⚠️ 后端服务未连接")
            st.session_state.api_available = False

        st.divider()

        st.subheader("📖 使用说明")
        st.markdown("""
        1. 确保后端 FastAPI 服务已启动
        2. 在输入框中输入你的问题
        3. 点击"提问"按钮获取回答
        4. 查看回答下方的引用来源
        """)

        st.divider()

        st.subheader("🔍 示例问题")
        example_questions = [
            "什么是无线通信？",
            "无线通信有哪些分类？",
            "如何提高通信质量？",
            "什么是信道编码？",
            "OFDM技术是什么？",
        ]
        for q in example_questions:
            if st.button(q, key=f"example_{q}"):
                st.session_state.current_question = q

        st.divider()

        st.subheader("📜 历史记录")
        if st.button("🗑️ 清空历史"):
            st.session_state.messages = []
            st.session_state.history = []
            save_history([])
            st.success("历史记录已清空")

        if st.session_state.history:
            for i, record in enumerate(reversed(st.session_state.history[-20:])):
                with st.expander(f"Q{i+1}: {record['question'][:30]}..."):
                    st.markdown(f"**问题:** {record['question']}")
                    st.markdown(f"**回答:** {record['answer'][:200]}...")
                    if record.get("sources"):
                        st.markdown("**来源:**")
                        for src in record["sources"]:
                            st.caption(f"  - {src.get('source', '?')} 第{src.get('page', '?')}页")

    st.subheader("💬 问答对话")

    chat_container = st.container()

    with chat_container:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("sources"):
                    with st.expander("📎 引用来源"):
                        for i, src in enumerate(msg["sources"], 1):
                            st.markdown(f"**{i}. {src.get('source', '教材')} 第{src.get('page', '?')}页**")
                            st.caption(f"> {src.get('snippet', '')}")
                if msg["role"] == "assistant" and msg.get("processing_time"):
                    st.caption(f"⏱️ 处理耗时: {msg['processing_time']}秒")

    col1, col2 = st.columns([4, 1])

    with col1:
        user_input = st.chat_input("请输入你的问题...", key="user_question")

        if user_input:
            question = user_input
        elif "current_question" in st.session_state:
            question = st.session_state.pop("current_question")
        else:
            question = None

        if question:
            st.session_state.messages.append({
                "role": "user",
                "content": question
            })

            with chat_container:
                with st.chat_message("user"):
                    st.markdown(question)

                with st.chat_message("assistant"):
                    history = build_history(st.session_state.messages[:-1], max_turns=3)

                    answer_placeholder = st.empty()
                    sources_placeholder = st.container()

                    full_answer = ""
                    sources = []
                    start_time = time.time()

                    with st.spinner("🤔 正在思考中..."):
                        for event in ask_api_stream(question, history):
                            if event["type"] == "sources":
                                sources = event["data"]
                            elif event["type"] == "text":
                                full_answer += event["data"]
                                answer_placeholder.markdown(full_answer + "▌")
                            elif event["type"] == "error":
                                full_answer = event["data"]
                                answer_placeholder.markdown(full_answer)
                            elif event["type"] == "done":
                                break

                    answer_placeholder.markdown(full_answer)

                    processing_time = round(time.time() - start_time, 2)

                    if sources:
                        with sources_placeholder:
                            with st.expander("📎 引用来源"):
                                for i, src in enumerate(sources, 1):
                                    st.markdown(f"**{i}. {src.get('source', '教材')} 第{src.get('page', '?')}页**")
                                    st.caption(f"> {src.get('snippet', '')}")

                    st.caption(f"⏱️ 处理耗时: {processing_time}秒")

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": full_answer,
                        "sources": sources,
                        "processing_time": processing_time
                    })

                    st.session_state.history.append({
                        "question": question,
                        "answer": full_answer,
                        "sources": sources,
                        "timestamp": datetime.now().isoformat()
                    })
                    save_history(st.session_state.history)

    with col2:
        if st.button("🔄 刷新页面"):
            st.rerun()


if __name__ == "__main__":
    main()
