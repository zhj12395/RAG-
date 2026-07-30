"""
简易版 RAG 知识库问答 Demo (单文件)
========================================

特点:
- ✅ 单文件运行,无需复杂配置
- ✅ TF-IDF 嵌入 (不依赖 BGE 模型,无需下载大模型)
- ✅ 内存向量存储 (不依赖 ChromaDB)
- ✅ 纯 Python 检索 (BM25 + TF-IDF 余弦相似度)
- ✅ Streamlit 前后端一体 (不需要 FastAPI)
- ✅ 智谱 AI 流式生成
- ✅ 多轮对话历史

依赖:
    pip install streamlit pypdf jieba scikit-learn openai python-dotenv

使用:
    streamlit run simple_rag_demo.py
"""

import os
import sys
import json
import time
import re
import hashlib
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

import streamlit as st

# ========================================
# 📋 配置
# ========================================

DEFAULT_API_KEY = "11912a5a277b48abae8ef83b7aa9a913.tBoDv9o9auLFwDrJ"  # 你原来的Key
ZHIPU_API_URL = "https://open.bigmodel.cn/api/paas/v4"
LLM_MODEL = "glm-4-flash"

PROMPT_TEMPLATE = """请严格根据以下教材内容回答用户的问题。

教材内容：
{context}

用户问题：{question}

要求：
1. 只根据教材内容回答，不要编造信息
2. 如果教材中没有相关内容，请回答"抱歉，教材中未找到相关内容"
3. 回答要准确、简洁、有条理
4. 使用中文回答
5. 如果问题涉及上文内容（如"它""这个""简洁一点"等），请结合对话历史理解，先点明主题再回答
"""


# ========================================
# 📄 PDF 解析
# ========================================

def extract_text_from_pdf(pdf_path: str) -> List[Dict[str, Any]]:
    """从 PDF 提取文本,按页分块"""
    try:
        from pypdf import PdfReader
    except ImportError:
        st.error("请先安装 pypdf: pip install pypdf")
        return []

    reader = PdfReader(pdf_path)
    chunks = []

    for page_num, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if not text.strip():
            continue

        # 按自然段切分,再合并成 200-500 字的块
        paragraphs = [p.strip() for p in re.split(r'\n\s*\n', text) if p.strip()]
        merged = ""
        for para in paragraphs:
            if len(merged) + len(para) > 400:
                if merged:
                    chunks.append({
                        "id": hashlib.md5(f"{pdf_path}_{page_num}_{len(chunks)}".encode()).hexdigest()[:8],
                        "text": merged.strip(),
                        "page": page_num + 1,
                        "source": os.path.basename(pdf_path),
                    })
                merged = para
            else:
                merged += "\n" + para
        if merged.strip():
            chunks.append({
                "id": hashlib.md5(f"{pdf_path}_{page_num}_{len(chunks)}".encode()).hexdigest()[:8],
                "text": merged.strip(),
                "page": page_num + 1,
                "source": os.path.basename(pdf_path),
            })

    return chunks


# ========================================
# 🔍 TF-IDF 嵌入 + 检索 (替代 BGE + ChromaDB)
# ========================================

class SimpleVectorStore:
    """简易向量存储:TF-IDF + 余弦相似度"""

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.Vectorizer = TfidfVectorizer
        self.vectorizer = None
        self.tfidf_matrix = None
        self.chunks: List[Dict[str, Any]] = []

    def build(self, chunks: List[Dict[str, Any]]):
        """从文本块构建 TF-IDF 索引"""
        self.chunks = chunks
        texts = [c["text"] for c in chunks]

        self.vectorizer = self.Vectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            stop_words=None,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(texts)

    def query(self, query_text: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """语义检索:TF-IDF 余弦相似度"""
        if self.vectorizer is None:
            return []

        from sklearn.metrics.pairwise import cosine_similarity

        query_vec = self.vectorizer.transform([query_text])
        scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()

        # 取 Top-K
        top_indices = scores.argsort()[::-1][:top_k]
        results = []
        for idx in top_indices:
            chunk = self.chunks[idx].copy()
            chunk["score"] = float(scores[idx])
            results.append(chunk)
        return results


# ========================================
# 🔑 BM25 关键词检索 (简化版)
# ========================================

class SimpleBM25:
    """简易 BM25 关键词检索 (基于 jieba 分词)"""

    def __init__(self):
        self.chunks: List[Dict[str, Any]] = []
        self.tokenized_docs: List[List[str]] = []
        self.doc_lengths: List[int] = []
        self.avg_dl = 0.0
        self.word_doc_freq: Dict[str, int] = {}
        self.k1 = 1.5
        self.b = 0.75

    def _tokenize(self, text: str) -> List[str]:
        """中文分词"""
        try:
            import jieba
            tokens = jieba.lcut(text)
        except ImportError:
            # 没装 jieba 就用简单的字符切分
            tokens = list(text)
        # 过滤单字和停用词
        stopwords = {"的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一",
                     "一个", "上", "也", "很", "到", "说", "要", "去", "你", "会", "着",
                     "没有", "看", "好", "自己", "这", "那", "这个", "那个", "什么", "怎么",
                     "为什么", "吗", "呢", "啊", "吧", "对", "还", "可以", "就", "从", "被"}
        return [t for t in tokens if len(t) > 1 and t not in stopwords]

    def build(self, chunks: List[Dict[str, Any]]):
        """构建 BM25 索引"""
        self.chunks = chunks
        self.tokenized_docs = []
        self.doc_lengths = []

        for c in chunks:
            tokens = self._tokenize(c["text"])
            self.tokenized_docs.append(tokens)
            self.doc_lengths.append(len(tokens))

        self.avg_dl = sum(self.doc_lengths) / len(self.doc_lengths) if self.doc_lengths else 0

        # 计算每个词的文档频率
        for tokens in self.tokenized_docs:
            unique_tokens = set(tokens)
            for t in unique_tokens:
                self.word_doc_freq[t] = self.word_doc_freq.get(t, 0) + 1

    def query(self, query_text: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """BM25 关键词检索"""
        N = len(self.tokenized_docs)
        if N == 0:
            return []

        query_tokens = self._tokenize(query_text)
        scores = [0.0] * N

        for q_token in query_tokens:
            df = self.word_doc_freq.get(q_token, 0)
            if df == 0:
                continue
            # IDF
            import math
            idf = math.log((N - df + 0.5) / (df + 0.5) + 1.0)

            for i in range(N):
                tf = self.tokenized_docs[i].count(q_token)
                dl = self.doc_lengths[i]
                # BM25 核心公式
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * (dl / self.avg_dl if self.avg_dl > 0 else 1))
                scores[i] += idf * (numerator / denominator)

        # 取 Top-K
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        results = []
        for idx in top_indices:
            chunk = self.chunks[idx].copy()
            chunk["score"] = float(scores[idx])
            results.append(chunk)
        return results


# ========================================
# 🧬 RRF 融合排序
# ========================================

def rrf_fusion(
    bm25_results: List[Dict[str, Any]],
    tfidf_results: List[Dict[str, Any]],
    top_k: int = 5,
    k: int = 60,
) -> List[Dict[str, Any]]:
    """RRF 融合 BM25 和 TF-IDF 结果"""
    rrf_scores: Dict[str, float] = {}
    id_to_chunk: Dict[str, Dict[str, Any]] = {}

    for rank, (bm, tf) in enumerate(zip(bm25_results, tfidf_results)):
        for r, src in [(bm, "bm25"), (tf, "tfidf")]:
            cid = r["id"]
            id_to_chunk[cid] = r
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + rank + 1)

    # 按分数排序
    sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
    return [id_to_chunk[cid] for cid in sorted_ids[:top_k]]


# ========================================
# 🤖 LLM 服务 (智谱 AI)
# ========================================

@dataclass
class LLMService:
    """智谱 AI 大模型服务 (简化版)"""
    api_key: str = DEFAULT_API_KEY

    def __post_init__(self):
        self.client = None
        if self.api_key:
            try:
                from openai import OpenAI
                self.client = OpenAI(api_key=self.api_key, base_url=ZHIPU_API_URL)
            except ImportError:
                pass

    def is_available(self) -> bool:
        return self.client is not None

    def _build_messages(
        self,
        prompt: str,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> List[Dict[str, str]]:
        """构建消息列表,支持历史对话"""
        messages = [{
            "role": "system",
            "content": """你是一个专业的教材问答助手。

重要规则:
1. 仔细阅读历史对话,理解用户问题的上下文
2. 如果用户使用代词(如"它""这个""上面提到的""这项技术"),必须回看历史对话确定指代对象
3. 如果用户说"简洁一点""详细说说""再解释一下"等跟进指令,是针对上一轮回答的,需结合上一轮的主题回答
4. 如果用户问"有什么优点/缺点/应用/原理",必须结合上文确定具体主题
5. 回答时先点明主题:"根据上文提到的XX,其优点是..."
6. 只使用教材提供的内容回答,不要编造信息"""
        }]

        if history:
            for msg in history[-6:]:
                if msg.get("content"):
                    messages.append({
                        "role": msg.get("role", "user"),
                        "content": msg["content"]
                    })

        messages.append({"role": "user", "content": prompt})
        return messages

    def generate_stream(
        self,
        question: str,
        contexts: List[Dict[str, Any]],
        history: Optional[List[Dict[str, str]]] = None,
    ):
        """流式生成回答"""
        # 组装上下文
        context_parts = []
        for ctx in contexts:
            context_parts.append(
                f"[来源:{ctx.get('source','教材')} 第{ctx.get('page','?')}页] {ctx.get('text','')[:300]}"
            )
        context_text = "\n\n".join(context_parts) if context_parts else "(无相关教材内容)"
        prompt = PROMPT_TEMPLATE.format(context=context_text, question=question)

        # 提取来源
        sources = []
        seen = set()
        for ctx in contexts:
            key = f"{ctx['source']}_{ctx['page']}"
            if key not in seen:
                seen.add(key)
                snippet = ctx["text"][:120] + "..." if len(ctx["text"]) > 120 else ctx["text"]
                sources.append({"source": ctx["source"], "page": ctx["page"], "snippet": snippet})

        yield {"type": "sources", "data": sources}

        # LLM 不可用时返回降级回答
        if not self.client:
            fallback = f"(降级模式:LLM不可用,返回最相关片段)\n\n根据教材第{contexts[0]['page']}页内容:\n{contexts[0]['text'][:400]}"
            for i in range(0, len(fallback), 5):
                yield {"type": "text", "data": fallback[i:i+5]}
            yield {"type": "done", "data": None}
            return

        try:
            messages = self._build_messages(prompt, history)
            stream = self.client.chat.completions.create(
                model=LLM_MODEL,
                messages=messages,
                max_tokens=2048,
                temperature=0.7,
                stream=True,
            )
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield {"type": "text", "data": chunk.choices[0].delta.content}
            yield {"type": "done", "data": None}
        except Exception as e:
            yield {"type": "error", "data": f"LLM调用失败: {str(e)}"}


# ========================================
# 🖥️ Streamlit 前端
# ========================================

def build_history(messages: List[Dict[str, Any]], max_turns: int = 3) -> List[Dict[str, str]]:
    """从会话状态构建历史对话"""
    history = []
    for msg in messages[-(max_turns * 2):]:
        if msg.get("role") in ("user", "assistant") and msg.get("content"):
            history.append({"role": msg["role"], "content": msg["content"]})
    return history


def build_retrieval_query(question: str, history: List[Dict[str, str]] = None) -> str:
    """查询改写:跟进问题合并上一轮主题"""
    if not history or len(question) > 15:
        return question
    for msg in reversed(history):
        if msg.get("role") == "user":
            enhanced = f"{msg['content']} {question}"
            return enhanced
    return question


def main():
    st.set_page_config(
        page_title="简易版 RAG 问答 Demo",
        page_icon="🎯",
        layout="wide",
    )

    st.title("🎯 简易版 RAG 知识库问答 Demo")
    st.markdown("单文件运行 · TF-IDF + BM25 + 智谱 AI · 无需 ChromaDB/BGE 大模型")

    # ---- 初始化会话状态 ----
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "bm25" not in st.session_state:
        st.session_state.bm25 = None
    if "llm" not in st.session_state:
        st.session_state.llm = LLMService()
    if "kb_built" not in st.session_state:
        st.session_state.kb_built = False

    # ---- 侧边栏 ----
    with st.sidebar:
        st.header("⚙️ 设置")

        api_key_input = st.text_input(
            "智谱 AI API Key",
            value=DEFAULT_API_KEY,
            type="password",
            help="留空使用降级模式(只返回检索结果)",
        )
        if st.button("🔄 更新 API Key"):
            st.session_state.llm = LLMService(api_key=api_key_input if api_key_input else DEFAULT_API_KEY)
            st.success("已更新")

        st.divider()

        st.subheader("📚 构建知识库")
        uploaded_file = st.file_uploader("上传 PDF 教材", type=["pdf"])
        if uploaded_file:
            if st.button("🔨 开始构建知识库", type="primary"):
                with st.spinner("正在解析 PDF..."):
                    # 保存临时文件
                    tmp_path = f"_tmp_{uploaded_file.name}"
                    with open(tmp_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())

                    chunks = extract_text_from_pdf(tmp_path)
                    if not chunks:
                        st.error("PDF 解析失败,请检查文件")
                    else:
                        # 构建索引
                        vs = SimpleVectorStore()
                        vs.build(chunks)
                        bm = SimpleBM25()
                        bm.build(chunks)

                        st.session_state.vector_store = vs
                        st.session_state.bm25 = bm
                        st.session_state.kb_built = True

                        try:
                            os.remove(tmp_path)
                        except:
                            pass

                        st.success(f"✅ 知识库构建完成!共 {len(chunks)} 个文本块")

        # 快速示例:使用项目自带 PDF
        project_pdf = os.path.join(os.path.dirname(os.path.dirname(__file__)), "智能无线通信.pdf")
        if os.path.exists(project_pdf):
            st.divider()
            st.subheader("📂 使用项目 PDF")
            st.caption(f"检测到:智能无线通信.pdf")
            if st.button("🔨 用项目PDF构建知识库", key="build_project"):
                with st.spinner("正在解析 PDF 并构建索引..."):
                    chunks = extract_text_from_pdf(project_pdf)
                    vs = SimpleVectorStore()
                    vs.build(chunks)
                    bm = SimpleBM25()
                    bm.build(chunks)
                    st.session_state.vector_store = vs
                    st.session_state.bm25 = bm
                    st.session_state.kb_built = True
                    st.success(f"✅ 完成!共 {len(chunks)} 个文本块")

        st.divider()
        st.subheader("📜 历史记录")
        if st.button("🗑️ 清空对话"):
            st.session_state.messages = []
            st.success("已清空")

        if st.session_state.llm.is_available():
            st.success("✅ LLM 服务已连接")
        else:
            st.warning("⚠️ LLM 不可用,将使用降级模式")

    # ---- 对话区域 ----
    chat_container = st.container()

    with chat_container:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("sources"):
                    with st.expander("📎 引用来源"):
                        for i, src in enumerate(msg["sources"], 1):
                            st.markdown(f"**{i}. {src['source']} 第{src['page']}页**")
                            st.caption(f"> {src['snippet']}")

    # ---- 用户输入 ----
    user_input = st.chat_input("请输入你的问题...")

    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})

        with chat_container:
            with st.chat_message("user"):
                st.markdown(user_input)

            with st.chat_message("assistant"):
                if not st.session_state.kb_built:
                    st.error("⚠️ 请先在侧边栏上传 PDF 并构建知识库!")
                else:
                    # 构建历史
                    history = build_history(st.session_state.messages[:-1])
                    retrieval_query = build_retrieval_query(user_input, history)

                    # 混合检索
                    with st.spinner("🔍 正在检索教材..."):
                        bm25_res = st.session_state.bm25.query(retrieval_query, top_k=10)
                        tfidf_res = st.session_state.vector_store.query(retrieval_query, top_k=10)
                        results = rrf_fusion(bm25_res, tfidf_res, top_k=5)

                    answer_placeholder = st.empty()
                    sources_placeholder = st.container()

                    full_answer = ""
                    sources = []
                    start_time = time.time()

                    # 流式生成
                    with st.spinner("🤔 正在思考..."):
                        for event in st.session_state.llm.generate_stream(user_input, results, history):
                            if event["type"] == "sources":
                                sources = event["data"]
                            elif event["type"] == "text":
                                full_answer += event["data"]
                                answer_placeholder.markdown(full_answer + "▌")
                            elif event["type"] == "error":
                                full_answer = event["data"]
                                answer_placeholder.markdown(full_answer)
                                break
                            elif event["type"] == "done":
                                break

                    answer_placeholder.markdown(full_answer)

                    processing_time = round(time.time() - start_time, 2)
                    st.caption(f"⏱️ 处理耗时: {processing_time}秒")

                    if sources:
                        with sources_placeholder:
                            with st.expander("📎 引用来源"):
                                for i, src in enumerate(sources, 1):
                                    st.markdown(f"**{i}. {src['source']} 第{src['page']}页**")
                                    st.caption(f"> {src['snippet']}")

                    # 保存到历史
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": full_answer,
                        "sources": sources,
                    })


if __name__ == "__main__":
    main()
