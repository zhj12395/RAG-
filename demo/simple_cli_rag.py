"""
命令行版 RAG Demo (极简版)
============================

特点:
- ✅ 纯命令行,无 Web 界面
- ✅ 300 行代码实现完整 RAG
- ✅ 同上:TF-IDF + BM25 + RRF + 智谱 AI

使用:
    # 1. 确保 PDF 在项目根目录(或修改 PDF_PATH)
    # 2. 运行:
    python simple_cli_rag.py

    # 直接交互式提问
    >>> 什么是OFDM?
    >>> 它有什么优点?
    >>> exit
"""

import os
import sys
import re
import json
import time
import math
import hashlib
from typing import List, Dict, Any, Optional

# ========================================
# 配置
# ========================================

PDF_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "智能无线通信.pdf")
ZHIPU_API_KEY = "11912a5a277b48abae8ef83b7aa9a913.tBoDv9o9auLFwDrJ"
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
# 颜色输出 (命令行)
# ========================================

class C:
    R = "\033[91m"  # 红
    G = "\033[92m"  # 绿
    Y = "\033[93m"  # 黄
    B = "\033[94m"  # 蓝
    M = "\033[95m"  # 紫
    C = "\033[96m"  # 青
    W = "\033[97m"  # 白
    BOLD = "\033[1m"
    END = "\033[0m"


def col(text: str, color: str) -> str:
    return f"{color}{text}{C.END}"


# ========================================
# PDF 解析
# ========================================

def extract_text_from_pdf(pdf_path: str) -> List[Dict[str, Any]]:
    """PDF 提取文本并分块"""
    print(col(f"[*] 正在解析 PDF: {pdf_path}", C.B))
    try:
        from pypdf import PdfReader
    except ImportError:
        print(col("✗ 请先安装 pypdf: pip install pypdf", C.R))
        sys.exit(1)

    reader = PdfReader(pdf_path)
    chunks = []

    for page_num, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if not text.strip():
            continue

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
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

    print(col(f"[✓] 共提取 {len(chunks)} 个文本块", C.G))
    return chunks


# ========================================
# TF-IDF 检索
# ========================================

class TFIDFRetriever:
    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        self.V = TfidfVectorizer
        self.cos = cosine_similarity
        self.vectorizer = None
        self.matrix = None
        self.chunks = []

    def build(self, chunks):
        self.chunks = chunks
        texts = [c["text"] for c in chunks]
        self.vectorizer = self.V(max_features=5000, ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(texts)

    def query(self, q, top_k=10):
        if not self.vectorizer:
            return []
        qv = self.vectorizer.transform([q])
        scores = self.cos(qv, self.matrix).flatten()
        top_idx = scores.argsort()[::-1][:top_k]
        results = []
        for idx in top_idx:
            c = self.chunks[idx].copy()
            c["score"] = float(scores[idx])
            results.append(c)
        return results


# ========================================
# BM25 检索
# ========================================

class BM25Retriever:
    def __init__(self):
        self.chunks = []
        self.docs_tokens = []
        self.doc_lens = []
        self.avg_dl = 0
        self.doc_freq = {}
        self.k1 = 1.5
        self.b = 0.75
        self.stop = {"的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一",
                     "一个", "上", "也", "很", "到", "说", "要", "去", "你", "会", "着",
                     "没有", "看", "好", "自己", "这", "那", "这个", "那个", "什么", "怎么",
                     "为什么", "吗", "呢", "啊", "吧", "对", "还", "可以"}

    def _tok(self, text):
        try:
            import jieba
            tokens = jieba.lcut(text)
        except ImportError:
            tokens = list(text)
        return [t for t in tokens if len(t) > 1 and t not in self.stop]

    def build(self, chunks):
        self.chunks = chunks
        self.docs_tokens = []
        self.doc_lens = []
        for c in chunks:
            toks = self._tok(c["text"])
            self.docs_tokens.append(toks)
            self.doc_lens.append(len(toks))
        self.avg_dl = sum(self.doc_lens) / len(self.doc_lens) if self.doc_lens else 0
        for toks in self.docs_tokens:
            for t in set(toks):
                self.doc_freq[t] = self.doc_freq.get(t, 0) + 1

    def query(self, q, top_k=10):
        N = len(self.docs_tokens)
        if N == 0:
            return []
        qtoks = self._tok(q)
        scores = [0.0] * N
        for qt in qtoks:
            df = self.doc_freq.get(qt, 0)
            if df == 0:
                continue
            idf = math.log((N - df + 0.5) / (df + 0.5) + 1.0)
            for i in range(N):
                tf = self.docs_tokens[i].count(qt)
                dl = self.doc_lens[i]
                num = tf * (self.k1 + 1)
                den = tf + self.k1 * (1 - self.b + self.b * (dl / self.avg_dl if self.avg_dl > 0 else 1))
                scores[i] += idf * (num / den)
        top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        results = []
        for idx in top_idx:
            c = self.chunks[idx].copy()
            c["score"] = float(scores[idx])
            results.append(c)
        return results


# ========================================
# RRF 融合
# ========================================

def rrf(bm25_res, tfidf_res, top_k=5, k=60):
    rrf_s = {}
    id_map = {}
    for rank, (b, t) in enumerate(zip(bm25_res, tfidf_res)):
        for r in [b, t]:
            cid = r["id"]
            id_map[cid] = r
            rrf_s[cid] = rrf_s.get(cid, 0.0) + 1.0 / (k + rank + 1)
    sorted_ids = sorted(rrf_s.keys(), key=lambda x: rrf_s[x], reverse=True)
    return [id_map[cid] for cid in sorted_ids[:top_k]]


# ========================================
# 查询改写 (多轮对话)
# ========================================

def rewrite_query(question, history):
    if not history or len(question) > 15:
        return question
    for msg in reversed(history):
        if msg.get("role") == "user":
            enhanced = f"{msg['content']} {question}"
            print(col(f"  ↳ 查询改写: {question} → {enhanced}", C.Y))
            return enhanced
    return question


# ========================================
# LLM 服务
# ========================================

class LLMClient:
    def __init__(self):
        self.client = None
        if ZHIPU_API_KEY:
            try:
                from openai import OpenAI
                self.client = OpenAI(api_key=ZHIPU_API_KEY, base_url=ZHIPU_API_URL)
                print(col("[✓] LLM 服务已连接", C.G))
            except ImportError:
                print(col("[!] openai 库未安装,将使用降级模式", C.Y))
        else:
            print(col("[!] API Key 未配置,将使用降级模式", C.Y))

    def available(self):
        return self.client is not None

    def _messages(self, prompt, history):
        msgs = [{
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
            for m in history[-6:]:
                if m.get("content"):
                    msgs.append({"role": m.get("role", "user"), "content": m["content"]})
        msgs.append({"role": "user", "content": prompt})
        return msgs

    def generate(self, question, contexts, history, stream=True):
        # 组装上下文
        ctx_parts = []
        for c in contexts:
            ctx_parts.append(f"[来源:{c['source']} 第{c['page']}页] {c['text'][:300]}")
        ctx_str = "\n\n".join(ctx_parts) if ctx_parts else "(无相关教材内容)"
        prompt = PROMPT_TEMPLATE.format(context=ctx_str, question=question)

        # 提取来源
        sources = []
        seen = set()
        for c in contexts:
            k = f"{c['source']}_{c['page']}"
            if k not in seen:
                seen.add(k)
                sn = c["text"][:120] + "..." if len(c["text"]) > 120 else c["text"]
                sources.append({"source": c["source"], "page": c["page"], "snippet": sn})

        # 打印来源
        print(col("\n📎 引用来源:", C.M))
        for i, s in enumerate(sources, 1):
            print(f"  {col(i, C.BOLD)}. {col(s['source'], C.C)} {col(f'第{s[\"page\"]}页', C.Y)}")
            print(f"     {s['snippet'][:80]}...")
        print()

        # 降级模式
        if not self.client:
            print(col("🤖 回答(降级模式):", C.BOLD))
            ans = f"\n根据教材第{contexts[0]['page']}页内容:\n{contexts[0]['text'][:500]}"
            for i in range(0, len(ans), 3):
                print(ans[i:i+3], end="", flush=True)
                time.sleep(0.005)
            print("\n")
            return ans, sources

        # 流式生成
        print(col(f"🤖 AI 回答:", C.BOLD))
        msgs = self._messages(prompt, history)
        try:
            if stream:
                st = self.client.chat.completions.create(
                    model=LLM_MODEL, messages=msgs,
                    max_tokens=2048, temperature=0.7, stream=True
                )
                full = ""
                for chunk in st:
                    if chunk.choices and chunk.choices[0].delta.content:
                        d = chunk.choices[0].delta.content
                        full += d
                        print(col(d, C.G), end="", flush=True)
                print("\n")
                return full, sources
            else:
                resp = self.client.chat.completions.create(
                    model=LLM_MODEL, messages=msgs,
                    max_tokens=2048, temperature=0.7
                )
                ans = resp.choices[0].message.content
                print(col(ans, C.G) + "\n")
                return ans, sources
        except Exception as e:
            print(col(f"\n✗ LLM 调用失败: {e}", C.R) + "\n")
            return f"[LLM调用失败] {e}", sources


# ========================================
# 主程序
# ========================================

def main():
    print(col("=" * 60, C.BOLD))
    print(col("🎯 简易版 RAG 问答系统 (命令行版)", C.BOLD + C.C))
    print(col("=" * 60, C.BOLD))

    # 1. 检查 PDF
    if not os.path.exists(PDF_PATH):
        print(col(f"✗ 找不到 PDF: {PDF_PATH}", C.R))
        print(col("  请修改脚本中 PDF_PATH 为你的 PDF 路径", C.Y))
        sys.exit(1)

    # 2. 解析并构建索引
    chunks = extract_text_from_pdf(PDF_PATH)
    if not chunks:
        print(col("✗ PDF 解析失败", C.R))
        sys.exit(1)

    print(col("[*] 正在构建索引...", C.B))
    tf = TFIDFRetriever()
    tf.build(chunks)
    bm = BM25Retriever()
    bm.build(chunks)
    print(col("[✓] 索引构建完成!", C.G))

    # 3. 初始化 LLM
    llm = LLMClient()

    # 4. 交互式对话
    history = []
    print()
    print(col(f"📚 请提问 (输入 exit 退出)", C.BOLD + C.Y))

    while True:
        try:
            q = input(col("\n>>> ", C.BOLD + C.R)).strip()
        except (KeyboardInterrupt, EOFError):
            print(col("\n👋 再见!", C.B))
            break

        if not q:
            continue
        if q.lower() in ("exit", "quit", "q"):
            print(col("👋 再见!", C.B))
            break

        t0 = time.time()

        # 查询改写
        rq = rewrite_query(q, history)

        # 混合检索
        print(col(f"  ↳ 正在检索...", C.B), end="", flush=True)
        bm25_res = bm.query(rq, top_k=10)
        tfidf_res = tf.query(rq, top_k=10)
        results = rrf(bm25_res, tfidf_res, top_k=5)
        print(col(f" 找到 {len(results)} 个相关文本块", C.G))

        # 生成回答
        ans, sources = llm.generate(q, results, history, stream=True)

        # 耗时
        dt = round(time.time() - t0, 2)
        print(col(f"⏱️  耗时: {dt}秒", C.C))

        # 保存历史
        history.append({"role": "user", "content": q})
        history.append({"role": "assistant", "content": ans})
        if len(history) > 20:  # 只保留最近10轮
            history = history[-20:]


if __name__ == "__main__":
    main()
