import os
import sys
import json
import pickle
import logging
from typing import List, Dict, Any, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jieba
from rank_bm25 import BM25Okapi

from src.config import BM25_INDEX_PATH, LOGS_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(LOGS_DIR, "retriever.log"), encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def chinese_tokenize(text: str) -> List[str]:
    """中文分词处理"""
    tokens = jieba.lcut(text)
    tokens = [t.strip() for t in tokens if t.strip() and not t.isspace()]
    return tokens


class BM25Retriever:
    """BM25关键词检索器"""

    def __init__(self, index_path: str = BM25_INDEX_PATH):
        self.index_path = index_path
        self.bm25 = None
        self.chunks = []
        self._stopwords = set()

        self._load_stopwords()

    def _load_stopwords(self):
        """加载中文停用词"""
        stopwords = [
            "的", "了", "在", "是", "我", "有", "和", "就", "不", "人",
            "都", "一", "一个", "上", "也", "很", "到", "说", "要", "去",
            "你", "会", "着", "没有", "看", "好", "自己", "这", "那",
            "什么", "怎么", "如何", "吗", "呢", "啊", "吧", "请问",
            "the", "a", "an", "is", "are", "was", "were", "do", "does",
        ]
        self._stopwords = set(stopwords)

    def build_index(self, chunks: List[Dict[str, Any]]):
        """构建BM25索引"""
        self.chunks = chunks

        tokenized_corpus = []
        for chunk in chunks:
            tokens = chinese_tokenize(chunk["text"])
            tokens = [t for t in tokens if t not in self._stopwords and len(t) > 1]
            tokenized_corpus.append(tokens)

        self.bm25 = BM25Okapi(tokenized_corpus)
        self._save_index()

        logger.info(f"BM25索引构建完成，共 {len(chunks)} 个文档块")

    def _save_index(self):
        """保存BM25索引"""
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        with open(self.index_path, "wb") as f:
            pickle.dump({
                "bm25": self.bm25,
                "chunks": self.chunks
            }, f)
        logger.info(f"BM25索引已保存到: {self.index_path}")

    def load_index(self) -> bool:
        """加载BM25索引"""
        if not os.path.exists(self.index_path):
            logger.warning(f"BM25索引文件不存在: {self.index_path}")
            return False

        try:
            with open(self.index_path, "rb") as f:
                data = pickle.load(f)
            self.bm25 = data["bm25"]
            self.chunks = data["chunks"]
            logger.info(f"BM25索引加载完成，共 {len(self.chunks)} 个文档块")
            return True
        except Exception as e:
            logger.error(f"BM25索引加载失败: {e}")
            return False

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """BM25检索"""
        if not self.bm25:
            raise RuntimeError("BM25索引未构建，请先调用build_index或load_index")

        query_tokens = chinese_tokenize(query)
        query_tokens = [t for t in query_tokens if t not in self._stopwords and len(t) > 1]

        if not query_tokens:
            logger.warning(f"查询分词结果为空: {query}")
            return []

        scores = self.bm25.get_scores(query_tokens)

        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

        results = []
        for idx in ranked_indices[:top_k]:
            if scores[idx] > 0:
                chunk = self.chunks[idx]
                results.append({
                    "id": chunk["id"],
                    "text": chunk["text"],
                    "page": chunk["page"],
                    "source": chunk["source"],
                    "score": float(scores[idx]),
                })

        logger.info(f"BM25检索完成，查询'{query[:30]}...'找到{len(results)}个结果")
        return results


class HybridRetriever:
    """混合检索器：BM25 + 语义检索 + RRF融合"""

    def __init__(self, top_k: int = 5, rrf_k: int = 60):
        self.top_k = top_k
        self.rrf_k = rrf_k
        self.bm25_retriever = BM25Retriever()
        self.vector_store = None

    def initialize(self, vector_store):
        """初始化混合检索器"""
        self.vector_store = vector_store
        self.bm25_retriever.load_index()
        logger.info("混合检索器初始化完成")

    def retrieve(self, query: str) -> List[Dict[str, Any]]:
        """执行混合检索"""
        logger.info(f"执行混合检索: {query[:50]}...")

        bm25_results = self._bm25_search(query)
        semantic_results = self._semantic_search(query)

        fused_results = self._rrf_fusion(bm25_results, semantic_results)

        logger.info(f"混合检索完成，BM25: {len(bm25_results)}, 语义: {len(semantic_results)}, 融合后: {len(fused_results)}")
        return fused_results

    def _bm25_search(self, query: str) -> List[Tuple[str, float]]:
        """BM25检索，返回(id, score)列表"""
        try:
            results = self.bm25_retriever.retrieve(query, top_k=self.top_k * 2)
            return [(r["id"], r["score"]) for r in results]
        except Exception as e:
            logger.error(f"BM25检索失败: {e}")
            return []

    def _semantic_search(self, query: str) -> List[Tuple[str, float]]:
        """语义检索，返回(id, score)列表"""
        try:
            results = self.vector_store.query(query, n_results=self.top_k * 2)
            if results["ids"] and results["ids"][0]:
                ids = results["ids"][0]
                distances = results["distances"][0]
                max_dist = max(distances) if distances else 1.0
                scores = [max_dist - d for d in distances]
                return list(zip(ids, scores))
            return []
        except Exception as e:
            logger.error(f"语义检索失败: {e}")
            return []

    def _rrf_fusion(
        self,
        bm25_results: List[Tuple[str, float]],
        semantic_results: List[Tuple[str, float]]
    ) -> List[Dict[str, Any]]:
        """RRF融合排序"""
        rrf_scores = {}

        for rank, (doc_id, _) in enumerate(bm25_results):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1.0 / (self.rrf_k + rank + 1)

        for rank, (doc_id, _) in enumerate(semantic_results):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1.0 / (self.rrf_k + rank + 1)

        sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)

        results = []
        id_to_chunk = {}

        if self.vector_store:
            try:
                all_chunks = self.vector_store.get_all_chunks()
                for chunk in all_chunks:
                    id_to_chunk[chunk["id"]] = chunk
            except Exception:
                pass

        if not id_to_chunk and self.bm25_retriever.chunks:
            for chunk in self.bm25_retriever.chunks:
                id_to_chunk[chunk["id"]] = chunk

        for doc_id in sorted_ids[:self.top_k]:
            chunk = id_to_chunk.get(doc_id, {})
            results.append({
                "id": doc_id,
                "text": chunk.get("text", ""),
                "page": chunk.get("page", 0),
                "source": chunk.get("source", ""),
                "score": rrf_scores.get(doc_id, 0),
            })

        return results


if __name__ == "__main__":
    from pdf_processor import parse_pdf, save_chunks, load_chunks
    from embeddings import VectorStore

    chunks_file = os.path.join(os.path.dirname(BM25_INDEX_PATH), "..", "data", "chunks.json")

    if os.path.exists(chunks_file):
        chunks = load_chunks(chunks_file)
    else:
        chunks = parse_pdf()
        save_chunks(chunks, chunks_file)

    bm25_retriever = BM25Retriever()
    bm25_retriever.build_index(chunks)

    store = VectorStore()

    hybrid = HybridRetriever(top_k=3)
    hybrid.initialize(store)

    test_queries = [
        "什么是无线通信？",
        "无线通信有哪些分类？",
        "如何提高通信质量？",
    ]

    for query in test_queries:
        results = hybrid.retrieve(query)
        print(f"\n查询: {query}")
        for r in results:
            print(f"  [{r['id']}] p{r['page']}: {r['text'][:80]}...")
