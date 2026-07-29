import os
import sys
import logging
from typing import List, Dict, Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import chromadb
from chromadb.config import Settings

from src.config import EMBEDDING_MODEL, CHROMA_DB_DIR, LOGS_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(LOGS_DIR, "embeddings.log"), encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class EmbeddingFunction:
    """嵌入函数封装，支持 SentenceTransformer 和 TF-IDF 降级方案"""

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        self.model = None
        self.model_name = model_name
        self._use_tfidf = False
        self._tfidf_vectorizer = None
        self._svd = None
        self._fit = False

        try:
            logger.info(f"尝试加载 SentenceTransformer 模型: {model_name}")
            os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
            logger.info("SentenceTransformer 模型加载成功")
        except Exception as e:
            logger.warning(f"SentenceTransformer 加载失败: {e}")
            logger.warning("降级使用 TF-IDF 嵌入方案（sklearn）")
            self._use_tfidf = True
            self._init_tfidf()

    def name(self) -> str:
        """ChromaDB 要求的嵌入函数名称"""
        if self._use_tfidf:
            return "tfidf_embedding"
        return self.model_name

    def _init_tfidf(self):
        """初始化 TF-IDF 嵌入"""
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD
        self._tfidf_vectorizer = TfidfVectorizer(
            max_features=512,
            ngram_range=(1, 2),
            sublinear_tf=True
        )
        self._svd = TruncatedSVD(n_components=128, random_state=42)
        logger.info("TF-IDF + SVD 嵌入方案已初始化")

    def fit(self, documents: List[str]):
        """拟合嵌入模型（TF-IDF模式需要先拟合）"""
        if self._use_tfidf and not self._fit:
            try:
                tfidf_matrix = self._tfidf_vectorizer.fit_transform(documents)
                self._svd.fit(tfidf_matrix)
                self._fit = True
                logger.info(f"TF-IDF 模型已拟合，词汇大小: {len(self._tfidf_vectorizer.vocabulary_)}")
            except Exception as e:
                logger.error(f"TF-IDF 拟合失败: {e}")
                raise

    def __call__(self, input: List[str]) -> List[List[float]]:
        """ChromaDB嵌入函数接口"""
        if self._use_tfidf:
            return self._encode_tfidf(input)
        else:
            return self._encode_transformer(input)

    def _encode_transformer(self, texts: List[str]) -> List[List[float]]:
        """使用 SentenceTransformer 编码"""
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        return embeddings.tolist()

    def _encode_tfidf(self, texts: List[str]) -> List[List[float]]:
        """使用 TF-IDF + SVD 编码"""
        if not self._fit:
            tfidf_matrix = self._tfidf_vectorizer.fit_transform(texts)
            reduced = self._svd.fit_transform(tfidf_matrix)
            self._fit = True
        else:
            tfidf_matrix = self._tfidf_vectorizer.transform(texts)
            reduced = self._svd.transform(tfidf_matrix)

        norms = np.linalg.norm(reduced, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-10)
        normalized = reduced / norms

        return normalized.tolist()

    def embed_query(self, query: str = "", input: str = "") -> List[float]:
        """嵌入单个查询（兼容 ChromaDB 不同版本的调用方式）"""
        text = query or input
        if not text:
            text = ""
        if self._use_tfidf:
            result = self._encode_tfidf([text])
        else:
            result = self._encode_transformer([text])
        return result[0]


class VectorStore:
    """ChromaDB向量存储管理"""

    def __init__(self, persist_directory: str = CHROMA_DB_DIR):
        self.persist_directory = persist_directory
        self.embedding_fn = EmbeddingFunction()

        logger.info(f"初始化ChromaDB客户端，存储路径: {persist_directory}")
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )

        self.collection = self.client.get_or_create_collection(
            name="textbook_chunks",
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"}
        )
        logger.info("ChromaDB集合初始化完成")

    def add_documents(self, chunks: List[Dict[str, Any]]):
        ids = [chunk["id"] for chunk in chunks]
        documents = [chunk["text"] for chunk in chunks]
        metadatas = [
            {
                "page": chunk["page"],
                "source": chunk["source"],
            }
            for chunk in chunks
        ]

        if hasattr(self.embedding_fn, 'fit'):
            self.embedding_fn.fit(documents)

        logger.info(f"添加 {len(chunks)} 个文档块到ChromaDB")

        batch_size = 5000
        for i in range(0, len(ids), batch_size):
            batch_ids = ids[i:i + batch_size]
            batch_docs = documents[i:i + batch_size]
            batch_meta = metadatas[i:i + batch_size]

            try:
                self.collection.upsert(
                    ids=batch_ids,
                    documents=batch_docs,
                    metadatas=batch_meta
                )
                logger.info(f"批次 {i // batch_size + 1} 添加成功: {len(batch_ids)} 个文档")
            except Exception as e:
                logger.error(f"批次 {i // batch_size + 1} 添加失败: {e}")
                raise

        logger.info(f"所有文档块添加完成，总计: {len(chunks)}")

    def query(self, query_text: str, n_results: int = 5) -> Dict[str, Any]:
        results = self.collection.query(
            query_texts=[query_text],
            n_results=n_results,
            include=["documents", "metadatas", "distances"]
        )

        if not results["ids"] or not results["ids"][0]:
            logger.warning(f"查询未找到结果: {query_text}")
            return {
                "ids": [],
                "documents": [],
                "metadatas": [],
                "distances": []
            }

        logger.info(f"查询 '{query_text[:30]}...' 找到 {len(results['ids'][0])} 个结果")
        return results

    def get_all_chunks(self) -> List[Dict[str, Any]]:
        try:
            results = self.collection.get(include=["documents", "metadatas"])
            chunks = []
            for i, doc_id in enumerate(results["ids"]):
                chunks.append({
                    "id": doc_id,
                    "text": results["documents"][i],
                    "page": results["metadatas"][i].get("page", 0),
                    "source": results["metadatas"][i].get("source", ""),
                })
            return chunks
        except Exception as e:
            logger.error(f"获取所有文档块失败: {e}")
            return []

    def count(self) -> int:
        return self.collection.count()


if __name__ == "__main__":
    from pdf_processor import parse_pdf

    chunks = parse_pdf()

    store = VectorStore()
    store.add_documents(chunks)

    test_query = "什么是无线通信？"
    results = store.query(test_query, n_results=3)

    print(f"\n测试查询: {test_query}")
    print(f"找到 {len(results['ids'][0])} 个结果:")
    for i, (doc_id, doc, meta, dist) in enumerate(zip(
        results["ids"][0], results["documents"][0],
        results["metadatas"][0], results["distances"][0]
    )):
        print(f"\n  [{i+1}] {doc_id} (距离: {dist:.4f})")
        print(f"      页码: {meta.get('page', '?')}")
        print(f"      内容: {doc[:100]}...")
