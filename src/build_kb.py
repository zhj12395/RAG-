import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import PDF_FILE, DATA_DIR, CHROMA_DB_DIR, BM25_INDEX_PATH
from src.pdf_processor import parse_pdf, save_chunks
from src.embeddings import VectorStore
from src.retriever import BM25Retriever


def build_knowledge_base():
    """构建完整知识库"""
    print("=" * 60)
    print("📚 构建 RAG 知识库")
    print("=" * 60)

    chunks_file = os.path.join(DATA_DIR, "chunks.json")

    if os.path.exists(chunks_file):
        print(f"\n📂 发现已有分块数据: {chunks_file}")
        from src.pdf_processor import load_chunks
        chunks = load_chunks(chunks_file)
        print(f"   加载了 {len(chunks)} 个文本块")
    else:
        print(f"\n📄 解析PDF文件: {PDF_FILE}")
        chunks = parse_pdf(PDF_FILE)
        save_chunks(chunks, chunks_file)
        print(f"   生成了 {len(chunks)} 个文本块")

    print(f"\n🔍 构建ChromaDB向量索引...")
    store = VectorStore()
    store.add_documents(chunks)
    print(f"   向量索引构建完成，共 {store.count()} 个文档")

    print(f"\n🔤 构建BM25关键词索引...")
    bm25 = BM25Retriever()
    bm25.build_index(chunks)
    print(f"   BM25索引构建完成")

    print(f"\n✅ 知识库构建完成！")
    print(f"\n📊 统计信息:")
    print(f"   - 文本块数量: {len(chunks)}")
    print(f"   - ChromaDB存储: {CHROMA_DB_DIR}")
    print(f"   - BM25索引: {BM25_INDEX_PATH}")

    print(f"\n🧪 测试检索...")
    test_queries = [
        "什么是无线通信？",
        "无线通信有哪些分类？",
        "如何提高通信质量？",
    ]

    from src.retriever import HybridRetriever
    hybrid = HybridRetriever(top_k=3)
    hybrid.initialize(store)

    for query in test_queries:
        results = hybrid.retrieve(query)
        print(f"\n   查询: {query}")
        for r in results:
            print(f"   → [{r['id']}] 第{r['page']}页: {r['text'][:80]}...")

    print("\n" + "=" * 60)
    print("✅ 知识库构建成功，可以启动服务了！")
    print("=" * 60)


if __name__ == "__main__":
    build_knowledge_base()
