import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "src", "data")
KB_DIR = os.path.join(BASE_DIR, "src", "knowledge_base")
LOGS_DIR = os.path.join(BASE_DIR, "src", "logs")

PDF_FILE = os.path.join(BASE_DIR, "智能无线通信.pdf")

CHROMA_DB_DIR = os.path.join(KB_DIR, "chroma_db")
BM25_INDEX_PATH = os.path.join(KB_DIR, "bm25_index.pkl")

EMBEDDING_MODEL = "BAAI/bge-large-zh-v1.5"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

TOP_K = 5
RRF_K = 60

ZHIPU_API_KEY = os.environ.get("ZHIPU_API_KEY", "11912a5a277b48abae8ef83b7aa9a913.tBoDv9o9auLFwDrJ")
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
5. 如果问题涉及上文内容（如"它""这个""简洁一点"等），请结合对话历史理解，先点明主题再回答"""
