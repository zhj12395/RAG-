import os
import sys
import time
import logging
from typing import List, Dict, Any, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional, List, Dict

from src.config import CHROMA_DB_DIR, BM25_INDEX_PATH, LOGS_DIR
from src.embeddings import VectorStore
from src.retriever import HybridRetriever
from src.llm_service import LLMService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(LOGS_DIR, "api.log"), encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

app = FastAPI(title="智能无线通信教材问答系统", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

vector_store: Optional[VectorStore] = None
hybrid_retriever: Optional[HybridRetriever] = None
llm_service: Optional[LLMService] = None


class AskRequest(BaseModel):
    question: str
    top_k: int = 5
    history: Optional[List[Dict[str, str]]] = None


class SourceInfo(BaseModel):
    source: str
    page: int
    snippet: str


class AskResponse(BaseModel):
    answer: str
    sources: List[SourceInfo]
    question: str
    processing_time: float


class HealthResponse(BaseModel):
    status: str
    vector_store_loaded: bool
    bm25_loaded: bool
    llm_available: bool


@app.on_event("startup")
async def startup_event():
    """启动时初始化服务"""
    global vector_store, hybrid_retriever, llm_service

    logger.info("正在初始化服务...")

    try:
        vector_store = VectorStore()
        logger.info(f"ChromaDB加载完成，共 {vector_store.count()} 个文档")
    except Exception as e:
        logger.error(f"ChromaDB加载失败: {e}")
        vector_store = None

    try:
        hybrid_retriever = HybridRetriever()
        if vector_store:
            hybrid_retriever.initialize(vector_store)
        logger.info("混合检索器初始化完成")
    except Exception as e:
        logger.error(f"混合检索器初始化失败: {e}")
        hybrid_retriever = None

    try:
        llm_service = LLMService()
        logger.info(f"LLM服务初始化完成，可用: {llm_service.client is not None}")
    except Exception as e:
        logger.error(f"LLM服务初始化失败: {e}")
        llm_service = None

    logger.info("服务初始化完成")


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """健康检查"""
    return HealthResponse(
        status="ok",
        vector_store_loaded=vector_store is not None,
        bm25_loaded=hybrid_retriever is not None,
        llm_available=llm_service is not None and llm_service.client is not None,
    )


@app.post("/ask", response_model=AskResponse)
async def ask_question(request: AskRequest):
    """问答接口"""
    start_time = time.time()
    question = request.question.strip()

    if not question:
        raise HTTPException(status_code=400, detail="问题不能为空")

    logger.info(f"收到问题: {question}")

    if not hybrid_retriever:
        raise HTTPException(status_code=500, detail="检索器未初始化，请先构建知识库")

    try:
        results = hybrid_retriever.retrieve(question)

        if not results:
            processing_time = time.time() - start_time
            return AskResponse(
                answer="抱歉，教材中未找到与您问题相关的内容。",
                sources=[],
                question=question,
                processing_time=round(processing_time, 2)
            )

        if not llm_service:
            processing_time = time.time() - start_time
            return AskResponse(
                answer=f"（LLM不可用，返回最相关片段）\n\n根据教材第{results[0]['page']}页内容：\n{results[0]['text'][:500]}",
                sources=[SourceInfo(
                    source=r["source"],
                    page=r["page"],
                    snippet=r["text"][:150] + "..." if len(r["text"]) > 150 else r["text"]
                ) for r in results[:3]],
                question=question,
                processing_time=round(processing_time, 2)
            )

        result = llm_service.generate_answer(question, results, request.history)

        sources = [SourceInfo(
            source=s["source"],
            page=s["page"],
            snippet=s["snippet"]
        ) for s in result["sources"]]

        processing_time = time.time() - start_time

        logger.info(f"回答生成完成，耗时 {processing_time:.2f}s")

        return AskResponse(
            answer=result["answer"],
            sources=sources,
            question=question,
            processing_time=round(processing_time, 2)
        )

    except Exception as e:
        logger.error(f"处理问题时出错: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"处理问题时出错: {str(e)}")


@app.post("/ask/stream")
async def ask_question_stream(request: AskRequest):
    """流式问答接口"""
    question = request.question.strip()

    if not question:
        raise HTTPException(status_code=400, detail="问题不能为空")

    if not hybrid_retriever:
        raise HTTPException(status_code=500, detail="检索器未初始化")

    if not llm_service:
        raise HTTPException(status_code=500, detail="LLM服务不可用")

    try:
        results = hybrid_retriever.retrieve(question)

        if not results:
            async def empty_gen():
                yield f"data: {__import__('json').dumps({'type': 'text', 'data': '抱歉，教材中未找到相关内容。'}, ensure_ascii=False)}\n\n"
                yield f"data: {__import__('json').dumps({'type': 'done', 'data': None}, ensure_ascii=False)}\n\n"
            return StreamingResponse(empty_gen(), media_type="text/event-stream")

        import json as _json

        def event_stream():
            for event in llm_service.generate_answer_stream(
                question, results, request.history
            ):
                yield f"data: {_json.dumps(event, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        )
    except Exception as e:
        logger.error(f"流式问答出错: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/")
async def root():
    """根路径"""
    return {
        "name": "智能无线通信教材问答系统",
        "version": "2.0.0",
        "endpoints": {
            "/health": "健康检查",
            "/ask": "问答接口 (POST，非流式)",
            "/ask/stream": "流式问答接口 (POST，SSE流式输出)",
            "/docs": "API文档",
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8001)
