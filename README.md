# 📚 智能无线通信教材问答系统

基于 RAG（检索增强生成）的教材智能问答系统，支持 PDF 教材解析、向量检索、混合检索和大模型生成回答。

## 🏗️ 系统架构

```
PDF教材 → pypdf解析 → 智能分块 → BGE嵌入 → ChromaDB存储
                                        ↓
用户提问 → FastAPI /ask 接口
    ↓
后端自动执行：
1. BGE+Chroma 语义检索
2. BM25 关键词检索
3. RRF 融合排序
4. 组装 Prompt
5. 调用大模型生成回答
6. 返回回答 + 引用来源
    ↓
Streamlit 前端展示（输入框 + 回答 + 引用 + 历史）
```

## 📁 项目结构

```
week-04/
├── src/
│   ├── config.py          # 配置文件
│   ├── pdf_processor.py   # PDF解析与分块
│   ├── embeddings.py      # BGE嵌入 + ChromaDB向量存储
│   ├── retriever.py       # BM25 + 语义 + RRF混合检索
│   ├── llm_service.py     # 大模型服务封装
│   ├── api.py             # FastAPI后端接口
│   ├── app.py             # Streamlit前端
│   ├── build_kb.py        # 知识库构建脚本
│   ├── test_rag.py        # 测试脚本
│   ├── data/              # 数据存储
│   ├── knowledge_base/    # 知识库存储
│   └── logs/              # 日志目录
├── requirements.txt       # 依赖清单
└── 智能无线通信.pdf        # 教材PDF
```

## 🚀 快速开始

### 1. 安装依赖

```bash
cd week-04
python -m venv venv
venv\Scripts\pip install -r requirements.txt
```

### 2. 构建知识库

```bash
venv\Scripts\python src\build_kb.py
```

这将完成：
- 解析 PDF 教材
- 文本分块
- BGE 嵌入向量化
- ChromaDB 存储
- BM25 索引构建

### 3. 启动后端服务

```bash
venv\Scripts\python src\api.py
```

服务地址：`http://localhost:8000`

API 文档：`http://localhost:8000/docs`

### 4. 启动前端界面

```bash
venv\Scripts\streamlit run src\app.py
```

访问：`http://localhost:8501`

### 5. 运行测试

```bash
# 运行10个测试问题
venv\Scripts\python src\test_rag.py test

# 评估回答质量
venv\Scripts\python src\test_rag.py evaluate
```

## 🔧 核心模块说明

### pdf_processor.py
- 使用 `pypdf` 解析 PDF 文件
- 智能文本分块（按句子分割，控制块大小）
- 支持分块保存和加载

### embeddings.py
- 基于 `BAAI/bge-large-zh-v1.5` 模型
- ChromaDB 向量存储管理
- 支持文档添加、查询和统计

### retriever.py
- **BM25 检索**：中文分词（jieba）+ 停用词过滤
- **语义检索**：BGE 向量相似度搜索
- **RRF 融合**：Reciprocal Rank Fusion 融合排序

### llm_service.py
- 支持 DashScope / OpenAI 兼容 API
- 程序化生成引用来源（不依赖 LLM 生成）
- 降级模式：无 LLM 时返回最相关片段

### api.py
- FastAPI 后端服务
- `/ask` 问答接口（POST）
- `/health` 健康检查
- CORS 跨域支持

### app.py
- Streamlit 前端界面
- 实时对话展示
- 引用来源展示
- 历史记录管理

## 📡 API 接口

### POST /ask

请求体：
```json
{
    "question": "什么是无线通信？",
    "top_k": 5
}
```

响应体：
```json
{
    "answer": "无线通信是利用电磁波...",
    "sources": [
        {
            "source": "智能无线通信.pdf",
            "page": 10,
            "snippet": "无线通信是利用电磁波在空中进行信息传输..."
        }
    ],
    "question": "什么是无线通信？",
    "processing_time": 2.35
}
```

### GET /health

```json
{
    "status": "ok",
    "vector_store_loaded": true,
    "bm25_loaded": true,
    "llm_available": true
}
```

## ⚙️ 配置说明

在 `src/config.py` 中可调整：

- `CHUNK_SIZE`: 文本分块大小（默认 500）
- `TOP_K`: 返回最相关文档数（默认 5）
- `RRF_K`: RRF 融合参数（默认 60）
- `EMBEDDING_MODEL`: 嵌入模型（默认 BAAI/bge-large-zh-v1.5）
- `LLM_MODEL`: 大模型名称（默认 qwen-max）

### 配置 API Key

设置环境变量：
```bash
set DASHSCOPE_API_KEY=your_api_key_here
```

或在代码中直接修改 `config.py` 中的 `DASHSCOPE_API_KEY`。

## 🧪 测试问题集

系统内置 10 个测试问题：
1. 什么是无线通信？
2. 无线通信有哪些分类？
3. 如何提高通信质量？
4. 什么是信道编码？
5. OFDM技术是什么？
6. 说明MIMO技术的基本原理
7. 什么是调制和解调？
8. CDMA和GSM有什么区别？
9. 5G通信有哪些关键技术？
10. 如何减少通信中的干扰？

## 📝 技术栈

- **后端**: FastAPI + Uvicorn
- **前端**: Streamlit
- **嵌入模型**: sentence-transformers (BGE)
- **向量数据库**: ChromaDB
- **关键词检索**: rank-bm25 + jieba
- **PDF解析**: pypdf
- **大模型**: 通义千问 (DashScope)

## 📄 License

本项目仅用于学习和教学目的。
