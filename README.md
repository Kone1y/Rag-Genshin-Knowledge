# RAG Knowledge QA System

基于 RAG（Retrieval-Augmented Generation）的知识库问答系统，支持文档上传、智能分块、向量化检索与大语言模型问答，附带 RAGAS 自动评估仪表盘。

---

## 功能特性

- **文档上传与自动解析** -- 支持 PDF、Word（.docx）、HTML、Markdown 四种格式，自动提取结构化文本
- **智能分块策略** -- 提供段落分块（按语义段落切分）和固定长度分块两种策略，可配置 chunk_size 与 overlap
- **向量化存储与检索** -- 基于 ChromaDB 持久化向量存储，默认使用 OpenAI `text-embedding-3-small`，可切换其他 Embedding 模型
- **Hybrid Search** -- 向量检索 + 关键词检索混合，通过 RRF（Reciprocal Rank Fusion）融合排序，兼顾语义理解与精确匹配
- **多轮对话上下文管理** -- 通过 conversation_id 维护对话历史，实现上下文感知的多轮问答
- **检索结果来源溯源** -- 每条回答返回命中的文档 chunk 及其评分，支持原文对照验证
- **RAGAS 评估仪表盘** -- 内置精确率（context_precision）、召回率（context_recall）、忠实度（faithfulness）、相关性（answer_relevancy）四维指标可视化

---

## 技术架构

```
                      ┌─────────────┐
                      │   用户浏览器  │
                      └──────┬──────┘
                             │ HTTP
                      ┌──────▼──────┐
                      │   前端 (SPA) │  React + Vite + TypeScript + TailwindCSS
                      └──────┬──────┘
                             │ REST API
                      ┌──────▼──────┐
                      │   FastAPI    │  后端服务
                      └──────┬──────┘
                             │
              ┌──────────────┼──────────────┐
              │              │              │
       ┌──────▼──────┐ ┌────▼─────┐ ┌──────▼──────┐
       │ RAG Pipeline │ │  ChromaDB│ │   RAGAS     │
       │  检索+生成   │ │ 向量存储  │ │  评估模块    │
       └─────────────┘ └──────────┘ └─────────────┘
```

| 层级 | 技术栈 |
|------|--------|
| 后端框架 | FastAPI + Uvicorn |
| LLM 编排 | LangChain + LangChain-OpenAI |
| 向量数据库 | ChromaDB（持久化存储） |
| Embedding | OpenAI `text-embedding-3-small` |
| Chat 模型 | OpenAI `gpt-4o-mini` |
| 文档解析 | PyPDF / python-docx / BeautifulSoup4 / markdownify |
| 评估框架 | RAGAS |
| 前端框架 | React 19 + Vite 6 + TypeScript 6 |
| 前端样式 | TailwindCSS 4 |

---

## 快速开始

### 1. 环境准备

```bash
# 激活 Conda 虚拟环境
conda activate rag-qa

# 安装后端依赖
pip install -r backend/requirements.txt
```

### 2. 配置环境变量

```bash
cp .env.example .env
```

编辑 `.env` 文件，填入必要配置：

```env
OPENAI_API_KEY=sk-your-key-here
OPENAI_BASE_URL=https://api.openai.com/v1
EMBEDDING_MODEL=text-embedding-3-small
CHAT_MODEL=gpt-4o-mini
CHUNK_STRATEGY=paragraph
CHUNK_SIZE=500
CHUNK_OVERLAP=50
```

### 3. 启动后端服务

```bash
cd backend
uvicorn app.main:app --reload --port 8000
```

后端启动后访问 http://localhost:8000/docs 可查看 Swagger API 文档。

### 4. 启动前端服务

```bash
cd frontend
npm install
npm run dev
```

前端启动后访问 http://localhost:5173。

---

## API 接口

### 文档管理

| 方法 | 路径 | 说明 |
|------|------|------|
| `POST` | `/api/documents/upload` | 上传文档（multipart/form-data，字段名 `file`） |
| `GET` | `/api/documents/` | 获取已上传文档列表 |
| `DELETE` | `/api/documents/{document_id}` | 删除指定文档及其全部向量数据 |

**上传文档示例：**

```bash
curl -X POST http://localhost:8000/api/documents/upload \
  -F "file=@example.pdf"
```

响应：

```json
{
  "document_id": "a1b2c3d4",
  "filename": "example.pdf",
  "chunks_count": 42,
  "message": "Successfully uploaded and indexed 42 chunks"
}
```

### 问答对话

| 方法 | 路径 | 说明 |
|------|------|------|
| `POST` | `/api/chat/` | 发送问题，获取 RAG 生成的回答与来源 |

**请求体：**

```json
{
  "question": "RAG 的核心流程是什么？",
  "conversation_id": null,
  "top_k": 5,
  "use_hybrid": false
}
```

**响应体：**

```json
{
  "answer": "RAG 的核心流程包括：文档解析、分块、向量化、检索、生成五个步骤...",
  "sources": [
    {
      "chunk_id": "a1b2c3d4_0",
      "content": "RAG（Retrieval-Augmented Generation）是一种...",
      "score": 0.87,
      "metadata": { "filename": "rag_intro.pdf", "index": 0 }
    }
  ],
  "conversation_id": "x9y8z7w6"
}
```

### RAGAS 评估

| 方法 | 路径 | 说明 |
|------|------|------|
| `POST` | `/api/evaluation/` | 运行 RAGAS 评估，返回逐题指标与平均值 |

**请求体：**

```json
{
  "questions": ["什么是 RAG？", "ChromaDB 支持哪些数据类型？"],
  "ground_truths": ["RAG 是检索增强生成技术...", "ChromaDB 支持文本向量..."]
}
```

---

## 项目结构

```
rag-knowledge-qa/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py                # FastAPI 应用入口
│   │   ├── config.py              # 配置管理（环境变量）
│   │   ├── models/
│   │   │   └── schemas.py         # Pydantic 请求/响应模型
│   │   ├── routers/
│   │   │   ├── documents.py       # 文档上传/列表/删除 API
│   │   │   ├── chat.py            # 问答对话 API
│   │   │   └── evaluation.py      # RAGAS 评估 API
│   │   ├── services/
│   │   │   ├── document_parser.py  # 多格式文档解析
│   │   │   ├── chunker.py          # 智能分块（段落/固定长度）
│   │   │   ├── embedding_service.py # Embedding 向量化
│   │   │   ├── vector_store.py     # ChromaDB 向量存储
│   │   │   ├── retrieval.py       # 向量检索 + Hybrid Search + RRF
│   │   │   └── rag_pipeline.py     # RAG 端到端管道（检索 -> 生成）
│   │   └── evaluation/
│   │       └── ragas_eval.py       # RAGAS 评估逻辑
│   ├── test/                       # 单元测试
│   │   ├── test_document_parser.py
│   │   ├── test_chunker.py
│   │   ├── test_embedding_service.py
│   │   ├── test_vector_store.py
│   │   ├── test_retrieval.py
│   │   ├── test_rag_pipeline.py
│   │   └── test_ragas_eval.py
│   ├── data/                       # 本地测试数据
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── main.tsx                # React 入口
│   │   ├── App.tsx                 # 根组件
│   │   ├── api/
│   │   │   └── client.ts           # Axios API 封装
│   │   ├── components/
│   │   │   ├── ChatPanel.tsx        # 对话面板
│   │   │   ├── DocumentList.tsx      # 文档列表
│   │   │   ├── DocumentUpload.tsx    # 文档上传
│   │   │   ├── EvaluationDashboard.tsx # 评估仪表盘
│   │   │   ├── MessageBubble.tsx     # 消息气泡
│   │   │   └── SourceCard.tsx        # 来源溯源卡片
│   │   ├── hooks/                   # 自定义 React Hooks
│   │   └── types/                   # TypeScript 类型定义
│   ├── package.json
│   └── vite.config.ts
└── README.md
```

---

## 面试要点

### 1. Embedding 模型选型对比

| 模型 | 维度 | 速度 | 中文支持 | 适用场景 |
|------|------|------|----------|----------|
| OpenAI `text-embedding-3-small` | 1536 | 快（API 调用） | 优秀 | 生产环境首选，无需本地部署 |
| BGE-large-zh-v1.5 | 1024 | 中等（需 GPU） | 专为中文优化 | 中文场景、私有化部署 |
| E5-large-v2 | 1024 | 中等（需 GPU） | 良好 | 多语言混合场景、开源首选 |

**选型要点：** 生产环境优先 OpenAI（免运维、效果好）；数据敏感或需私有化部署时选 BGE/E5 开源模型；中文场景 BGE-zh 系列表现更优。

### 2. Chunking 策略对检索质量的影响

- **段落分块（Paragraph Chunking）：** 按文本自然段落切分，保持语义完整性。优点是上下文连贯；缺点是段落长度不一，可能过长或过短影响检索精度。
- **固定长度分块（Fixed-length Chunking）：** 按 token 数滑动窗口切分。优点是长度均匀、可控；缺点可能在句子中间截断，破坏语义。
- **实践建议：** chunk_size 一般设 300-800 tokens，overlap 设 chunk_size 的 10%-20%。技术文档用段落分块效果更好，法律/合同等结构化文本用固定长度配合元数据标注。

### 3. Hybrid Search（向量检索 + 关键词检索 + RRF 融合）

纯向量检索擅长语义匹配，但对专有名词、编号等精确匹配较弱；纯关键词检索（BM25）擅长精确匹配，但缺乏语义理解。Hybrid Search 将两者结合，通过 **RRF（Reciprocal Rank Fusion）** 算法对两路结果的重排秩求平均后重排：

```
RRF_score(d) = sum(1 / (k + rank_i(d)))  for i in [vector, keyword]
```

其中 k 通常取 60，能有效融合语义相关性与精确匹配信号。

### 4. Reranker 的作用与选型

Reranker 在初始检索后对候选文档做精排，显著提升 top-k 精度。与 Embedding 检索（双塔模型）不同，Reranker 采用交叉编码器（Cross-encoder）对 query-document 对做交互式打分，精度更高但速度更慢。

常见选型：**Cohere Rerank**（API 调用，效果好）、**BGE-Reranker**（开源，可本地部署）、**bge-reranker-v2-m3**（多语言版本）。

### 5. 多轮对话上下文管理

系统通过 `conversation_id` 标识对话会话，维护历史问答记录。在每次检索时，将历史对话拼接为上下文，使 LLM 能理解指代消解（如"它"、"上面的方法"等）和追问场景。实现方式包括：拼接历史到 prompt、摘要压缩历史、或基于向量的记忆检索。

### 6. RAGAS 评估四指标含义

| 指标 | 英文名 | 含义 |
|------|--------|------|
| 精确率 | context_precision | 检索到的上下文中有多少与标准答案相关，衡量检索的**精确性** |
| 召回率 | context_recall | 标准答案中的信息有多少被检索到的上下文覆盖，衡量检索的**完整性** |
| 忠实度 | faithfulness | 生成的回答是否忠实于检索到的上下文，衡量是否存在**幻觉** |
| 相关性 | answer_relevancy | 生成的回答与用户问题的相关程度，衡量回答是否**切题** |

这四个指标从检索质量和生成质量两个维度全面评估 RAG 系统性能，是优化 chunk_size、top_k、retriever 策略的重要依据。
