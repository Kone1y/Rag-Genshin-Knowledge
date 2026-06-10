# RAG Knowledge QA System - 原神知识库问答

基于 RAG（Retrieval-Augmented Generation）的原神知识库问答系统，自动爬取原神角色、武器、圣遗物数据，构建向量知识库，实现智能问答。支持文档上传、智能分块、向量化检索、多轮对话、来源溯源与 RAGAS 自动评估。

---

## 功能特性

- **原神知识库自动构建** -- 自动爬取genshin.jmp.blue API 的角色（92+）、武器（189+）、圣遗物（53+）数据，一键加载到向量存储，无需手动准备文档
- **中英文双语支持** -- 角色名、神之眼、武器类型、所属国度等字段均提供中英文对照
- **文档上传与自动解析** -- 支持 PDF、Word（.docx）、HTML、Markdown、TXT 五种格式，自动提取结构化文本
- **智能分块策略** -- 提供段落分块（按语义段落切分）和固定长度分块两种策略，可配置 chunk_size 与 overlap
- **向量化存储与检索** -- 基于 ChromaDB 持久化向量存储，使用硅基流动 BAAI/bge-m3 模型（永久免费）
- **Hybrid Search** -- 向量检索 + 关键词检索混合，通过 RRF（Reciprocal Rank Fusion）融合排序，兼顾语义理解与精确匹配
- **多轮对话上下文管理** -- 通过 conversation_id 维护对话历史，持久化到磁盘文件，实现跨请求的上下文感知问答
- **检索结果来源溯源** -- 每条回答返回命中的文档 chunk 及其评分，支持原文对照验证
- **RAGAS 评估仪表盘** -- 内置精确率（context_precision）、召回率（context_recall）、忠实度（faithfulness）、相关性（answer_relevancy）四维指标可视化

---

## 技术架构

```
                      ┌──────────────────┐
                      │     用户浏览器     │
                      └────────┬─────────┘
                               │ HTTP
                      ┌────────▼─────────┐
                      │    前端 (SPA)     │  React + Vite + TypeScript + TailwindCSS
                      └────────┬─────────┘
                               │ REST API
                      ┌────────▼─────────┐
                      │     FastAPI      │  后端服务
                      └────────┬─────────┘
                               │
            ┌──────────────────┼──────────────────┐
            │                  │                   │
     ┌──────▼──────┐   ┌──────▼──────┐   ┌────────▼─────┐
     │ RAG Pipeline │   │  ChromaDB   │   │   RAGAS      │
     │  检索+生成    │   │  向量存储   │   │   评估模块    │
     └──────┬──────┘   └──────┬──────┘   └──────────────┘
            │                  │
     ┌──────▼──────┐   ┌──────▼──────┐
     │ DeepSeek     │   │genshin.jmp  │
     │ Chat (LLM)   │   │.blue (API)  │
     └──────────────┘   └─────────────┘
```

| 层级 | 技术栈 |
|------|--------|
| 后端框架 | FastAPI + Uvicorn |
| LLM 编排 | LangChain + LangChain-OpenAI |
| 向量数据库 | ChromaDB（持久化存储） |
| Embedding | 硅基流动 `BAAI/bge-m3` |
| Chat 模型 | DeepSeek `deepseek-chat` |
| 原神数据源 | genshin.jmp.blue（免费 API） |
| 文档解析 | PyPDF / python-docx / BeautifulSoup4 |
| 评估框架 | RAGAS |
| 前端框架 | React 19 + Vite 6 + TypeScript 6 |
| 前端样式 | TailwindCSS 4 |

---

## 快速开始

### 1. 环境准备

```bash
# 创建并激活 Conda 虚拟环境
conda create -n rag-qa python=3.11 -y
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
# Chat - DeepSeek
OPENAI_API_KEY=sk-your-deepseek-key
OPENAI_BASE_URL=https://api.deepseek.com/v1
CHAT_MODEL=deepseek-chat

# Embedding - 硅基流动（免费）
EMBEDDING_API_KEY=sk-your-siliconflow-key
EMBEDDING_BASE_URL=https://api.siliconflow.cn/v1
EMBEDDING_MODEL=BAAI/bge-m3

CHUNK_SIZE=500
CHUNK_OVERLAP=50
CHUNK_STRATEGY=paragraph
RERANKER_ENABLED=false
CHROMA_PERSIST_DIR=./chroma_db
```

### 3. 启动后端服务

```bash
cd backend
uvicorn app.main:app --reload --port 8000
```

后端启动后访问 http://localhost:8000/docs 可查看 Swagger API 文档。

### 4. 加载原神知识库

```bash
curl -X POST http://localhost:8000/api/documents/load-genshin
```

该接口会自动爬取原神角色、武器、圣遗物数据并写入向量存储。首次加载约需 1-2 分钟。

### 5. 启动前端服务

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
| `POST` | `/api/documents/load-genshin` | 一键加载原神知识库（角色、武器、圣遗物） |
| `GET` | `/api/documents/` | 获取已上传文档列表 |
| `DELETE` | `/api/documents/{document_id}` | 删除指定文档及其全部向量数据 |

**加载原神知识库示例：**

```bash
curl -X POST http://localhost:8000/api/documents/load-genshin
```

响应：

```json
{
  "document_id": "genshin-kb",
  "filename": "原神知识库 (genshin-builds.com)",
  "chunks_count": 334,
  "message": "成功爬取并索引 334 条原神数据（角色、武器、圣遗物）"
}
```

**上传自定义文档示例：**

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
  "question": "胡桃的技能是什么？",
  "conversation_id": null,
  "top_k": 5,
  "use_hybrid": false
}
```

**响应体：**

```json
{
  "answer": "胡桃（Hu Tao）是璃月万民堂的第七十七代堂主...\n\n元素战技：蝶火拢月（Guide to Afterlife）\n开启蝶火状态后...",
  "sources": [
    {
      "chunk_id": "genshin-kb_42",
      "content": "角色: 胡桃 (Hu Tao)\n称号: Fragrance in Thaw\n神之眼: 火 (Pyro)...",
      "score": 0.87,
      "metadata": { "category": "角色", "name": "Hu Tao" }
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
  "questions": ["胡桃是什么元素的角色？", "天空之刃的副属性是什么？"],
  "ground_truths": ["胡桃是火元素角色", "天空之刃的副属性是元素充能效率"]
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
│   │   │   ├── documents.py       # 文档上传/列表/删除/原神加载 API
│   │   │   ├── chat.py            # 问答对话 API（单例 Pipeline）
│   │   │   └── evaluation.py      # RAGAS 评估 API
│   │   ├── services/
│   │   │   ├── document_parser.py  # 多格式文档解析
│   │   │   ├── chunker.py          # 智能分块（段落/固定长度）
│   │   │   ├── embedding_service.py # 硅基流动 Embedding 向量化
│   │   │   ├── vector_store.py     # ChromaDB 向量存储
│   │   │   ├── retrieval.py       # 向量检索 + Hybrid Search + RRF
│   │   │   ├── genshin_crawler.py  # 原神数据爬虫（genshin.jmp.blue）
│   │   │   └── rag_pipeline.py     # RAG 端到端管道（检索 -> 生成）
│   │   └── evaluation/
│   │       └── ragas_eval.py       # RAGAS 评估逻辑
│   ├── test/                       # 单元测试（38 个测试用例）
│   │   ├── test_document_parser.py
│   │   ├── test_chunker.py
│   │   ├── test_embedding_service.py
│   │   ├── test_vector_store.py
│   │   ├── test_retrieval.py
│   │   ├── test_genshin_crawler.py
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

## 原神知识库数据

系统从 [genshin.jmp.blue](https://genshin.jmp.blue) 免费公开 API 自动爬取以下数据：

| 类别 | 数量 | 数据内容 |
|------|------|----------|
| 角色 | 92+ | 名称、称号、神之眼、武器类型、稀有度、技能、被动天赋、命座、突破材料 |
| 武器 | 189+ | 名称、类型、稀有度、基础攻击力、副属性、被动效果、获取途径 |
| 圣遗物 | 53+ | 名称、最高稀有度、2件套效果、4件套效果 |

所有角色名、神之眼、武器类型等字段均内置中英文对照映射，支持中文和英文提问。

---

## 数据存储

| 内容 | 路径 | 说明 |
|------|------|------|
| 向量数据 | `backend/chroma_db/` | ChromaDB 持久化文件，包含所有文档和原神知识库的向量索引 |
| 对话历史 | `backend/chroma_db/conversations/` | 每个 conversation_id 对应一个 JSON 文件，保留最近 20 轮对话 |
| 上传文件 | `backend/uploads/` | 用户上传的原始文档文件 |

数据持久化存储，重启服务器不会丢失。如需清空知识库，删除 `chroma_db` 目录即可。

---

## 面试要点

### 1. Embedding 模型选型对比

| 模型 | 维度 | 速度 | 中文支持 | 适用场景 |
|------|------|------|----------|----------|
| 硅基流动 `BAAI/bge-m3` | 1024 | 快（API 调用） | 优秀，多语言 | **当前使用**，永久免费，无需部署 |
| 智谱 `embedding-3` | 2048 | 快（API 调用） | 专为中文优化 | 中文场景，需单独购买资源包 |
| OpenAI `text-embedding-3-small` | 1536 | 快（API 调用） | 优秀 | 生产环境通用首选 |
| BGE-large-zh-v1.5 | 1024 | 中等（需 GPU） | 专为中文优化 | 中文场景、私有化部署 |
| E5-large-v2 | 1024 | 中等（需 GPU） | 良好 | 多语言混合场景、开源首选 |

**选型要点：** 本系统选用硅基流动的 BAAI/bge-m3，永久免费且中文效果好；数据敏感或需私有化部署时选 BGE/E5 开源模型本地部署。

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

系统通过 `conversation_id` 标识对话会话，将对话历史持久化到磁盘 JSON 文件，实现跨 HTTP 请求的上下文感知问答。在每次生成回答时，LLM 能理解指代消解（如"她"、"那个技能"等）和追问场景。历史记录保留最近 20 轮对话，避免上下文过长影响性能。

### 6. RAGAS 评估四指标含义

| 指标 | 英文名 | 含义 |
|------|--------|------|
| 精确率 | context_precision | 检索到的上下文中有多少与标准答案相关，衡量检索的**精确性** |
| 召回率 | context_recall | 标准答案中的信息有多少被检索到的上下文覆盖，衡量检索的**完整性** |
| 忠实度 | faithfulness | 生成的回答是否忠实于检索到的上下文，衡量是否存在**幻觉** |
| 相关性 | answer_relevancy | 生成的回答与用户问题的相关程度，衡量回答是否**切题** |

这四个指标从检索质量和生成质量两个维度全面评估 RAG 系统性能，是优化 chunk_size、top_k、retriever 策略的重要依据。

### 7. 知识库自动构建策略

本项目演示了从公开 API 自动构建领域知识库的完整流程：
1. 使用 `httpx` 异步 HTTP 客户端爬取结构化 JSON 数据
2. 将 JSON 数据转换为包含丰富上下文的自然语言文本
3. 对文本进行向量化后批量写入 ChromaDB
4. 配合领域专属 System Prompt，使 LLM 以专家视角回答问题

这种模式可扩展到任何有公开 API 的领域（游戏、电影、股票等）。
