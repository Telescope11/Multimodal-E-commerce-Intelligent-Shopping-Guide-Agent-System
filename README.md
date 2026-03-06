# 基于 LangGraph 的多模态电商智能导购系统

> 面向电商场景的多模态智能导购 Agent，支持"以图搜图"与多轮对话，实现精准商品推荐

## 项目简介

本项目构建了一套基于 LangGraph 的多模态电商智能导购系统，集成 CLIP 视觉模型与 Qwen2.5 大语言模型，通过 ReAct 模式的自动化决策流程和高效的向量检索引擎，为用户提供"以图搜图"和多轮对话式的智能导购体验。

- **角色**：核心开发者

## 核心技术栈

| 模块 | 技术 |
|------|------|
| Agent 架构 | LangGraph (ReAct 模式/Stateful Agent) |
| 多模态语义理解 | CLIP (ViT-B/32) 双塔模型 |
| 大语言模型 | Qwen2.5-7B (LoRA/PEFT 微调) |
| 向量检索 | ChromaDB (语义向量+标量过滤) |
| 后端服务 | FastAPI (异步架构) |
| 前端交互 | HTML5 + JavaScript (原生开发) |

## 项目结构

```
.
├── README.md                       # 项目说明文档
├── requirements.txt                # Python 依赖清单
├── .gitignore                      # Git 忽略文件配置
├── model/                          # 模型相关目录
│   ├── download_models.py          # 模型下载脚本
│   ├── finetune_qwen.py            # Qwen2.5 微调脚本(LoRA/PEFT)
│   └── clip_feature.py             # CLIP 特征提取模块
├── agent/                          # Agent 核心逻辑
│   ├── graph_app.py            # LangGraph 工作流构建
│   ├── agent.py              # ReAct 模式 Agent 实现
│   ├── intent_analysis.py          # 意图分析模块
│   └── feature_extractor.py      # 属性提取模块
├── api/                            # 后端接口
│   ├── main.py                     # FastAPI 主程序
│   ├── routers/                    # 接口路由
│   │   ├── image_search.py         # 图片检索接口
│   │   └── chat.py                 # 对话接口
│   └── schemas/                    # 数据模型定义
├── static/                         # 前端静态资源
│   ├── index.html                  # 主页面
│   ├── css/                        # 样式文件
│   ├── js/                         # JavaScript 脚本
│   │   ├── upload.js               # 图片拖拽上传
│   │   └── chat_stream.js          # 流式对话渲染
│   └── assets/                     # 静态资源文件


## 快速开始

### 1. 环境准备

```bash
# 克隆项目
git clone <repo-url>
cd multimodal-e-commerce-agent

# 安装依赖

### 2. 模型准备

```bash
# 下载基础模型
python model/download_models.py

# （可选）微调 Qwen2.5-7B
python model/finetune_qwen.py
```

### 3. 启动服务

```bash
# 启动 FastAPI 后端
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# 前端访问
# 直接打开 static/index.html 或使用简易 HTTP 服务器
cd static
python -m http.server 3000
```

## 核心功能说明

### 多模态表征与分层检索
- 基于 CLIP (ViT-B/32) 双塔模型实现图文语义对齐
- 设计分层识别策略：先识别商品大类，再提取颜色等属性特征
- 在 LangGraph 中实现分层识别节点，通过 Zero-shot 提取关键词
- 执行"属性约束下的向量检索"，有效降低长尾搜索误报率

### Agent 架构与模型微调
- 基于 PEFT/LoRA 轻量化微调 Qwen2.5-7B 模型
- 提升模型在电商场景意图识别（比价、筛选）的指令遵循能力
- 构建 Stateful Agent，支持多轮对话上下文管理
- 实现意图分析、属性提取、检索决策的自动化流水线

### 高性能 RAG 检索系统
- 基于 ChromaDB 搭建向量数据库，支持语义向量+标量过滤的混合检索
- 解决纯向量检索的属性误匹配问题
- 通过索引持久化与特征归一化优化检索性能
- 端到端检索延迟控制在 200ms 以内

### 工程化与全栈实现
- 后端采用 FastAPI 异步架构，高效处理多模态数据流
- 前端基于 HTML5 + JavaScript 原生开发，无框架依赖
- 支持图片拖拽上传、流式对话渲染等交互功能
- 全栈一体化设计，部署简单，维护成本低

