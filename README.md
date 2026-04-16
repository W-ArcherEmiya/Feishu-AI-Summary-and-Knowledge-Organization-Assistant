# 飞书知识助手

一个可直接本地启动的 MVP，用来把飞书文档内容、会议记录、课堂笔记或阅读材料整理为结构化结果，并支持推送到飞书机器人。

## 已实现功能

- 输入文本内容或公开链接
- 调用 `OpenAI` 或 `Gemini` API 生成结构化输出
- 提供 `本地演示` 模式，方便在未配置 API Key 时先走通流程
- 输出摘要、关键词、行动项、结构化行动项、复习问题、后续建议和自动标签
- 支持模板选择：通用摘要、会议纪要、课堂总结、阅读摘要
- 支持将结果推送到飞书机器人 Webhook
- 支持把结构化行动项导出为 CSV
- 支持批量导出知识库所有文档的行动项 CSV
- 支持将多篇文档加入本地知识库
- 支持基于已选文档做轻量知识问答
- 支持 Agent 指令路由，可一句话触发总结、入库、问答、导出、飞书推送
- 支持基于本地 Qdrant 向量库的 RAG 检索
- 知识库数据默认持久化到 `data/knowledge_base.json`

## 技术方案

- 后端：FastAPI + Uvicorn
- RAG：本地 Qdrant 向量库 + 文档切块 + 向量召回
- 前端：原生 HTML + CSS + JavaScript
- API 集成：
  - OpenAI Chat Completions
    - OpenAI Agent 执行使用 `tools / function calling + agent loop`
  - Gemini `generateContent`
  - 飞书群机器人 Webhook

## 启动方式

1. 确认本机安装 Python 3.10+
2. 安装依赖

```powershell
pip install -r requirements.txt
```

3. 可选：复制 `.env.example` 为 `.env` 并填入 API Key
4. 启动服务

```powershell
python app.py
```

也可以用开发模式启动：

```powershell
uvicorn app:app --reload
```

5. 浏览器打开 `http://127.0.0.1:8000`

## 环境变量

可通过 `.env` 或系统环境变量配置：

```env
OPENAI_API_KEY=
GEMINI_API_KEY=
HOST=127.0.0.1
PORT=8000
```

## 使用说明

- 选择 `粘贴文本` 或 `公开链接`
- 选择模型提供商与模板
- 输入 API Key，或者提前写入 `.env`
- 点击 `开始整理`
- 生成结果后可填入飞书机器人 Webhook 并点击 `推送到飞书`
- 生成结果后可点击 `导出 CSV` 下载结构化行动项
- 如果要做第三阶段能力，可点击 `加入知识库` 保存多篇文档
- 在页面下方勾选要参与检索的文档，然后输入问题发起问答
- 在知识库区域勾选文档后，可点击 `批量导出 CSV` 导出已勾选文档的行动项
- 也可以在 `Agent 指令` 输入一句话，例如“把当前内容加入知识库”或“导出当前勾选文档的行动项 CSV”
- 当提供商为 `OpenAI` 且已配置 API Key 时，`/api/agent/execute` 会使用真正的 `function calling + agent loop`
- 可通过 `/api/agent/tools` 查看当前工具目录、OpenAI tool schema 和 executable tool schema
- 一句话里如果包含多个连续动作，例如“先总结，再加入知识库，最后导出行动项 CSV”，会触发多步工具链执行
- Agent 执行轨迹会保存在本地，可通过 `/api/agent/sessions` 查看，并可在页面里直接清空
- 点击页面里的 Agent 轨迹卡片，可以查看 step-by-step 的执行详情和每一步结果摘要

如果是私有飞书文档链接，建议直接粘贴正文内容，因为公开网页抓取无法访问私有文档。

## 第三阶段说明

- 文档会保存在本地 `data/knowledge_base.json`
- 向量索引会保存在本地 `data/qdrant`
- 问答时默认检索所有已勾选文档
- 如果未配置 API Key，也可以使用 `本地演示` 模式完成基础检索问答

## 目录结构

```text
.
├── app.py
├── static
│   ├── app.js
│   ├── index.html
│   └── styles.css
└── .env.example
```

## 后续可扩展方向

- 支持多文档上下文聚合
- 支持知识库入库和检索
- 支持结构化字段自定义
- 支持飞书机器人主动拉取消息
- 支持数据库和用户登录
