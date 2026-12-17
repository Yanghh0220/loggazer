# RAG 模块：日志知识库检索 + LangGraph 诊断 Agent

> v1.0（2026-12-17）— `knowledge_base.py` + `diagnostic_agent.py` + `rag_cli.py`

LogGazer 的 RAG（Retrieval-Augmented Generation）模块：把「错误模式 → 诊断 → 修复」沉淀为**结构化知识库**，用向量检索做证据召回，再由 LangGraph 状态图编排的诊断 Agent 产出可执行、经过安全校验的诊断报告。

与主分析链路（`agent_graph.py`）的关系：

```
主分析链路（已有）:  Router → Analyzer → Validator → Summarizer   聚焦"日志分析"
RAG 诊断 Agent（本模块）:  Ingest → Retrieve ⇄ Diagnose → Synthesize   聚焦"证据检索 → 诊断闭环"
```

## 架构

```
                        ┌─────────────────────────────────────────────┐
                        │            diagnostic_agent (LangGraph)     │
                        │                                             │
  log_text ──► Ingest ──► Retrieve ◄──── 补充检索（≤2 轮）──┐          │
              解析/指纹/   │    ▲                          │          │
              Prompt净化   │    └── need_more_evidence ────┘          │
                        │   ▼                                        │
                        │  Diagnose（LLM 结构化生成）                 │
                        │   │  report + 检索决策                      │
                        │   ▼                                        │
                        │  Synthesize（安全校验/报告定稿）             │
                        └────┬──────────────┬────────────────────────┘
                             │              │ LLM 失败
                             ▼              ▼
                        DiagnosisReport   Fallback → analyzer.analyze_log()

  检索层（knowledge_base.py）
  ┌──────────────────────────────────────────┐
  │ query = platform + error_lines / follow_up │
  │  ┌────────────┐   ┌───────────────────┐  │
  │  │ 向量检索     │ + │ error_patterns    │  │
  │  │ (权重 0.7)  │   │ 关键词加分 (0.3)   │  │
  │  └────────────┘   └───────────────────┘  │
  │  Qdrant collection: log_knowledge_base   │
  │  Embedder: sentence-transformers         │
  │            └─ 不可用 → FallbackEmbedder   │
  │  知识源: knowledge/seed_knowledge.json    │
  └──────────────────────────────────────────┘
```

## 组件

### 1. 知识库（`knowledge_base.py`）

- **KnowledgeEntry**：知识条目（标题/平台/症状文本/错误关键词/诊断/修复建议/排查命令/预防措施/引用链接）
- **KnowledgeBase**：向量库管理
  - `search(query, platform, top_k)` — 混合检索：向量相似度 0.7 + `error_patterns` 关键词命中 0.3，返回带 `matched_via`（vector/keyword/hybrid）的命中列表
  - `add_entry()` / `remove_entry()` — 运行时动态增删（如把诊断结论回写为知识）
  - `load_seed()` — 从 JSON 批量加载种子知识（幂等，同 id 覆盖）
  - `format_context()` — 生成注入 Prompt 的 Markdown 上下文（限长防爆）
- **FallbackEmbedder**：纯 Python 384 维哈希嵌入。sentence-transformers 不可用（无 torch/离线环境）时自动兜底，关键词级召回稳定可用

种子知识库 `knowledge/seed_knowledge.json` 内置 18 条常见故障（npm ERESOLVE / pip ResolutionImpossible / Docker daemon / MySQL 1045/2003 / Nginx 502 / Java OOM / Git non-fast-forward / GitHub Actions 403 / TS2307 / 磁盘满 / 权限拒绝等），可直接编辑扩充。

### 2. 诊断 Agent（`diagnostic_agent.py`）

LangGraph 状态图 `DiagnosticState`：

| 节点 | 职责 | LLM |
|------|------|-----|
| `kb_ingest` | 日志解析 + 指纹 + Prompt 注入净化（复用 `prompt_sanitizer`） | 否 |
| `kb_retrieve` | 知识库检索，结果按条目 id 去重累积 | 否 |
| `kb_diagnose` | 结构化生成 `DiagnosisOutput`（诊断报告 + 是否补充检索） | 是 |
| `kb_synthesize` | 命令安全校验（复用 `validate_command_safety`）、probability 归一化、报告定稿 | 否 |
| `kb_fallback` | LLM 失败时降级到主链路 `analyze_log()` | - |

关键约束：

- **检索循环上限**：首轮之外最多补充检索 2 轮（`RAG_MAX_RETRIEVAL_ROUNDS`），防循环
- **安全优先**：dangerous/review 命令不重试生成，直接标记 + 写入 `security_warning` 人工警告
- **降级链**：KB 不可用 → 纯 LLM 诊断；LLM 失败 → 主链路分析；都失败 → 最小安全报告

### 3. CLI（`rag_cli.py`）

```bash
python rag_cli.py stats                    # 知识库状态与条目列表
python rag_cli.py search "ERESOLVE"        # 检索知识库（无需 LLM）
python rag_cli.py search "启动失败" --platform docker --top-k 5
python rag_cli.py diagnose error.log       # 诊断日志文件（需 API Key）
python rag_cli.py diagnose --text "..."    # 直接诊断文本
python rag_cli.py add entry.json           # 添加知识条目
python rag_cli.py rebuild                  # 重建知识库（重载种子）
```

## 快速开始

```bash
# 检索（不需要 API Key）
python rag_cli.py search "npm ERESOLVE could not resolve dependency"

# 代码中调用
from diagnostic_agent import diagnose_log
report = diagnose_log(log_text)   # → DiagnosisReport dict
```

诊断报告结构（`DiagnosisReport`）：`error_summary` / `error_detail` / `platform` / `root_causes`（含 probability）/ `fix_suggestions`（含 safety_level）/ `debug_commands` / `severity` / `prevention` / `kb_references`（引用的知识条目）/ `security_warning`。

## 配置项

```bash
RAG_KB_ENABLED=true                    # 总开关（关闭后诊断走纯 LLM）
RAG_KB_QDRANT_PATH=.cache/kb_qdrant    # 知识库持久化路径（空 = 内存模式）
RAG_KB_SEED_PATH=knowledge/seed_knowledge.json
RAG_KB_TOP_K=3                         # 每轮检索返回条数
RAG_MAX_RETRIEVAL_ROUNDS=2             # 补充检索轮数上限
```

## 扩充知识库

方式一：直接编辑 `knowledge/seed_knowledge.json`，每条格式：

```json
{
  "id": "my-error-pattern",
  "title": "错误标题",
  "platform": "npm",
  "symptom_text": "症状描述（检索主语料，含平台+错误关键字）",
  "error_patterns": ["精确匹配的关键词"],
  "diagnosis": "诊断结论",
  "root_cause_hints": ["根因 1"],
  "fix_suggestions": [{"title": "方案名", "description": "说明", "command": "fix-cmd"}],
  "debug_commands": ["check-cmd"],
  "prevention": ["预防措施"],
  "references": ["https://..."],
  "tags": ["npm"]
}
```

改完执行 `python rag_cli.py rebuild` 生效。

方式二：运行时动态添加（`add_entry` / CLI `add`），或把诊断 Agent 的高置信结论回写为知识（调用方自行实现）。

## 测试

```bash
python -m pytest tests/test_rag_module.py -q   # 26 个用例：KB 检索/动态增删/兜底嵌入/诊断图循环/安全校验/降级/CLI
```

测试不依赖 sentence-transformers 与真实 API Key（FallbackEmbedder + mock LLM），CI 安全。
