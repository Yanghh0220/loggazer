# diagnostic_agent.py - RAG 诊断 Agent（LangGraph 状态图）
#
# 职责：
# 1. 定义 DiagnosisReport / DiagnosisOutput（LLM 结构化输出 Schema）
# 2. 实现诊断链路各节点：Ingest → Retrieve → Diagnose → (循环) → Synthesize
# 3. 构建 LangGraph 状态图 get_diagnostic_graph()，提供顶层入口 diagnose_log()
#
# 与 agent_graph.py（主分析链路）的关系：
# - 主链路：Router → Analyzer → Validator → Summarizer，聚焦"日志分析"
# - 本模块：知识库检索增强的诊断 Agent，聚焦"检索 → 诊断 → 证据闭环"，
#   Diagnose 节点可按需发起补充检索（最多 MAX_RETRIEVAL_ROUNDS 轮）
#
# 设计约束：
# - 复用基建：log_parser / cache_engine(指纹) / agent_tools(安全校验) / ai_engine(LLM)
# - KB 不可用 → 直接 LLM 诊断；LLM 失败 → 降级 analyzer.analyze_log()
# - 危险命令不重试生成，直接标记 + 人工警告（安全优先）

from __future__ import annotations

import json
import logging
from typing import Any, Optional, TypedDict

from pydantic import BaseModel, Field

from langgraph.graph import StateGraph, END

from models import RootCause
from agent_tools import validate_command_safety
from utils.performance import timer

logger = logging.getLogger(__name__)


# ============================================================
#  输出 Schema
# ============================================================

class DiagnosisFixItem(BaseModel):
    """诊断报告中的单条修复建议（宽松 Schema，便于 LLM 稳定生成）"""
    title: str = Field(..., max_length=80, description="修复方案标题")
    description: str = Field(default="", description="修复步骤说明")
    command: str = Field(default="", description="修复命令，可为空")
    safety_level: str = Field(default="safe", description="safe / review / dangerous")


class KBCitation(BaseModel):
    """诊断报告引用的知识条目"""
    entry_id: str = Field(..., description="知识条目 ID")
    title: str = Field(default="", description="条目标题")
    score: float = Field(default=0.0, description="检索相关度")


class DiagnosisReport(BaseModel):
    """诊断 Agent 的最终报告"""
    error_summary: str = Field(..., max_length=200, description="一句话结论")
    error_detail: str = Field(default="", description="详细错误分析")
    platform: str = Field(default="unknown", description="识别的平台/组件")
    root_causes: list[RootCause] = Field(default_factory=list, description="根因列表（probability 之和应为 100）")
    fix_suggestions: list[DiagnosisFixItem] = Field(default_factory=list, description="修复建议")
    debug_commands: list[str] = Field(default_factory=list, description="排查命令")
    severity: str = Field(default="medium", description="low / medium / high / critical")
    prevention: list[str] = Field(default_factory=list, description="预防措施")
    kb_references: list[KBCitation] = Field(default_factory=list, description="引用的知识条目")
    kb_used: bool = Field(default=False, description="本次诊断是否用到了知识库")
    security_warning: str = Field(default="", description="安全警告（危险命令等）")


class DiagnosisOutput(BaseModel):
    """Diagnose 节点的 LLM 结构化输出：诊断结论 + 检索决策"""
    report: DiagnosisReport = Field(..., description="当前诊断报告（证据不足时也要给出阶段性结论）")
    need_more_evidence: bool = Field(
        default=False,
        description="知识库证据是否不足以支撑诊断，需要补充检索",
    )
    follow_up_query: str = Field(
        default="",
        description="补充检索查询词（need_more_evidence=true 时必填，包含平台+错误特征）",
    )


# ============================================================
#  AgentState 定义
# ============================================================

class DiagnosticState(TypedDict, total=False):
    """诊断 Agent 状态机"""
    # 输入
    log_text: str                    # 原始日志
    parsed_log: dict                 # parse_log 结果（dict 形式）
    error_stats: dict                # get_error_stats 结果
    platform: str                    # 识别出的平台
    fingerprint: str                 # 日志指纹（缓存引擎口径）

    # KB 检索
    kb_hits: list[dict]              # 累积检索命中（KBSearchHit -> dict）
    kb_context: str                  # format_context 输出
    kb_available: bool               # 知识库是否可用
    retrieval_rounds: int            # 已执行检索轮数

    # Diagnose 输出
    llm_output: dict                 # DiagnosisOutput (dict)

    # 合成
    final_report: dict               # DiagnosisReport (dict)

    # 控制流
    error_message: str
    fallback_used: bool


# ============================================================
#  常量
# ============================================================

MAX_RETRIEVAL_ROUNDS = 2          # 补充检索上限（首次检索之外）


# ============================================================
#  兼容工具：Pydantic / dict 双形态访问
# ============================================================

def _field(obj: Any, key: str, default: Any = None) -> Any:
    """兼容 BaseModel 属性访问与 dict .get() 访问"""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


# ============================================================
#  知识库单例
# ============================================================

_kb_instance: Optional["KnowledgeBase"] = None
_kb_init_attempted = False


def _get_kb():
    """
    获取知识库单例（延迟初始化）

    初始化失败（如缺依赖）返回 None，诊断链路自动跳过检索。
    """
    global _kb_instance, _kb_init_attempted
    if _kb_init_attempted:
        return _kb_instance
    _kb_init_attempted = True

    try:
        from config import (
            RAG_KB_ENABLED, RAG_KB_QDRANT_PATH, RAG_KB_SEED_PATH,
            CACHE_EMBEDDING_MODEL,
        )
        if not RAG_KB_ENABLED:
            logger.info("[诊断Agent] RAG_KB_ENABLED=false，跳过知识库初始化")
            return None

        from knowledge_base import KnowledgeBase
        kb = KnowledgeBase(
            embedding_model=CACHE_EMBEDDING_MODEL,
            qdrant_path=RAG_KB_QDRANT_PATH or None,
        )
        if not kb.is_available:
            return None

        loaded = kb.load_seed(RAG_KB_SEED_PATH)
        logger.info("[诊断Agent] 知识库就绪: %d 条种子知识", loaded)
        _kb_instance = kb
        return kb

    except Exception as e:
        logger.warning("[诊断Agent] 知识库初始化失败，诊断将在无 KB 模式运行: %s", e)
        return None


def reset_kb_singleton():
    """重置知识库单例（测试用）"""
    global _kb_instance, _kb_init_attempted
    _kb_instance = None
    _kb_init_attempted = False


# ============================================================
#  LLM 结构化调用（集中封装，便于测试 patch）
# ============================================================

def _call_llm_structured(response_model: type[BaseModel], system_prompt: str, user_prompt: str) -> BaseModel:
    """
    通用结构化生成：优先 Instructor，不可用时走 legacy 文本生成 + 尽力解析

    与 ai_engine.call_ai_structured 的区别：response_model 可参数化。
    """
    try:
        from ai_engine import _get_instructor_client, _best_effort_parse_to_model, call_ai_legacy
    except Exception as e:
        raise RuntimeError(f"ai_engine 不可用: {type(e).__name__}") from e

    client = _get_instructor_client()
    if client is None:
        raw = call_ai_legacy(system_prompt, user_prompt)
        return _best_effort_parse_to_model(raw, response_model)

    from config import DEEPSEEK_MODEL, DEEPSEEK_TEMPERATURE
    return client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        response_model=response_model,
        max_retries=2,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=DEEPSEEK_TEMPERATURE,
    )


# ============================================================
#  Prompt
# ============================================================

_SYSTEM_PROMPT_DIAGNOSER = """你是一名资深运维诊断专家（SRE），任务是根据用户提供的错误日志和知识库检索结果，给出精准、可执行的诊断报告。

工作规则：
1. 证据优先：结论必须由日志内容或知识库条目支撑，无法确认的写进 debug_commands 让用户自查
2. 知识库是历史经验，不是标准答案：与当前日志矛盾时以日志为准
3. 修复命令必须安全、可逆、逐条可执行；禁止生成破坏性命令（rm -rf / 等）
4. root_causes[].probability 之和必须等于 100
5. severity 取值：low / medium / high / critical

当知识库条目不足以定位问题时：
- 将 need_more_evidence 设为 true，并在 follow_up_query 中给出更具体的检索词（格式：平台 + 错误关键字 + 症状）
- 同时仍需输出当前阶段性 report

{schema}
"""

_USER_PROMPT_TEMPLATE = """## 待诊断日志（平台: {platform}）

```
{log_preview}
```

## 错误统计
{stats_block}

## 知识库检索结果
{kb_context}

## 输出要求
基于以上信息生成 DiagnosisOutput：诊断报告 + 是否需要补充检索的判断。
"""


# ============================================================
#  节点实现
# ============================================================

def kb_ingest_node(state: DiagnosticState) -> DiagnosticState:
    """
    预处理节点：解析日志 + 指纹 + 平台识别（纯确定性，不调用 LLM）

    任何解析失败都不阻塞链路——直接用原始日志文本进入检索。
    """
    with timer("diag:Ingest节点"):
        log_text = state.get("log_text", "") or ""

        # Prompt 注入防御（复用主链路净化器，缺失则跳过）
        try:
            from prompt_sanitizer import sanitize_log_content
            sanitize_result = sanitize_log_content(log_text)
            if sanitize_result.was_modified:
                logger.warning(
                    "[诊断Ingest] 净化了 %d 处注入尝试",
                    len(sanitize_result.injection_attempts),
                )
            log_text = sanitize_result.cleaned_text
        except Exception:
            pass

        parsed: dict = {}
        stats: dict = {}
        platform = "unknown"
        try:
            from log_parser import parse_log, get_error_stats
            parsed_obj = parse_log(log_text)
            parsed = (
                parsed_obj.model_dump()
                if hasattr(parsed_obj, "model_dump")
                else dict(parsed_obj)
            )
            stats = get_error_stats(log_text) or {}
            platform = (parsed.get("platform") or "unknown").lower()
        except Exception as e:
            logger.warning("[诊断Ingest] 日志解析失败，使用原文诊断: %s", e)

        fingerprint = ""
        try:
            from cache_engine import generate_fingerprint
            fp_input = {
                "platform": platform,
                "error_lines": parsed.get("error_lines", []),
            }
            fingerprint = generate_fingerprint(fp_input)
        except Exception:
            fingerprint = ""

        return {
            "log_text": log_text,
            "parsed_log": parsed,
            "error_stats": stats,
            "platform": platform,
            "fingerprint": fingerprint,
        }


def kb_retrieve_node(state: DiagnosticState) -> DiagnosticState:
    """
    检索节点：从知识库检索相关条目

    - 首轮：用 平台 + error_lines + 日志尾部 作为查询
    - 补充轮：用 LLM 给出的 follow_up_query
    - 结果按 entry id 去重后累积
    """
    with timer("diag:Retrieve节点"):
        kb = _get_kb()
        platform = state.get("platform", "unknown")
        parsed = state.get("parsed_log", {}) or {}
        rounds = state.get("retrieval_rounds", 0)

        # 构建查询文本：首轮用日志特征，补充轮用 follow_up_query（放在 llm_output）
        llm_output = state.get("llm_output", {}) or {}
        follow_up = llm_output.get("follow_up_query", "") if rounds > 0 else ""

        if follow_up:
            query = follow_up
        else:
            error_lines = parsed.get("error_lines", []) or []
            query = " ".join([platform] + error_lines[:5])
            if not query.strip():
                # 解析失败时兜底：取日志尾部 800 字符
                log_text = state.get("log_text", "")
                query = log_text[-800:] if log_text else ""

        if not query.strip() or kb is None or not kb.is_available:
            return {
                "kb_hits": state.get("kb_hits", []),
                "kb_context": state.get("kb_context", ""),
                "kb_available": kb is not None and kb.is_available,
                "retrieval_rounds": rounds + 1,
            }

        try:
            from config import RAG_KB_TOP_K
            top_k = RAG_KB_TOP_K
        except Exception:
            top_k = 3

        hits = kb.search(query, platform=platform, top_k=top_k)

        # 去重累积（首轮覆盖，补充轮追加）
        existing = state.get("kb_hits", [])
        seen_ids = {h.get("entry", {}).get("id", "") for h in existing}
        merged = list(existing)
        new_count = 0
        for hit in hits:
            hit_dict = hit.model_dump()
            eid = hit.entry.id
            if eid in seen_ids:
                continue
            seen_ids.add(eid)
            merged.append(hit_dict)
            new_count += 1

        logger.info(
            "[诊断Retrieve] 第 %d 轮检索: query=%r, 新命中 %d/%d 条",
            rounds + 1, query[:60], new_count, len(hits),
        )

        # 生成注入 Prompt 的上下文
        kb_context = ""
        if merged:
            try:
                from knowledge_base import KBSearchHit
                kb_context = _format_kb_context([KBSearchHit.model_validate(h) for h in merged])
            except Exception:
                kb_context = ""

        return {
            "kb_hits": merged,
            "kb_context": kb_context,
            "kb_available": True,
            "retrieval_rounds": rounds + 1,
        }


def _format_kb_context(hits) -> str:
    """format_context 的间接引用（便于测试 patch KB 格式化行为）"""
    from knowledge_base import KnowledgeBase
    return KnowledgeBase.format_context(hits)


def kb_diagnose_node(state: DiagnosticState) -> DiagnosticState:
    """
    诊断节点：LLM 结构化生成（诊断报告 + 检索决策）

    失败时不抛异常，设置 error_message 由条件边路由到降级节点。
    """
    with timer("diag:Diagnose节点(LLM)", record=True):
        platform = state.get("platform", "unknown")
        parsed = state.get("parsed_log", {}) or {}
        error_stats = state.get("error_stats", {}) or {}
        kb_context = state.get("kb_context", "") or ""
        kb_hits = state.get("kb_hits", [])

        # 日志预览（与主链路 MAX_LOG_LENGTH 对齐）
        try:
            from config import MAX_LOG_LENGTH
        except Exception:
            MAX_LOG_LENGTH = 6000
        log_text = state.get("log_text", "")
        log_preview = parsed.get("truncated_log") or log_text[:MAX_LOG_LENGTH]

        stats_block = "（无统计数据）"
        if error_stats:
            try:
                stats_block = "```json\n" + __import__("json").dumps(
                    error_stats, ensure_ascii=False, default=str
                )[:1500] + "\n```"
            except Exception:
                stats_block = "（统计数据序列化失败）"

        user_prompt = _USER_PROMPT_TEMPLATE.format(
            platform=platform,
            log_preview=log_preview,
            stats_block=stats_block,
            kb_context=kb_context if kb_context.strip() else "（知识库无相关条目）",
        )

        system_prompt = _SYSTEM_PROMPT_DIAGNOSER.replace(
            "{schema}",
            json.dumps(DiagnosisOutput.model_json_schema(), indent=2, ensure_ascii=False),
        )

        try:
            output = _call_llm_structured(DiagnosisOutput, system_prompt, user_prompt)

            if isinstance(output, DiagnosisOutput):
                output_dict = output.model_dump()
            elif isinstance(output, dict):
                # 兜底校验（best-effort 解析路径返回 dict 的情况）
                output_dict = DiagnosisOutput.model_validate(output).model_dump()
            else:
                raise TypeError(f"意外的输出类型: {type(output).__name__}")

            logger.info(
                "[诊断Diagnose] 完成: need_more=%s, severity=%s",
                output_dict.get("need_more_evidence"),
                output_dict.get("report", {}).get("severity"),
            )
            return {"llm_output": output_dict}

        except Exception as e:
            logger.error("[诊断Diagnose] LLM 调用失败: %s: %s", type(e).__name__, str(e)[:200])
            return {
                "error_message": f"诊断 LLM 调用失败: {type(e).__name__}: {str(e)[:200]}",
            }


def kb_synthesize_node(state: DiagnosticState) -> DiagnosticState:
    """
    合成节点：安全校验 + 报告定稿（纯确定性，不调用 LLM）

    1. 提取全部命令做安全校验（复用 agent_tools.validate_command_safety）
    2. dangerous/review 命令更新 safety_level 并写入 security_warning
    3. probability 归一化 + Pydantic 校验
    """
    with timer("diag:Synthesize节点"):
        llm_output = state.get("llm_output", {}) or {}
        report = llm_output.get("report", {}) or {}
        kb_hits = state.get("kb_hits", [])

        if not report:
            return {"final_report": _create_fallback_report(
                state.get("error_message") or "诊断输出为空"
            )}

        # ---- 收集命令 ----
        commands: list[str] = []
        for fix in report.get("fix_suggestions", []):
            cmd = (fix.get("command") or "").strip()
            if cmd:
                commands.append(cmd)
        debug_cmds = [c for c in report.get("debug_commands", []) if c and c.strip()]
        commands.extend(debug_cmds)

        # ---- 安全校验 ----
        security_warning = ""
        if commands:
            validation = validate_command_safety(commands)
            overall = validation.get("overall_safety", "safe")
            cmd_map = {d["command"]: d for d in validation.get("details", [])}

            for fix in report.get("fix_suggestions", []):
                cmd = (fix.get("command") or "").strip()
                if cmd in cmd_map:
                    fix["safety_level"] = cmd_map[cmd]["safety_level"]

            if overall in ("dangerous", "review"):
                risky = [
                    d for d in validation.get("details", [])
                    if d.get("safety_level") in ("dangerous", "review")
                ]
                lines = ["⚠️ 以下命令存在安全风险，请人工审查后执行："]
                for d in risky:
                    emoji = "🔴" if d["safety_level"] == "dangerous" else "🟡"
                    lines.append(f"- {emoji} `{d['command']}`: {d.get('reason', 'N/A')}")
                security_warning = "\n".join(lines)

        # ---- 引用知识条目 ----
        citations = [
            {
                "entry_id": h.get("entry", {}).get("id", ""),
                "title": h.get("entry", {}).get("title", ""),
                "score": h.get("score", 0.0),
            }
            for h in kb_hits
        ][:3]

        # ---- probability 归一化 ----
        root_causes = report.get("root_causes", [])
        if root_causes:
            total = sum(c.get("probability", 0) for c in root_causes)
            if total > 0 and total != 100:
                for c in root_causes:
                    c["probability"] = round(c["probability"] * 100 / total)
                diff = 100 - sum(c["probability"] for c in root_causes)
                if diff and root_causes:
                    root_causes[0]["probability"] += diff

        # ---- 组装 + 校验 ----
        final = {
            **report,
            "platform": state.get("platform", report.get("platform", "unknown")),
            "kb_references": citations,
            "kb_used": bool(citations),
            "security_warning": security_warning,
        }

        try:
            validated = DiagnosisReport.model_validate(final)
            final = validated.model_dump()
        except Exception as e:
            logger.warning("[诊断Synthesize] 报告校验失败，降级处理: %s", e)
            return {"final_report": _create_fallback_report(f"诊断报告格式异常: {str(e)[:120]}")}

        return {"final_report": final}


def kb_fallback_node(state: DiagnosticState) -> DiagnosticState:
    """
    降级节点：LLM 链路不可用时，退回主链路 analyze_log()

    目标：任何情况下都能返回可用报告。
    """
    with timer("diag:Fallback节点"):
        logger.info("[诊断Fallback] 降级到主链路 analyze_log()")
        log_text = state.get("log_text", "")
        try:
            from analyzer import analyze_log
            result = analyze_log(log_text)

            if hasattr(result, "model_dump"):
                result = result.model_dump()

            # 转换为 DiagnosisReport 兼容结构
            fallback_report = {
                "error_summary": result.get("error_summary", "分析过程异常"),
                "error_detail": result.get("error_detail", ""),
                "platform": state.get("platform", "unknown"),
                "root_causes": result.get("root_causes", []),
                "fix_suggestions": [
                    {
                        "title": f.get("title", ""),
                        "description": f.get("description", ""),
                        "command": f.get("command", ""),
                        "safety_level": f.get("safety_level", "safe"),
                    }
                    for f in result.get("fix_suggestions", [])
                ],
                "debug_commands": result.get("debug_commands", []),
                "severity": result.get("severity", "medium"),
                "prevention": result.get("prevention", []),
                "kb_references": [],
                "kb_used": False,
                "security_warning": result.get("security_warning", ""),
            }
            try:
                fallback_report = DiagnosisReport.model_validate(fallback_report).model_dump()
            except Exception:
                fallback_report = _create_fallback_report("降级报告格式异常")

            return {"final_report": fallback_report, "fallback_used": True}

        except Exception as e:
            logger.error("[诊断Fallback] 降级分析失败: %s", e)
            return {
                "final_report": _create_fallback_report(f"降级分析失败: {type(e).__name__}"),
                "fallback_used": True,
                "error_message": f"降级分析失败: {type(e).__name__}: {str(e)[:200]}",
            }


def _create_fallback_report(warning: str) -> dict:
    """创建最小安全报告"""
    return DiagnosisReport(
        error_summary="诊断过程异常",
        error_detail="诊断 Agent 链路异常，已降级到安全默认值",
        root_causes=[RootCause(description="日志内容不足或链路异常", probability=100)],
        severity="medium",
        security_warning=warning,
    ).model_dump()


# ============================================================
#  条件边
# ============================================================

def route_after_ingest(state: DiagnosticState) -> str:
    """Ingest 后恒走 Retrieve（KB 不可用时节点内部自行跳过）"""
    return "retrieve"


def route_after_diagnose(state: DiagnosticState) -> str:
    """
    Diagnose 之后：
    - LLM 失败（error_message 且无 llm_output）→ fallback
    - need_more_evidence 且未达轮次上限且有 follow_up_query → retrieve
    - 否则 → synthesize
    """
    llm_output = state.get("llm_output", {}) or {}
    if not llm_output:
        return "fallback"

    rounds = state.get("retrieval_rounds", 0)
    need_more = llm_output.get("need_more_evidence", False)
    follow_up = (llm_output.get("follow_up_query", "") or "").strip()

    if need_more and follow_up and rounds < 1 + MAX_RETRIEVAL_ROUNDS:
        logger.info("[诊断路由] 证据不足，发起补充检索 (round=%d)", rounds + 1)
        return "retrieve"

    return "synthesize"


# ============================================================
#  构建状态图
# ============================================================

def build_diagnostic_graph() -> Any:
    """
    构建并编译诊断状态图

    图结构：
    [*] → Ingest → Retrieve → Diagnose → (more evidence?) → Retrieve（循环）→ Synthesize → [*]
                                          \→ (llm 失败) → Fallback → [*]

    返回:
        编译后的 LangGraph 图
    """
    builder = StateGraph(DiagnosticState)

    builder.add_node("ingest", kb_ingest_node)
    builder.add_node("retrieve", kb_retrieve_node)
    builder.add_node("diagnose", kb_diagnose_node)
    builder.add_node("synthesize", kb_synthesize_node)
    builder.add_node("fallback", kb_fallback_node)

    builder.set_entry_point("ingest")
    builder.add_edge("ingest", "retrieve")
    builder.add_edge("retrieve", "diagnose")
    builder.add_conditional_edges(
        "diagnose",
        route_after_diagnose,
        {
            "retrieve": "retrieve",
            "synthesize": "synthesize",
            "fallback": "fallback",
        },
    )
    builder.add_edge("synthesize", END)
    builder.add_edge("fallback", END)

    graph = builder.compile()
    logger.info("诊断 Agent 状态图编译成功")
    return graph


_diagnostic_graph = None
_diag_graph_initialized = False


def get_diagnostic_graph() -> Any:
    """获取编译后的诊断图单例"""
    global _diagnostic_graph, _diag_graph_initialized
    if not _diag_graph_initialized:
        _diagnostic_graph = build_diagnostic_graph()
        _diag_graph_initialized = True
    return _diagnostic_graph


def _reset_diagnostic_graph():
    """重置图单例（测试用）"""
    global _diagnostic_graph, _diag_graph_initialized
    _diagnostic_graph = None
    _diag_graph_initialized = False


# ============================================================
#  顶层入口
# ============================================================

def diagnose_log(log_text: str) -> dict:
    """
    诊断入口：日志文本 → 诊断报告 dict（DiagnosisReport 结构）

    参数:
        log_text: 用户粘贴的原始日志

    返回:
        DiagnosisReport.model_dump() 形式的 dict

    异常:
        极端情况下（图本身崩溃）抛出异常，由调用方决定策略
    """
    graph = get_diagnostic_graph()
    initial_state: DiagnosticState = {
        "log_text": log_text,
        "kb_hits": [],
        "kb_context": "",
        "retrieval_rounds": 0,
        "error_message": "",
        "fallback_used": False,
    }
    final_state = graph.invoke(initial_state)
    final_report = final_state.get("final_report", {})

    if not final_report:
        raise RuntimeError("诊断图未产出报告: " + (final_state.get("error_message") or "未知原因"))

    return final_report
