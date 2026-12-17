# rag_cli.py - RAG 知识库 / 诊断 Agent 命令行入口
#
# 用法示例：
#   python rag_cli.py stats                       # 查看知识库状态
#   python rag_cli.py search "ERESOLVE"           # 检索知识库
#   python rag_cli.py search "npm install 失败" --platform npm --top-k 5
#   python rag_cli.py diagnose error.log          # 诊断日志文件（需 LLM）
#   python rag_cli.py diagnose --text "日志原文"   # 直接诊断文本（需 LLM）
#   python rag_cli.py add entry.json             # 添加知识条目
#   python rag_cli.py rebuild                     # 重建知识库（重新加载种子）
#
# search / stats / rebuild 不依赖 LLM；diagnose 需要 .env 中配置 API Key

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pydantic import ValidationError


def _build_kb():
    """构建知识库实例（种子加载 + 兜底嵌入）"""
    from knowledge_base import KnowledgeBase
    from config import RAG_KB_QDRANT_PATH, RAG_KB_SEED_PATH, CACHE_EMBEDDING_MODEL

    kb = KnowledgeBase(
        embedding_model=CACHE_EMBEDDING_MODEL,
        qdrant_path=RAG_KB_QDRANT_PATH or None,
    )
    if not kb.is_available:
        print("❌ 知识库不可用（qdrant-client 未安装？）", file=sys.stderr)
        sys.exit(2)
    loaded = kb.load_seed(RAG_KB_SEED_PATH)
    return kb, loaded


def cmd_stats(args) -> int:
    kb, loaded = _build_kb()
    print(f"知识库状态")
    print(f"  可用:        {kb.is_available}")
    print(f"  Embedder:    {kb.embedder_type}")
    print(f"  种子加载:    {loaded} 条")
    print(f"  内存索引:    {kb.count()} 条")
    for e in kb.list_entries():
        print(f"    - [{e.platform}] {e.id}: {e.title}")
    return 0


def cmd_search(args) -> int:
    kb, _ = _build_kb()
    hits = kb.search(args.query, platform=args.platform, top_k=args.top_k)
    if not hits:
        print("（无命中）")
        return 1

    print(f"检索到 {len(hits)} 条（query={args.query!r}）:\n")
    for i, hit in enumerate(hits, 1):
        e = hit.entry
        print(f"[{i}] {e.title}  (score={hit.score:.3f}, via={hit.matched_via}, platform={e.platform})")
        print(f"    诊断: {e.diagnosis}")
        for f in e.fix_suggestions[:3]:
            cmd_part = f"  `$ {f.command}`" if f.command else ""
            print(f"    - {f.title}{cmd_part}")
        print()
    return 0


def cmd_diagnose(args) -> int:
    log_text = ""
    if args.text:
        log_text = args.text
    elif args.logfile:
        p = Path(args.logfile)
        if not p.exists():
            print(f"❌ 文件不存在: {p}", file=sys.stderr)
            return 1
        log_text = p.read_text(encoding="utf-8", errors="replace")
    else:
        print("❌ 需要 --text 或日志文件路径", file=sys.stderr)
        return 1

    from diagnostic_agent import diagnose_log
    report = diagnose_log(log_text)

    print("=" * 60)
    print(f"诊断结论: {report.get('error_summary')}")
    print(f"平台: {report.get('platform')}   严重度: {report.get('severity')}")
    print(f"知识库: {'已引用 %d 条' % len(report.get('kb_references', [])) if report.get('kb_used') else '未命中'}")
    print("-" * 60)
    if report.get("root_causes"):
        print("根因:")
        for rc in report["root_causes"]:
            print(f"  - ({rc.get('probability')}%) {rc.get('description')}")
    if report.get("fix_suggestions"):
        print("修复建议:")
        for f in report["fix_suggestions"]:
            cmd_part = f"  `$ {f['command']}`" if f.get("command") else ""
            print(f"  - [{f.get('safety_level', 'safe')}] {f.get('title')}{cmd_part}")
            if f.get("description"):
                print(f"      {f['description']}")
    if report.get("debug_commands"):
        print("排查命令: " + ", ".join("`%s`" % c for c in report["debug_commands"]))
    if report.get("security_warning"):
        print("\n" + report["security_warning"])
    print("=" * 60)
    return 0


def cmd_add(args) -> int:
    p = Path(args.entry_file)
    if not p.exists():
        print(f"❌ 文件不存在: {p}", file=sys.stderr)
        return 1

    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        print(f"❌ JSON 解析失败: {e}", file=sys.stderr)
        return 1

    # 支持单条 dict 或数组
    items = data if isinstance(data, list) else [data]

    kb, _ = _build_kb()
    from knowledge_base import KnowledgeEntry

    ok = 0
    for item in items:
        try:
            entry = KnowledgeEntry.model_validate(item)
            if kb.add_entry(entry):
                ok += 1
                print(f"✅ 已添加: {entry.id} ({entry.title})")
        except ValidationError as e:
            print(f"❌ 条目校验失败 ({item.get('id', '?')}): {e}", file=sys.stderr)
    print(f"\n完成: {ok}/{len(items)} 条写入（动态条目仅存在于当前实例，"
          f"持久化需配置 RAG_KB_QDRANT_PATH 或合入种子文件）")
    return 0 if ok else 1


def cmd_rebuild(args) -> int:
    from config import RAG_KB_QDRANT_PATH
    import shutil

    kb_path = RAG_KB_QDRANT_PATH
    if kb_path and Path(kb_path).exists():
        shutil.rmtree(kb_path)
        print(f"🗑️  已清除旧库: {kb_path}")
    kb, loaded = _build_kb()
    print(f"✅ 重建完成: {loaded} 条种子知识 (embedder={kb.embedder_type})")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="rag_cli",
        description="LogGazer RAG 模块 CLI：日志知识库检索 + 诊断 Agent",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_stats = sub.add_parser("stats", help="查看知识库状态")
    p_stats.set_defaults(func=cmd_stats)

    p_search = sub.add_parser("search", help="检索知识库")
    p_search.add_argument("query", help="查询文本（平台+错误关键字+症状）")
    p_search.add_argument("--platform", default=None, help="平台过滤（如 npm/pip/docker）")
    p_search.add_argument("--top-k", type=int, default=3, help="返回条数（默认 3）")
    p_search.set_defaults(func=cmd_search)

    p_diag = sub.add_parser("diagnose", help="诊断日志（需 LLM API Key）")
    p_diag.add_argument("logfile", nargs="?", default=None, help="日志文件路径")
    p_diag.add_argument("--text", default=None, help="直接传入日志文本")
    p_diag.set_defaults(func=cmd_diagnose)

    p_add = sub.add_parser("add", help="添加知识条目（JSON 文件）")
    p_add.add_argument("entry_file", help="条目 JSON 文件路径")
    p_add.set_defaults(func=cmd_add)

    p_rebuild = sub.add_parser("rebuild", help="重建知识库（重新加载种子）")
    p_rebuild.set_defaults(func=cmd_rebuild)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
