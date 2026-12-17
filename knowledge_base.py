# knowledge_base.py - 日志知识库（RAG 检索层）
#
# 职责：
# 1. 定义 KnowledgeEntry（知识条目）与 KBSearchHit（检索命中）数据模型
# 2. FallbackEmbedder：纯 Python 实现的 384 维哈希嵌入，无 torch 依赖时兜底
# 3. KnowledgeBase：基于 Qdrant 的向量检索 + 关键词混合召回
#    - 加载种子知识（knowledge/seed_knowledge.json）
#    - 支持运行时动态添加/删除条目（如诊断结论回写）
#    - format_context() 生成注入 Prompt 的 Markdown 上下文
#
# 设计原则（与 cache_engine.py 保持一致）：
# - 零侵入：所有公共接口失败时静默降级，绝不向调用方抛异常
# - 零外部依赖：Embedding 全部本地运行；sentence-transformers 不可用时
#   自动切换 FallbackEmbedder（关键词级召回，效果略降但可用）
# - 混合检索：向量相似度为主（0.7 权重）+ error_patterns 关键词命中加分（0.3），
#   提升可解释性（matched_via 标注召回来源）

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from utils.performance import timer

logger = logging.getLogger(__name__)


# ============================================================
#  数据模型
# ============================================================

class KBFixItem(BaseModel):
    """知识条目中的单条修复建议（比 models.FixSuggestion 更宽松，便于手写维护）"""
    title: str = Field(..., description="修复方案标题")
    description: str = Field(default="", description="修复步骤说明")
    command: str = Field(default="", description="修复命令（可为空）")


class KnowledgeEntry(BaseModel):
    """
    单条日志知识（错误模式 + 诊断结论 + 修复方案）

    symptom_text 是向量检索的主要语料：
    建议包含「平台名 + 错误关键字 + 症状描述」，写入后不可直接改
    （改 = 删旧条目 + add_entry 重新入向量库）
    """
    id: str = Field(..., description="条目唯一 ID（稳定哈希或人工命名）")
    title: str = Field(..., description="条目标题，如「npm ERESOLVE 依赖冲突」")
    platform: str = Field(default="unknown", description="所属平台，如 npm / pip / docker / system")
    symptom_text: str = Field(..., description="症状描述（向量检索主语料）")
    error_patterns: list[str] = Field(
        default_factory=list,
        description="精确匹配的关键词/正则片段（混合召回加分项），如 ['ERESOLVE', 'could not resolve']",
    )
    diagnosis: str = Field(..., description="诊断结论")
    root_cause_hints: list[str] = Field(default_factory=list, description="根因提示列表")
    fix_suggestions: list[KBFixItem] = Field(default_factory=list, description="修复方案列表")
    debug_commands: list[str] = Field(default_factory=list, description="排查命令")
    prevention: list[str] = Field(default_factory=list, description="预防措施")
    references: list[str] = Field(default_factory=list, description="参考链接")
    tags: list[str] = Field(default_factory=list, description="自由标签")


class KBSearchHit(BaseModel):
    """单条检索命中"""
    entry: KnowledgeEntry
    score: float = Field(..., description="综合得分 [0, 1]")
    vector_score: float = Field(default=0.0, description="向量相似度分量")
    keyword_score: float = Field(default=0.0, description="关键词命中分量")
    matched_via: str = Field(default="vector", description="召回来源: vector / keyword / hybrid")


# ============================================================
#  FallbackEmbedder（纯 Python 哈希嵌入，384 维）
# ============================================================

def _simple_tokenize(text: str) -> list[str]:
    """
    轻量分词：ASCII 词 + 中文单字 + 中文相邻 bigram

    不依赖 jieba 等外部库；中文 bigram 缓解单字粒度过细的问题。
    """
    tokens: list[str] = []
    # ASCII 词（含错误码风格片段，如 ERESOLVE、eaddrinuse）
    for w in re.findall(r"[a-z0-9_]{2,}", text.lower()):
        tokens.append(w)
    # 中文字符序列 → 单字 + 相邻 bigram
    cjk_runs = re.findall(r"[\u4e00-\u9fff]{2,}", text)
    for run in cjk_runs:
        for ch in run:
            tokens.append(ch)
        for i in range(len(run) - 1):
            tokens.append(run[i:i + 2])
    return tokens


class FallbackEmbedder:
    """
    纯 Python 哈希嵌入器（384 维）

    原理：token → 稳定哈希 → 落入固定桶，TF 加权，L2 归一化。
    无任何第三方依赖；语义泛化能力弱于真模型，
    但关键词级召回稳定，作为 sentence-transformers 不可用时的兜底。
    """

    DIM = 384

    def encode(self, text: str) -> list[float]:
        vec = [0.0] * self.DIM
        tokens = _simple_tokenize(text)
        if not tokens:
            return vec
        for tok in tokens:
            idx = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16) % self.DIM
            vec[idx] += 1.0
        norm = sum(v * v for v in vec) ** 0.5
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec


# ============================================================
#  工具函数
# ============================================================

_NOISE_RES = [
    (re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?"), "<TS>"),
    (re.compile(r"0x[0-9a-fA-F]+"), "<HEX>"),
    (re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.IGNORECASE), "<UUID>"),
    (re.compile(r"/tmp/[a-zA-Z0-9]+/"), "/tmp/<HASH>/"),
    (re.compile(r"\s+"), " "),
]


def normalize_kb_text(text: str) -> str:
    """轻量标准化：去时间戳/内存地址/UUID/哈希路径，合并空白（不转小写，保留错误码大小写）"""
    for pattern, repl in _NOISE_RES:
        text = pattern.sub(repl, text)
    return text.strip()


def entry_query_text(entry: KnowledgeEntry) -> str:
    """构建条目入库用的 embedding 文本（标题 + 症状 + 关键词）"""
    return " | ".join(
        [entry.platform, entry.title, entry.symptom_text, " ".join(entry.error_patterns)]
    )


def _cosine(a: list[float], b: list[float]) -> float:
    """余弦相似度（向量已 L2 归一化时等价于点积）"""
    return sum(x * y for x, y in zip(a, b))


# ============================================================
#  KnowledgeBase 主类
# ============================================================

class KnowledgeBase:
    """
    日志知识库

    组件：
    - Embedder: sentence-transformers 优先，失败自动降级 FallbackEmbedder
    - Qdrant: 本地持久化路径或内存模式，collection = log_knowledge_base

    所有公共方法失败时记录 warning 并返回安全默认值，绝不抛异常。
    """

    def __init__(
        self,
        embedding_model: str = "all-MiniLM-L6-v2",
        qdrant_path: Optional[str] = None,
        collection_name: str = "log_knowledge_base",
        vector_size: int = 384,
    ):
        self._collection_name = collection_name
        self._vector_size = vector_size
        self._available = False
        self._entries: dict[str, KnowledgeEntry] = {}  # id -> entry 内存索引

        # ---- Embedder 选择 ----
        self._embedder: Any = None
        self._embedder_type = "fallback"
        try:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(embedding_model)
            self._embedder_type = "sentence-transformers"
            logger.info("[KB] Embedding 模型加载成功: %s", embedding_model)
        except Exception as e:
            self._embedder = FallbackEmbedder()
            logger.warning(
                "[KB] sentence-transformers 不可用，使用 FallbackEmbedder 兜底: %s",
                type(e).__name__,
            )

        # ---- Qdrant 初始化 ----
        self._client: Any = None
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams

            if qdrant_path:
                self._client = QdrantClient(path=qdrant_path)
            else:
                self._client = QdrantClient(":memory:")

            existing = [c.name for c in self._client.get_collections().collections]
            if self._collection_name not in existing:
                self._client.create_collection(
                    collection_name=self._collection_name,
                    vectors_config=VectorParams(
                        size=self._vector_size, distance=Distance.COSINE
                    ),
                )
            self._available = True
            logger.info(
                "[KB] Qdrant 初始化成功 (path=%s, collection=%s)",
                qdrant_path or "memory", self._collection_name,
            )
        except Exception as e:
            logger.warning("[KB] Qdrant 初始化失败，知识库不可用: %s", e)

    # --------------------------------------------------------
    #  状态属性
    # --------------------------------------------------------

    @property
    def is_available(self) -> bool:
        """知识库是否可用（Qdrant 就绪）"""
        return self._available

    @property
    def embedder_type(self) -> str:
        return self._embedder_type

    def count(self) -> int:
        """当前条目数（内存索引口径）"""
        return len(self._entries)

    # --------------------------------------------------------
    #  Embedding
    # --------------------------------------------------------

    def _embed(self, text: str) -> Optional[list[float]]:
        try:
            normalized = normalize_kb_text(text)
            vec = self._embedder.encode(normalized)
            if hasattr(vec, "tolist"):
                vec = vec.tolist()
            return vec
        except Exception as e:
            logger.warning("[KB] Embedding 计算失败: %s", e)
            return None

    # --------------------------------------------------------
    #  条目管理
    # --------------------------------------------------------

    def add_entry(self, entry: KnowledgeEntry) -> bool:
        """
        添加（或覆盖）一条知识并写入向量库

        返回:
            True = 成功；False = 失败（知识库不可用或 embedding 失败）
        """
        if not self._available:
            logger.warning("[KB] 知识库不可用，跳过 add_entry: %s", entry.id)
            return False

        with timer("kb:add_entry"):
            try:
                from qdrant_client.models import PointStruct

                vector = self._embed(entry_query_text(entry))
                if vector is None:
                    return False

                point_id = int(
                    hashlib.md5(entry.id.encode("utf-8")).hexdigest()[:16], 16
                ) % (2**63)

                payload = entry.model_dump()
                self._client.upsert(
                    collection_name=self._collection_name,
                    points=[PointStruct(id=point_id, vector=vector, payload=payload)],
                )
                self._entries[entry.id] = entry
                logger.info("[KB] 条目已写入: %s (%s)", entry.id, entry.title)
                return True

            except Exception as e:
                logger.warning("[KB] add_entry 失败 (%s): %s", entry.id, e)
                return False

    def remove_entry(self, entry_id: str) -> bool:
        """删除一条知识（向量库 + 内存索引）；id 不存在时返回 False"""
        if not self._available:
            return False
        if entry_id not in self._entries:
            return False
        try:
            point_id = int(hashlib.md5(entry_id.encode("utf-8")).hexdigest()[:16], 16) % (2**63)
            self._client.delete(collection_name=self._collection_name, points_selector=[point_id])
            self._entries.pop(entry_id, None)
            return True
        except Exception as e:
            logger.warning("[KB] remove_entry 失败 (%s): %s", entry_id, e)
            return False

    def get_entry(self, entry_id: str) -> Optional[KnowledgeEntry]:
        return self._entries.get(entry_id)

    def list_entries(self) -> list[KnowledgeEntry]:
        return list(self._entries.values())

    # --------------------------------------------------------
    #  种子加载
    # --------------------------------------------------------

    def load_seed(self, seed_path: str | Path) -> int:
        """
        从 JSON 文件加载种子知识

        JSON 格式: [{...KnowledgeEntry 字段...}, ...]
        已存在的 id 会被覆盖（幂等）。

        返回:
            成功写入的条数（失败返回 0）
        """
        path = Path(seed_path)
        if not path.exists():
            logger.warning("[KB] 种子文件不存在: %s", path)
            return 0

        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as e:
            logger.warning("[KB] 种子文件解析失败 (%s): %s", path, e)
            return 0

        loaded = 0
        for item in data:
            try:
                entry = KnowledgeEntry.model_validate(item)
                if self.add_entry(entry):
                    loaded += 1
            except Exception as e:
                logger.warning("[KB] 种子条目校验失败 (%s): %s", item.get("id", "?"), e)

        logger.info("[KB] 种子加载完成: %d/%d 条", loaded, len(data))
        return loaded

    # --------------------------------------------------------
    #  检索
    # --------------------------------------------------------

    def search(
        self,
        query: str,
        platform: Optional[str] = None,
        top_k: int = 3,
        score_threshold: float = 0.15,
    ) -> list[KBSearchHit]:
        """
        混合检索知识库

        流程：
        1. 向量检索 top_k * 3 条候选（platform 过滤可选）
        2. error_patterns 关键词命中加分
        3. 综合分 = 0.7 * vector_score + 0.3 * keyword_score，取 top_k

        参数:
            query: 查询文本（建议 平台 + 错误关键字 + 症状）
            platform: 平台过滤（None = 不过滤）
            top_k: 返回条数
            score_threshold: 综合分下限，低于此值丢弃

        返回:
            按综合分降序的 KBSearchHit 列表；知识库不可用时返回 []
        """
        if not self._available:
            return []

        with timer("kb:search", record=True):
            try:
                from qdrant_client.models import FieldCondition, Filter, MatchValue

                if not query or not query.strip():
                    return []

                query_vector = self._embed(query)
                if query_vector is None:
                    return []

                query_filter = None
                if platform:
                    query_filter = Filter(
                        must=[FieldCondition(key="platform", match=MatchValue(value=platform))]
                    )

                results = self._client.query_points(
                    collection_name=self._collection_name,
                    query=query_vector,
                    query_filter=query_filter,
                    limit=max(top_k * 3, 10),
                    with_payload=True,
                    with_vectors=False,
                )

                normalized_query = normalize_kb_text(query).lower()
                hits: list[KBSearchHit] = []

                for point in results.points:
                    try:
                        entry = KnowledgeEntry.model_validate(point.payload)
                    except Exception:
                        continue

                    vscore = max(0.0, min(1.0, float(point.score)))

                    # 关键词命中分量：命中的 pattern 数 / pattern 总数（无 pattern 记 0）
                    matched = [
                        p for p in entry.error_patterns
                        if p.strip() and p.lower() in normalized_query
                    ]
                    if entry.error_patterns and matched:
                        kscore = len(matched) / len(entry.error_patterns)
                    elif entry.error_patterns:
                        kscore = 0.0
                    else:
                        kscore = 0.0

                    combined = 0.7 * vscore + 0.3 * kscore

                    if kscore > 0 and vscore < score_threshold:
                        # 关键词强命中但向量分极低：仍保留（matched_via=keyword）
                        pass

                    if combined < score_threshold and kscore == 0:
                        continue

                    if matched and kscore > 0:
                        via = "hybrid" if vscore >= score_threshold else "keyword"
                    else:
                        via = "vector"

                    hits.append(KBSearchHit(
                        entry=entry,
                        score=round(combined, 4),
                        vector_score=round(vscore, 4),
                        keyword_score=round(kscore, 4),
                        matched_via=via,
                    ))

                hits.sort(key=lambda h: h.score, reverse=True)
                return hits[:top_k]

            except Exception as e:
                logger.warning("[KB] 检索失败: %s", e)
                return []

    # --------------------------------------------------------
    #  Prompt 上下文
    # --------------------------------------------------------

    @staticmethod
    def format_context(hits: list[KBSearchHit], max_chars: int = 3000) -> str:
        """
        将检索结果格式化为注入 Prompt 的 Markdown 上下文

        参数:
            hits: search() 的返回值
            max_chars: 输出最大字符数（超长截断）

        返回:
            Markdown 字符串；hits 为空时返回 ""
        """
        if not hits:
            return ""

        blocks: list[str] = []
        total = 0
        for i, hit in enumerate(hits, 1):
            e = hit.entry
            fixes = []
            for f in e.fix_suggestions:
                cmd = f" (`{f.command}`)" if f.command else ""
                fixes.append(f"  - {f.title}{cmd}: {f.description}" if f.description else f"  - {f.title}{cmd}")

            debug = ""
            if e.debug_commands:
                debug = "  排查命令: `" + "`, `".join(e.debug_commands[:3]) + "`\n"

            refs = ""
            if e.references:
                refs = "  参考: " + "; ".join(e.references[:2]) + "\n"

            block = (
                f"### 知识[{i}] {e.title} (相关度 {hit.score:.2f}, 平台: {e.platform})\n"
                f"症状: {e.symptom_text}\n"
                f"诊断: {e.diagnosis}\n"
                + (f"根因提示: {'; '.join(e.root_cause_hints[:3])}\n" if e.root_cause_hints else "")
                + ("".join(fixes[:3]) + "\n" if fixes else "")
                + (debug if debug else "")
                + (refs if refs else "")
            )
            if total + len(block) > max_chars and blocks:
                break
            blocks.append(block)
            total += len(block)

        header = f"以下是知识库检索到的 {len(blocks)} 条相关运维知识，供诊断时参考：\n\n"
        footer = "\n注意：以上是历史知识，需结合当前日志判断是否适用，不要照搬。"
        return header + "\n".join(blocks) + footer
