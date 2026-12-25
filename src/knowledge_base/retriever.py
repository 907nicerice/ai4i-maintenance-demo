"""维护知识库加载与 BM25 检索。

知识库由 Markdown 排查卡组成，每张卡按二级标题切成片段。检索结果保留文档编号、
标题、原文片段、出处和适用范围，供智能体和幻觉抽检追溯。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from src.config import KB_DIR
from src.knowledge_base.bm25 import BM25Okapi, tokenize

HEADING_RE = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)
SNIPPET_CHARS = 700


def _parse_front_matter(text: str) -> tuple[dict, str]:
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text
    meta: dict = {}
    for line in parts[1].splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue
        key, value = line.split(":", 1)
        value = value.strip()
        if value.startswith("[") and value.endswith("]"):
            value = [item.strip() for item in value[1:-1].split(",") if item.strip()]
        meta[key.strip()] = value
    return meta, parts[2].strip()


def _split_sections(body: str) -> list[tuple[str, str]]:
    matches = list(HEADING_RE.finditer(body))
    if not matches:
        return [("正文", body)]
    sections = []
    for i, match in enumerate(matches):
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        heading = match.group(1).strip()
        content = body[start:end].strip()
        if content:
            sections.append((heading, content))
    return sections


def load_chunks(kb_dir: str | Path = KB_DIR) -> list[dict]:
    """读取所有 Markdown 排查卡并切成可检索片段。"""
    cards_dir = Path(kb_dir) / "cards"
    chunks: list[dict] = []
    for path in sorted(cards_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        meta, body = _parse_front_matter(text)
        doc_id = meta.get("id", path.stem)
        title = meta.get("title", path.stem)
        modes = meta.get("modes", [])
        if isinstance(modes, str):
            modes = [modes]
        source = meta.get("source", "")
        scope = meta.get("scope", "")
        version = meta.get("version", "")
        for idx, (heading, content) in enumerate(_split_sections(body)):
            chunks.append(
                {
                    "chunk_id": f"{doc_id}#{idx + 1}",
                    "doc_id": doc_id,
                    "title": title,
                    "section": heading,
                    "text": f"{title}｜{heading}\n{content}",
                    "modes": modes,
                    "source": source,
                    "scope": scope,
                    "version": version,
                    "path": str(path),
                }
            )
    return chunks


class MaintenanceRetriever:
    """BM25 检索器。"""

    def __init__(self, kb_dir: str | Path = KB_DIR):
        self.chunks = load_chunks(kb_dir)
        if not self.chunks:
            raise RuntimeError(f"知识库为空: {kb_dir}")
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])

    @staticmethod
    def _result(chunk: dict, score: float) -> dict:
        text = chunk["text"]
        snippet = text if len(text) <= SNIPPET_CHARS else text[:SNIPPET_CHARS] + "……"
        return {
            "chunk_id": chunk["chunk_id"],
            "doc_id": chunk["doc_id"],
            "title": chunk["title"],
            "section": chunk["section"],
            "snippet": snippet,
            "source": chunk["source"],
            "scope": chunk["scope"],
            "modes": chunk["modes"],
            "score": round(float(score), 6),
        }

    def _rank(self, query: str, allowed: set[str] | None = None) -> list[tuple[dict, float]]:
        query_tokens = set(tokenize(query))
        scores = self.bm25.get_scores(tokenize(query))
        ranked = []
        for chunk, score in zip(self.chunks, scores):
            if allowed is not None and not (set(chunk["modes"]) & allowed):
                continue
            # Section headings are short and highly informative. A small
            # overlap bonus makes "检查步骤" beat a short "局限" chunk when the
            # user explicitly asks for inspection steps.
            heading_tokens = set(tokenize(chunk["section"]))
            score = float(score) + 2.0 * len(query_tokens & heading_tokens)
            ranked.append((chunk, score))
        ranked.sort(key=lambda item: (-item[1], item[0]["chunk_id"]))
        return ranked

    def search(
        self, query: str, modes: list[str] | None = None, top_k: int = 5, include_general: bool = True
    ) -> dict:
        """检索相关片段。modes 为空时检索全部文档。"""
        modes = [m.upper() for m in (modes or [])]
        allowed = None
        if modes:
            allowed = set(modes)
            if include_general:
                allowed.add("GENERAL")
        ranked = self._rank(query, allowed)
        results = [self._result(chunk, score) for chunk, score in ranked[:top_k]]
        return {
            "query": query,
            "requested_modes": modes,
            "results": results,
            "empty": len(results) == 0,
            "indexed_chunks": len(self.chunks),
        }

    def search_by_modes(
        self,
        query: str,
        modes: list[str],
        top_k_per_mode: int = 2,
        top_general: int = 2,
    ) -> dict:
        """按模式分别检索，保证多模式时每个模式都能返回自己的检查卡。"""
        modes = [m.upper() for m in (modes or [])]
        results: list[dict] = []
        seen: set[str] = set()
        coverage: dict[str, list[str]] = {m: [] for m in modes}

        def add(chunk: dict, score: float) -> None:
            if chunk["chunk_id"] in seen:
                return
            seen.add(chunk["chunk_id"])
            results.append(self._result(chunk, score))

        if not modes:
            fallback = self.search(query, modes=[], top_k=top_k_per_mode + top_general)
            results = fallback["results"]
            coverage = {"GENERAL": [r["doc_id"] for r in results]}
            return {
                "query": query,
                "requested_modes": [],
                "results": results,
                "coverage": coverage,
                "empty": len(results) == 0,
                "indexed_chunks": len(self.chunks),
            }

        for mode in modes:
            ranked = self._rank(query, {mode})
            for chunk, score in ranked[:top_k_per_mode]:
                add(chunk, score)
                coverage[mode].append(chunk["doc_id"])

        ranked_general = self._rank(query, {"GENERAL"})
        for chunk, score in ranked_general[:top_general]:
            add(chunk, score)
            coverage.setdefault("GENERAL", []).append(chunk["doc_id"])

        return {
            "query": query,
            "requested_modes": modes,
            "results": results,
            "coverage": coverage,
            "empty": len(results) == 0,
            "indexed_chunks": len(self.chunks),
        }

    def dump_index(self, path: str | Path) -> None:
        """导出片段索引，便于检查知识库覆盖和出处。"""
        payload = [
            {
                "chunk_id": c["chunk_id"],
                "doc_id": c["doc_id"],
                "title": c["title"],
                "section": c["section"],
                "modes": c["modes"],
                "source": c["source"],
                "scope": c["scope"],
                "chars": len(c["text"]),
            }
            for c in self.chunks
        ]
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    retriever = MaintenanceRetriever()
    demo = retriever.search_by_modes("PWF 功率故障 高风险 检查步骤", ["PWF", "OSF"])
    print(json.dumps(demo, ensure_ascii=False, indent=2)[:2000])
