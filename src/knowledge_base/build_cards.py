"""Export C's Markdown knowledge cards to B's card interface.

B's live mode consumes ``knowledge_base/cards.json`` with one object per card:
``id``, ``title``, ``mode``, ``excerpt``, ``source`` and ``scope``. The v4
mode uses the chunk-level ``MaintenanceRetriever`` directly, so this file is a
compatibility view rather than the primary retrieval index.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.knowledge_base.retriever import _parse_front_matter  # noqa: E402

KB_DIR = ROOT / "knowledge_base"


def build_cards(kb_dir: Path = KB_DIR) -> list[dict]:
    cards = []
    for path in sorted((kb_dir / "cards").glob("*.md")):
        text = path.read_text(encoding="utf-8")
        meta, body = _parse_front_matter(text)
        modes = meta.get("modes", [])
        if isinstance(modes, str):
            modes = [modes]
        mode = modes[0] if modes else "GENERAL"
        body = body.strip()
        if body.startswith("# "):
            body = body.split("\n", 1)[1].strip()
        cards.append(
            {
                "id": meta.get("id", path.stem),
                "title": meta.get("title", path.stem),
                "mode": mode,
                "excerpt": body,
                "source": meta.get("source", ""),
                "scope": meta.get("scope", ""),
            }
        )
    return cards


def main() -> None:
    cards = build_cards()
    output = KB_DIR / "cards.json"
    output.write_text(
        json.dumps(cards, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(cards)} cards to {output}")


if __name__ == "__main__":
    main()
