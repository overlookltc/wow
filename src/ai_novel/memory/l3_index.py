import json
import re
from pathlib import Path
from typing import Any



def _normalize_tokens(text: str) -> list[str]:
    """Lowercase. Keep alphanumeric tokens of length >= 2 and CJK runs of any length."""
    return re.findall(r"[a-z0-9]{2,}|[\u4e00-\u9fff]+", text.lower())


def _score_text(query_tokens: list[str], text: str) -> int:
    """Return count of unique query tokens present in text."""
    text_lower = text.lower()
    return sum(1 for t in query_tokens if t in text_lower)


class L3Index:
    """Lightweight RAG index. FAISS integration can be swapped in later."""

    def __init__(self, project_root: Path | str):
        self.root = Path(project_root)
        self.index_dir = self.root / "l3_rag_index"
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.docs_path = self.index_dir / "documents.json"
        self._docs: list[dict[str, Any]] = self._load_docs()

    def _load_docs(self) -> list[dict[str, Any]]:
        if not self.docs_path.exists():
            return []
        return json.loads(self.docs_path.read_text(encoding="utf-8"))

    def _save_docs(self) -> None:
        self.docs_path.write_text(
            json.dumps(self._docs, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def add_document(self, partition: str, doc_id: str, text: str, metadata: dict[str, Any] | None = None) -> None:
        new_doc = {"partition": partition, "doc_id": doc_id, "text": text, "metadata": metadata or {}}
        for i, doc in enumerate(self._docs):
            if doc["partition"] == partition and doc["doc_id"] == doc_id:
                self._docs[i] = new_doc
                break
        else:
            self._docs.append(new_doc)
        self._save_docs()

    def search(self, partition: str, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        query_tokens = _normalize_tokens(query)
        if not query_tokens:
            return []

        scored: list[tuple[int, int, dict[str, Any]]] = []
        for idx, doc in enumerate(self._docs):
            if doc["partition"] != partition:
                continue
            score = _score_text(query_tokens, doc["text"])
            if score > 0:
                scored.append((score, idx, doc))

        # Sort by score descending, then by recency (higher index = newer)
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [doc for _, _, doc in scored[:top_k]]
