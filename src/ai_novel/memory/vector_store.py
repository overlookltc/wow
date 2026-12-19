import json
import logging
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from ai_novel.memory.embedding import create_encoder, encoder_dimension

logger = logging.getLogger(__name__)

_METADATA_EXT = ".meta.json"


class VectorStore:
    def __init__(self, index_dir: Path) -> None:
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self._index: faiss.Index | None = None
        self._metadata: list[dict[str, Any]] = []
        self._index_path = self.index_dir / "vectors.faiss"
        self._meta_path = self.index_dir / "vectors.meta.json"

        self._next_id = 0
        self._dim = 0
        self._load()

    def _load(self) -> None:
        index_exists = self._index_path.exists()
        meta_exists = self._meta_path.exists()
        if not index_exists and not meta_exists:
            return
        if index_exists != meta_exists:
            raise RuntimeError(
                f"Vector index is incomplete in {self.index_dir}: "
                f"faiss={index_exists}, meta={meta_exists}"
            )
        try:
            self._index = faiss.read_index(str(self._index_path))
            self._dim = self._index.d
            self._metadata = json.loads(self._meta_path.read_text(encoding="utf-8"))
        except Exception as e:
            raise RuntimeError(f"Failed to load vector index in {self.index_dir}") from e
        if not isinstance(self._metadata, list) or self._index.ntotal != len(self._metadata):
            raise RuntimeError(
                f"Vector index metadata mismatch in {self.index_dir}: "
                f"ntotal={self._index.ntotal}, meta={len(self._metadata) if isinstance(self._metadata, list) else 'invalid'}"
            )
        # ids are never reused: continue after the largest id ever assigned
        self._next_id = max((m.get("id", -1) for m in self._metadata), default=-1) + 1
        logger.info("Loaded index: %d vectors, dim=%d", self._next_id, self._dim)

    def _init_index(self) -> None:
        dim = encoder_dimension()
        self._dim = dim
        self._index = faiss.IndexFlatIP(dim)
        self._metadata = []
        self._next_id = 0

    def _save(self) -> None:
        tmp_index = self._index_path.with_suffix(".faiss.tmp")
        tmp_meta = self._meta_path.with_suffix(".json.tmp")
        if self._index is not None:
            faiss.write_index(self._index, str(tmp_index))
        tmp_meta.write_text(
            json.dumps(self._metadata, ensure_ascii=False),
            encoding="utf-8",
        )
        if self._index is not None:
            tmp_index.replace(self._index_path)
        tmp_meta.replace(self._meta_path)

    def add(self, texts: list[str], metadatas: list[dict[str, Any]] | None = None) -> list[int]:
        if not texts:
            return []
        if self._index is None:
            self._init_index()

        encoder = create_encoder()
        vectors = encoder.encode(texts)

        if vectors.shape[1] != self._dim:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self._dim}, got {vectors.shape[1]}"
            )

        self._index.add(vectors)

        ids = []
        for i, text in enumerate(texts):
            meta = (metadatas or [])[i] if metadatas and i < len(metadatas) else {}
            meta["text"] = text
            meta["id"] = self._next_id
            self._metadata.append(meta)
            ids.append(self._next_id)
            self._next_id += 1

        self._save()
        return ids

    def search(
        self,
        query: str,
        top_k: int = 10,
        filter_dict: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        if self._index is None or self._index.ntotal == 0:
            return []

        encoder = create_encoder()
        query_vector = encoder.encode([query])
        if query_vector.shape[1] != self._dim:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self._dim}, got {query_vector.shape[1]}"
            )

        # With a metadata filter, scan everything (flat index search is O(n) anyway);
        # otherwise strict filters could leave fewer than top_k matches.
        k = self._index.ntotal if filter_dict else min(top_k, self._index.ntotal)
        scores, indices = self._index.search(query_vector, k)

        results: list[dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._metadata):
                continue
            doc = dict(self._metadata[idx])
            doc["score"] = float(score)

            if filter_dict:
                if not _matches_filter(doc, filter_dict):
                    continue

            results.append(doc)
            if len(results) >= top_k:
                break

        return results

    def delete_by_ids(self, ids: list[int]) -> None:
        """Delete entries by their metadata id.

        IndexFlat stores vectors positionally and remove_ids() takes *positions*
        and compacts the rest, so translate ids -> positions first; filtering
        the metadata list in the same order keeps both aligned.
        """
        if self._index is None or not ids:
            return
        id_set = set(ids)
        positions = [pos for pos, m in enumerate(self._metadata) if m.get("id") in id_set]
        if not positions:
            return
        self._index.remove_ids(faiss.IDSelectorBatch(np.array(positions, dtype=np.int64)))
        self._metadata = [m for m in self._metadata if m.get("id") not in id_set]
        self._save()

    def delete_where(self, key: str, value: Any) -> int:
        """Delete every entry whose metadata[key] == value; returns how many."""
        ids = [m["id"] for m in self._metadata if m.get(key) == value]
        self.delete_by_ids(ids)
        return len(ids)

    def count(self) -> int:
        return self._index.ntotal if self._index else 0

    def clear(self) -> None:
        self._index = None
        self._metadata = []
        self._next_id = 0
        self._dim = 0
        if self._index_path.exists():
            self._index_path.unlink()
        if self._meta_path.exists():
            self._meta_path.unlink()

    def rebuild_from(
        self,
        texts: list[str],
        metadatas: list[dict[str, Any]] | None = None,
    ) -> None:
        self.clear()
        self.add(texts, metadatas)


def _matches_filter(doc: dict[str, Any], filter_dict: dict[str, Any]) -> bool:
    for key, expected in filter_dict.items():
        actual = doc.get(key, doc.get("metadata", {}).get(key))
        if isinstance(expected, list):
            if actual not in expected and (not isinstance(actual, list) or not any(a in expected for a in actual)):
                return False
        elif actual != expected:
            return False
    return True
