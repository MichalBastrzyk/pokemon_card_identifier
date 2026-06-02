from __future__ import annotations

from pathlib import Path

import numpy as np


class VectorIndex:
    def add(self, vectors: np.ndarray) -> None:
        raise NotImplementedError

    def search(self, query: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def save(self, path: Path) -> None:
        raise NotImplementedError


class NumpyIndex(VectorIndex):
    def __init__(self, vectors: np.ndarray | None = None) -> None:
        self.vectors = np.asarray(vectors, dtype="float32") if vectors is not None else np.zeros((0, 0), dtype="float32")

    def add(self, vectors: np.ndarray) -> None:
        vectors = np.asarray(vectors, dtype="float32")
        if self.vectors.size == 0:
            self.vectors = vectors
        else:
            self.vectors = np.vstack([self.vectors, vectors])

    def search(self, query: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        query = np.asarray(query, dtype="float32")
        if query.ndim == 1:
            query = query[None, :]
        scores = query @ self.vectors.T
        k = min(top_k, self.vectors.shape[0])
        if k <= 0:
            return np.zeros((query.shape[0], 0), dtype="float32"), np.zeros((query.shape[0], 0), dtype="int64")
        ids = np.argsort(-scores, axis=1)[:, :k]
        sorted_scores = np.take_along_axis(scores, ids, axis=1)
        return sorted_scores.astype("float32"), ids.astype("int64")

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, vectors=self.vectors)

    @classmethod
    def load(cls, path: Path) -> "NumpyIndex":
        data = np.load(path)
        return cls(data["vectors"].astype("float32"))


class FaissIndex(VectorIndex):
    def __init__(self, dim: int | None = None) -> None:
        try:
            import faiss
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("Install ML dependencies with: uv sync --extra ml") from exc
        self.faiss = faiss
        self.index = faiss.IndexFlatIP(dim) if dim is not None else None

    def add(self, vectors: np.ndarray) -> None:
        vectors = np.asarray(vectors, dtype="float32")
        if self.index is None:
            self.index = self.faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def search(self, query: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        if self.index is None:
            raise RuntimeError("Index is empty")
        query = np.asarray(query, dtype="float32")
        if query.ndim == 1:
            query = query[None, :]
        scores, ids = self.index.search(query, top_k)
        return scores, ids

    def save(self, path: Path) -> None:
        if self.index is None:
            raise RuntimeError("Index is empty")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.faiss.write_index(self.index, str(path))

    @classmethod
    def load(cls, path: Path) -> "FaissIndex":
        obj = cls(dim=None)
        obj.index = obj.faiss.read_index(str(path))
        return obj


def create_index(backend: str, dim: int) -> VectorIndex:
    if backend == "faiss":
        return FaissIndex(dim)
    if backend == "numpy":
        return NumpyIndex()
    if backend == "auto":
        try:
            return FaissIndex(dim)
        except Exception:
            return NumpyIndex()
    raise ValueError(f"Unknown index backend: {backend}")


def load_index(index_dir: Path, backend: str = "auto") -> VectorIndex:
    if backend in {"auto", "faiss"} and (index_dir / "cards.faiss").exists():
        return FaissIndex.load(index_dir / "cards.faiss")
    if backend in {"auto", "numpy"} and (index_dir / "cards.npz").exists():
        return NumpyIndex.load(index_dir / "cards.npz")
    raise FileNotFoundError(f"No index found in {index_dir}")
