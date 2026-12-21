"""TF-IDF retrieval over the chunked docs corpus (Task 8.3, ADR-041).

**Lexical, not semantic.** This environment has no LLM/embedding
credentials and Phase 8 added no new dependency (ADR-007), so retrieval
uses scikit-learn's ``TfidfVectorizer`` (already installed) and cosine
similarity over L2-normalised vectors — a query matches a chunk only when
they share vocabulary. That limitation is disclosed in ADR-041 rather
than dressed up as semantic search.

Artefact contract (the repo's pin-what-you-serve pattern):

* ``models/retrieval_index.json`` records schema/sklearn versions, the
  vectorizer params, a sha256 per corpus file and the chunk records —
  no timestamps and repo-relative paths only, so builds are
  **byte-deterministic**;
* loading refits the vectorizer on the *stored* chunk texts, so the
  vocabulary/IDF are derived deterministically from what was pinned;
* ``verify_freshness()`` fails loud when the corpus on disk has drifted
  (the suite-level staleness guard lives in ``tests/unit/
  test_ai_retrieval.py`` alongside a byte-identical rebuild check);
* an unrelated or out-of-vocabulary query returns **no hits** — the
  retriever never pads an answer with unrelated text (Rule 11).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer

from nexus.ai.corpus import (
    MAX_CHUNK_CHARS,
    REPO_ROOT,
    build_chunks,
    corpus_files,
    load_corpus,
)

INDEX_PATH = REPO_ROOT / "models" / "retrieval_index.json"
SCHEMA_VERSION = 1
CREATED_BY = "nexus.ai.build_index"
VECTORIZER_PARAMS: dict[str, Any] = {
    "lowercase": True,
    "stop_words": "english",
    "norm": "l2",
}


class RetrievalError(RuntimeError):
    """The index artefact is missing or incompatible with this code."""


class IndexStaleError(RuntimeError):
    """The corpus on disk no longer matches the committed index."""


@dataclass(frozen=True)
class Hit:
    """One retrieved chunk with its citation and cosine score."""

    chunk_id: int
    source: str
    heading: str
    text: str
    score: float

    def as_dict(self) -> dict[str, Any]:
        """Shape used by API payloads (Task 8.6)."""
        return {
            "chunk_id": self.chunk_id,
            "source": self.source,
            "heading": self.heading,
            "text": self.text,
            "score": self.score,
        }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def corpus_fingerprints() -> list[dict[str, Any]]:
    """sha256 + size per corpus file, in corpus order."""
    return [
        {
            "path": path.relative_to(REPO_ROOT).as_posix(),
            "sha256": _sha256(path),
            "bytes": path.stat().st_size,
        }
        for path in corpus_files()
    ]


def build_index(out_path: Path = INDEX_PATH) -> dict[str, Any]:
    """Chunk the corpus, fit TF-IDF, and write the artefact.

    Byte-deterministic: no timestamps, repo-relative POSIX paths,
    ``sort_keys`` JSON. Returns a summary for the CLI.
    """
    documents = load_corpus()
    chunks = build_chunks(documents)
    artefact = {
        "schema_version": SCHEMA_VERSION,
        "created_by": CREATED_BY,
        "sklearn_version": sklearn.__version__,
        "vectorizer_params": dict(VECTORIZER_PARAMS),
        "max_chunk_chars": MAX_CHUNK_CHARS,
        "corpus": corpus_fingerprints(),
        "chunks": [
            {"id": c.id, "source": c.source, "heading": c.heading, "text": c.text}
            for c in chunks
        ],
    }
    payload = json.dumps(artefact, ensure_ascii=True, sort_keys=True, indent=1) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(payload, encoding="utf-8", newline="\n")
    try:
        shown = out_path.relative_to(REPO_ROOT).as_posix()
    except ValueError:  # e.g. a tmp_path build in tests
        shown = out_path.name
    return {
        "path": shown,
        "files": len(documents),
        "chunks": len(chunks),
        "bytes": len(payload.encode("utf-8")),
    }


def verify_freshness(path: Path = INDEX_PATH) -> None:
    """Raise ``IndexStaleError`` unless the index matches the corpus."""
    artefact = json.loads(Path(path).read_text(encoding="utf-8"))
    stored = {entry["path"]: entry["sha256"] for entry in artefact["corpus"]}
    current = {entry["path"]: entry["sha256"] for entry in corpus_fingerprints()}
    drifted = sorted(
        set(stored) ^ set(current)
        | {name for name in stored.keys() & current.keys() if stored[name] != current[name]}
    )
    if drifted:
        shown = ", ".join(drifted[:4]) + ("…" if len(drifted) > 4 else "")
        raise IndexStaleError(
            f"retrieval index is stale vs the corpus ({shown}) — "
            "rerun `uv run python -m nexus.ai.build_index`"
        )


@dataclass
class RetrievalIndex:
    """Loaded artefact + refitted vectorizer, ready to search."""

    artefact: dict[str, Any]
    vectorizer: TfidfVectorizer
    matrix: Any  # scipy sparse, rows L2-normalised
    chunks: list[dict[str, Any]]

    def retrieve(self, query: str, k: int = 5) -> list[Hit]:
        """Top-``k`` chunks with cosine score > 0, best first.

        Ties break by chunk id (stable argsort) so results are
        deterministic; an empty list means *nothing matched* — the
        retriever never returns unrelated text.
        """
        if k < 1:
            raise ValueError("k must be >= 1")
        vector = self.vectorizer.transform([query])
        if vector.nnz == 0:
            return []  # every token was a stopword or too short
        scores = (self.matrix @ vector.T).toarray().ravel()
        order = np.argsort(-scores, kind="stable")
        hits: list[Hit] = []
        for index in order:
            if scores[index] <= 0 or len(hits) >= k:
                break
            chunk = self.chunks[index]
            hits.append(
                Hit(
                    chunk_id=chunk["id"],
                    source=chunk["source"],
                    heading=chunk["heading"],
                    text=chunk["text"],
                    score=float(scores[index]),
                )
            )
        return hits


@lru_cache(maxsize=4)
def load_index(path: Path = INDEX_PATH) -> RetrievalIndex:
    """Load the artefact and refit TF-IDF on the pinned chunk texts.

    Fails loud on a missing file, unknown schema, sklearn-version drift
    or changed vectorizer params — a silently incompatible index would
    score differently from what was committed.
    """
    try:
        artefact = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise RetrievalError(
            f"retrieval index missing at {path} — "
            "run `uv run python -m nexus.ai.build_index`"
        ) from exc
    if artefact.get("schema_version") != SCHEMA_VERSION:
        raise RetrievalError(
            f"index schema {artefact.get('schema_version')!r} != {SCHEMA_VERSION} — "
            "run `uv run python -m nexus.ai.build_index`"
        )
    built_with = artefact.get("sklearn_version")
    if built_with != sklearn.__version__:
        raise RetrievalError(
            f"index built with scikit-learn {built_with}, running {sklearn.__version__} — "
            "run `uv run python -m nexus.ai.build_index`"
        )
    params = artefact.get("vectorizer_params")
    if params != VECTORIZER_PARAMS:
        raise RetrievalError(
            "vectorizer params changed since the index was built — "
            "run `uv run python -m nexus.ai.build_index`"
        )
    chunks = artefact["chunks"]
    vectorizer = TfidfVectorizer(**params)
    matrix = vectorizer.fit_transform([chunk["text"] for chunk in chunks])
    return RetrievalIndex(artefact=artefact, vectorizer=vectorizer, matrix=matrix, chunks=chunks)
