"""Guards for the Phase-8 retrieval layer (Task 8.3, ADR-041).

Three contracts are pinned here:

  1. corpus/chunking — every ``docs/*.md`` except the two reports the
     suite rewrites in place; every chunk a **verbatim slice** of its
     source (Rule 11: retrieved text must exist in a real document);
  2. artefact — byte-deterministic build, committed index equals a fresh
     rebuild, fingerprints detect tampering/drift, load fails loud on
     schema/sklearn/params mismatch;
  3. retrieval — relevant hits sorted by cosine score with citations,
     ``k`` respected, and unrelated/stopword-only queries return **no**
     hits (never padded with text that does not answer the question).

The committed index is built with:
    uv run python -m nexus.ai.build_index
"""

from __future__ import annotations

import json

import pytest
import sklearn

from nexus.ai.corpus import (
    MAX_CHUNK_CHARS,
    REPO_ROOT,
    VOLATILE_DOCS,
    build_chunks,
    chunk_document,
    corpus_files,
    load_corpus,
)
from nexus.ai.retrieval import (
    CREATED_BY,
    INDEX_PATH,
    SCHEMA_VERSION,
    IndexStaleError,
    RetrievalError,
    build_index,
    load_index,
    verify_freshness,
)

MISSING_INDEX = "retrieval index missing — run `uv run python -m nexus.ai.build_index`"


# ------------------------------------------------------------- corpus/chunks


def test_corpus_is_all_docs_markdown_except_the_suite_rewritten_reports() -> None:
    on_disk = {
        path.relative_to(REPO_ROOT).as_posix() for path in sorted(REPO_ROOT.glob("docs/*.md"))
    }
    # the exclusions must still exist — an exclusion may not hide a rename
    assert VOLATILE_DOCS <= on_disk, f"excluded doc missing from disk: {VOLATILE_DOCS - on_disk}"
    expected = sorted(on_disk - VOLATILE_DOCS)
    assert [source for source, _ in load_corpus()] == expected
    assert len(expected) >= 15, f"corpus shrank to {len(expected)} files"
    assert not (set(expected) & VOLATILE_DOCS)


def test_corpus_load_is_deterministic() -> None:
    assert load_corpus() == load_corpus()
    assert [path.name for path in corpus_files()] == sorted(path.name for path in corpus_files())


def test_chunks_are_verbatim_slices_of_their_source() -> None:
    documents = dict(load_corpus())
    chunks = build_chunks(load_corpus())
    assert chunks, "no chunks produced"
    for chunk in chunks:
        assert chunk.source in documents
        assert chunk.text, f"empty chunk {chunk.id}"
        assert chunk.text in documents[chunk.source], (
            f"chunk {chunk.id} ({chunk.source}) is not verbatim source text"
        )


def test_chunks_are_contiguous_ids_within_the_size_limit() -> None:
    chunks = build_chunks(load_corpus())
    assert [chunk.id for chunk in chunks] == list(range(len(chunks)))
    for chunk in chunks:
        assert 0 < len(chunk.text) <= MAX_CHUNK_CHARS, chunk.id


def test_chunks_carry_headings_that_exist_in_their_source() -> None:
    documents = dict(load_corpus())
    for chunk in build_chunks(load_corpus()):
        if chunk.heading:
            assert chunk.heading in documents[chunk.source], chunk.id


def test_oversized_blocks_are_windowed_verbatim() -> None:
    text = "lorem ipsum dolor sit amet " * 500  # one 14,000-char block
    chunks = chunk_document("docs/synthetic.md", text)
    assert len(chunks) >= 2, "oversized block was not windowed"
    for chunk in chunks:
        assert len(chunk.text) <= MAX_CHUNK_CHARS
        assert chunk.text in text


def test_chunks_record_the_nearest_heading() -> None:
    # 1,490-char blocks: "# Beta" must NOT fit into chunk 0 (7+2+1490+2+7 > 1,500),
    # otherwise the packed slice legitimately ends after the second heading.
    text = "# Alpha\n\n" + "x" * 1490 + "\n\n# Beta\n\n" + "y" * 1490
    chunks = chunk_document("docs/synthetic.md", text)
    assert len(chunks) == 2
    assert chunks[0].heading == "# Alpha"
    assert chunks[1].heading == "# Beta"
    assert chunks[0].text in text and chunks[1].text in text


# ------------------------------------------------------------------- artefact


def test_build_index_is_byte_deterministic(tmp_path) -> None:
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    build_index(first)
    build_index(second)
    assert first.read_bytes() == second.read_bytes()

    artefact = json.loads(first.read_text(encoding="utf-8"))
    assert artefact["schema_version"] == SCHEMA_VERSION
    assert artefact["created_by"] == CREATED_BY
    assert artefact["sklearn_version"] == sklearn.__version__
    assert artefact["vectorizer_params"]["norm"] == "l2"
    assert {entry["path"] for entry in artefact["corpus"]} == {
        source for source, _ in load_corpus()
    }
    assert len(artefact["chunks"]) >= 100, "chunk floor missed — chunker regressed?"
    assert "created_at" not in artefact, "timestamp would break byte-determinism"


def test_committed_index_exists_and_is_fresh() -> None:
    assert INDEX_PATH.is_file(), MISSING_INDEX
    verify_freshness()  # raises IndexStaleError when the corpus drifted


def test_committed_index_equals_a_fresh_build(tmp_path) -> None:
    """The strongest staleness guard: committed bytes == rebuild from disk."""
    fresh = tmp_path / "fresh.json"
    build_index(fresh)
    assert INDEX_PATH.is_file(), MISSING_INDEX
    assert INDEX_PATH.read_bytes() == fresh.read_bytes(), (
        "stale retrieval index — rerun `uv run python -m nexus.ai.build_index`"
    )


def test_fingerprint_drift_is_detected(tmp_path) -> None:
    path = tmp_path / "idx.json"
    build_index(path)
    artefact = json.loads(path.read_text(encoding="utf-8"))

    artefact["corpus"][0]["sha256"] = "0" * 64
    tampered = tmp_path / "tampered.json"
    tampered.write_text(json.dumps(artefact), encoding="utf-8")
    with pytest.raises(IndexStaleError, match="build_index"):
        verify_freshness(tampered)

    artefact["corpus"].append({"path": "docs/ghost.md", "sha256": "0" * 64, "bytes": 1})
    tampered.write_text(json.dumps(artefact), encoding="utf-8")
    with pytest.raises(IndexStaleError, match="ghost"):
        verify_freshness(tampered)


def test_load_fails_loud_on_an_incompatible_artefact(tmp_path) -> None:
    path = tmp_path / "idx.json"
    build_index(path)
    artefact = json.loads(path.read_text(encoding="utf-8"))

    artefact["schema_version"] = 99
    bad = tmp_path / "schema.json"
    bad.write_text(json.dumps(artefact), encoding="utf-8")
    with pytest.raises(RetrievalError, match="schema"):
        load_index(bad)

    artefact["schema_version"] = SCHEMA_VERSION
    artefact["sklearn_version"] = "0.0.0-other"
    bad = tmp_path / "sklearn.json"
    bad.write_text(json.dumps(artefact), encoding="utf-8")
    with pytest.raises(RetrievalError, match="scikit-learn"):
        load_index(bad)

    with pytest.raises(RetrievalError, match="missing"):
        load_index(tmp_path / "nope.json")


# ------------------------------------------------------------------ retrieval


def test_retrieve_finds_relevant_chunks_sorted_by_score() -> None:
    index = load_index()
    hits = index.retrieve("safety stock reorder point lead time", k=5)
    assert hits, "known corpus vocabulary returned nothing"
    scores = [hit.score for hit in hits]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 < score <= 1.0 + 1e-9 for score in scores)
    assert len(hits) <= 5


def test_hits_are_cited_and_verbatim() -> None:
    index = load_index()
    hits = index.retrieve("RFM segments silhouette clustering", k=3)
    assert hits
    for hit in hits:
        source = REPO_ROOT / hit.source
        assert source.is_file(), hit.source
        text = source.read_text(encoding="utf-8")
        assert hit.text in text, f"chunk {hit.chunk_id} not verbatim in {hit.source}"
        if hit.heading:
            assert hit.heading in text
        assert set(hit.as_dict()) == {"chunk_id", "source", "heading", "text", "score"}


def test_unrelated_query_returns_no_hits() -> None:
    """Never pad an answer: no shared vocabulary means no result."""
    index = load_index()
    assert index.retrieve("zzqqxxvvtgfdse qwertyuiop-asdfgh", k=5) == []


def test_stopword_only_query_returns_no_hits() -> None:
    index = load_index()
    assert index.retrieve("the and of to in for with that", k=5) == []


def test_retrieve_respects_k_and_is_deterministic() -> None:
    index = load_index()
    query = "customer churn prediction model evaluation"
    one = index.retrieve(query, k=1)
    many = index.retrieve(query, k=10_000)
    assert len(one) == 1
    assert len(many) >= len(one)
    assert many, "expected several hits for common corpus vocabulary"
    assert [hit.chunk_id for hit in one] == [hit.chunk_id for hit in many[:1]]
    assert index.retrieve(query, k=5) == index.retrieve(query, k=5)
    with pytest.raises(ValueError, match="k"):
        index.retrieve(query, k=0)


def test_roundtrip_preserves_retrieval_results(tmp_path) -> None:
    path = tmp_path / "idx.json"
    build_index(path)
    fresh = load_index(path)
    committed = load_index()
    query = "warehouse schema tables etl pipeline"
    assert fresh.retrieve(query, k=5) and committed.retrieve(query, k=5)
    assert [hit.chunk_id for hit in fresh.retrieve(query, k=5)] == [
        hit.chunk_id for hit in committed.retrieve(query, k=5)
    ]
