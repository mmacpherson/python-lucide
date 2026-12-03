"""Tests for the semantic search module."""

import contextlib
import io
import os
import sqlite3
import time
from unittest import mock

import numpy as np
import pytest

from lucide import search
from lucide.config import (
    DEFAULT_SEARCH_MODEL_ID,
    EMBEDDING_MODELS,
    SEARCH_DB_SCHEMA_VERSION,
)

DIM = EMBEDDING_MODELS[DEFAULT_SEARCH_MODEL_ID].dim
PACKAGE_VERSION = "9.9.9"
CACHED_NAME = f"lucide-search-{PACKAGE_VERSION}.db"

# --- Fixtures ---


@pytest.fixture(autouse=True)
def _reset_search_caches(monkeypatch):
    """Clear module-level caches between tests and pin the package version."""
    monkeypatch.setattr(search, "_get_package_version", lambda: PACKAGE_VERSION)
    search._embedder_instances.clear()
    search._search_indexes.clear()
    yield
    search._embedder_instances.clear()
    search._search_indexes.clear()


@pytest.fixture
def search_db(tmp_path):
    """Create a temporary search database with test data."""
    db_path = tmp_path / "lucide-search.db"
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute(
        "CREATE TABLE icon_descriptions ("
        "  name TEXT PRIMARY KEY, description TEXT NOT NULL, model TEXT NOT NULL"
        ")"
    )
    cursor.execute(
        "CREATE TABLE icon_embeddings ("
        "  name TEXT NOT NULL, embedding BLOB NOT NULL, model TEXT NOT NULL,"
        "  PRIMARY KEY (name, model)"
        ")"
    )
    cursor.execute(
        "CREATE TABLE metadata (  key TEXT PRIMARY KEY, value TEXT NOT NULL)"
    )

    # Insert test data with known embeddings for deterministic similarity tests
    icons = [
        ("heart", "A heart shape representing love, affection, and emotion."),
        ("credit-card", "A credit card for payment, purchase, and transactions."),
        ("bird", "A bird in flight representing freedom, nature, and wildlife."),
    ]

    rng = np.random.default_rng(42)
    embeddings = {}
    for name, desc in icons:
        cursor.execute(
            "INSERT INTO icon_descriptions VALUES (?, ?, ?)",
            (name, desc, "test-model"),
        )
        emb = rng.standard_normal(DIM).astype(np.float32)
        emb /= np.linalg.norm(emb)
        embeddings[name] = emb
        cursor.execute(
            "INSERT INTO icon_embeddings VALUES (?, ?, ?)",
            (name, emb.tobytes(), DEFAULT_SEARCH_MODEL_ID),
        )

    cursor.execute("INSERT INTO metadata VALUES ('version', '0.577.0')")
    cursor.execute(
        "INSERT INTO metadata VALUES ('schema_version', ?)",
        (str(SEARCH_DB_SCHEMA_VERSION),),
    )
    conn.commit()
    conn.close()

    return db_path, embeddings


@pytest.fixture
def mock_main_db(tmp_path):
    """Create a temporary main icons database."""
    db_path = tmp_path / "lucide-icons.db"
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("CREATE TABLE icons (name TEXT PRIMARY KEY, svg TEXT NOT NULL)")
    cursor.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    cursor.execute("INSERT INTO metadata VALUES ('version', '0.577.0')")
    cursor.execute("INSERT INTO icons VALUES ('heart', '<svg>heart</svg>')")
    conn.commit()
    conn.close()
    return db_path


class FakeEmbedder:
    """Mock candle-embed TextEmbedding that returns deterministic vectors."""

    def __init__(self, **_kwargs):
        self.rng = np.random.default_rng(99)

    def embed(self, texts):
        for _text in texts:
            vec = self.rng.standard_normal(DIM).astype(np.float32)
            vec /= np.linalg.norm(vec)
            yield vec


# --- Tests ---


class TestSearchIcons:
    def test_returns_ranked_results(self, search_db, monkeypatch):
        db_path, _embeddings = search_db

        monkeypatch.setenv("LUCIDE_SEARCH_DB_PATH", str(db_path))
        monkeypatch.setattr(search, "_get_icons_version", lambda: "0.577.0")

        with mock.patch.dict("sys.modules", {"candle_embed": mock.MagicMock()}):
            search._embedder_instances[DEFAULT_SEARCH_MODEL_ID] = FakeEmbedder()

            results = search.search_icons("love", limit=3)

        assert len(results) > 0
        assert all(isinstance(r, search.SearchResult) for r in results)
        # Results should be sorted by score descending
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_limit_parameter(self, search_db, monkeypatch):
        db_path, _ = search_db

        monkeypatch.setenv("LUCIDE_SEARCH_DB_PATH", str(db_path))
        monkeypatch.setattr(search, "_get_icons_version", lambda: "0.577.0")

        with mock.patch.dict("sys.modules", {"candle_embed": mock.MagicMock()}):
            search._embedder_instances[DEFAULT_SEARCH_MODEL_ID] = FakeEmbedder()

            results = search.search_icons("test", limit=1)

        assert len(results) == 1

    def test_threshold_filters_low_scores(self, search_db, monkeypatch):
        db_path, _ = search_db

        monkeypatch.setenv("LUCIDE_SEARCH_DB_PATH", str(db_path))
        monkeypatch.setattr(search, "_get_icons_version", lambda: "0.577.0")

        with mock.patch.dict("sys.modules", {"candle_embed": mock.MagicMock()}):
            search._embedder_instances[DEFAULT_SEARCH_MODEL_ID] = FakeEmbedder()

            # Very high threshold should exclude most results
            results = search.search_icons("test", threshold=0.99)

        assert len(results) == 0

    def test_result_has_description(self, search_db, monkeypatch):
        db_path, _ = search_db

        monkeypatch.setenv("LUCIDE_SEARCH_DB_PATH", str(db_path))
        monkeypatch.setattr(search, "_get_icons_version", lambda: "0.577.0")

        with mock.patch.dict("sys.modules", {"candle_embed": mock.MagicMock()}):
            search._embedder_instances[DEFAULT_SEARCH_MODEL_ID] = FakeEmbedder()

            results = search.search_icons("heart", limit=3)

        for r in results:
            assert r.description  # non-empty
            assert r.name  # non-empty


class TestSearchAvailable:
    def test_returns_true_when_db_exists(self, search_db, monkeypatch):
        db_path, _ = search_db
        monkeypatch.setenv("LUCIDE_SEARCH_DB_PATH", str(db_path))
        assert search.search_available() is True

    def test_returns_false_when_no_db(self, tmp_path, monkeypatch):
        monkeypatch.setenv("LUCIDE_SEARCH_DB_PATH", str(tmp_path / "nonexistent.db"))
        assert search.search_available() is False

    def test_returns_false_for_empty_db(self, tmp_path, monkeypatch):
        db_path = tmp_path / "empty-search.db"
        conn = sqlite3.connect(db_path)
        conn.execute(
            "CREATE TABLE icon_embeddings "
            "(name TEXT PRIMARY KEY, embedding BLOB NOT NULL, model TEXT NOT NULL)"
        )
        conn.commit()
        conn.close()

        monkeypatch.setenv("LUCIDE_SEARCH_DB_PATH", str(db_path))
        assert search.search_available() is False


class TestGetIconDescription:
    def test_returns_description(self, search_db, monkeypatch):
        db_path, _ = search_db
        monkeypatch.setenv("LUCIDE_SEARCH_DB_PATH", str(db_path))

        desc = search.get_icon_description("heart")
        assert desc is not None
        assert "heart" in desc.lower() or "love" in desc.lower()

    def test_returns_none_for_missing_icon(self, search_db, monkeypatch):
        db_path, _ = search_db
        monkeypatch.setenv("LUCIDE_SEARCH_DB_PATH", str(db_path))

        desc = search.get_icon_description("nonexistent-icon")
        assert desc is None

    def test_returns_none_when_nothing_cached(self, tmp_path, monkeypatch):
        monkeypatch.delenv("LUCIDE_SEARCH_DB_PATH", raising=False)
        monkeypatch.setattr(search, "_get_cache_dir", lambda: tmp_path)
        monkeypatch.setattr(search, "_get_icons_version", lambda: "0.577.0")
        assert search.get_icon_description("heart") is None

    def test_explicit_missing_path_raises(self, tmp_path, monkeypatch):
        monkeypatch.setenv("LUCIDE_SEARCH_DB_PATH", str(tmp_path / "nope.db"))
        with pytest.raises(search.SearchNotAvailableError, match="not found"):
            search.get_icon_description("heart")

    def test_db_path_argument(self, search_db, monkeypatch):
        db_path, _ = search_db
        monkeypatch.delenv("LUCIDE_SEARCH_DB_PATH", raising=False)
        assert "love" in (search.get_icon_description("heart", db_path) or "")


class TestSearchNotAvailableError:
    def test_raised_when_db_missing(self, tmp_path, monkeypatch):
        monkeypatch.setenv("LUCIDE_SEARCH_DB_PATH", str(tmp_path / "nope.db"))
        monkeypatch.delenv("LUCIDE_SEARCH_DB_PATH", raising=False)
        monkeypatch.setattr(search, "_get_icons_version", lambda: "0.577.0")

        # Mock the cache dir to return a path with no cached file
        monkeypatch.setattr(search, "_get_cache_dir", lambda: tmp_path / "cache")
        (tmp_path / "cache").mkdir()

        # Mock urllib to simulate download failure
        with (
            mock.patch.object(
                search.urllib.request,
                "urlopen",
                side_effect=Exception("404"),
            ),
            mock.patch.dict("sys.modules", {"candle_embed": mock.MagicMock()}),
        ):
            search._embedder_instances[DEFAULT_SEARCH_MODEL_ID] = FakeEmbedder()
            with pytest.raises(search.SearchNotAvailableError):
                search.search_icons("test")
            # No partial or temp files left in cache dir
            assert list((tmp_path / "cache").iterdir()) == []


class TestCheckSearchDeps:
    def test_import_error_message(self):
        with (
            mock.patch.dict("sys.modules", {"candle_embed": None}),
            pytest.raises(ImportError, match="python-lucide\\[search\\]"),
        ):
            search._check_search_deps()


class TestCosineSimilarity:
    """Verify the cosine similarity math with known vectors."""

    def test_identical_vectors_score_one(self):
        vec = np.array([1, 0, 0], dtype=np.float32)
        matrix = vec.reshape(1, -1)
        scores = matrix @ vec
        assert abs(float(scores[0]) - 1.0) < 1e-6

    def test_orthogonal_vectors_score_zero(self):
        query = np.array([1, 0, 0], dtype=np.float32)
        matrix = np.array([[0, 1, 0]], dtype=np.float32)
        scores = matrix @ query
        assert abs(float(scores[0])) < 1e-6

    def test_opposite_vectors_score_negative(self):
        query = np.array([1, 0, 0], dtype=np.float32)
        matrix = np.array([[-1, 0, 0]], dtype=np.float32)
        scores = matrix @ query
        assert float(scores[0]) < 0


class TestResolveSearchDb:
    def test_env_var_takes_priority(self, search_db, monkeypatch):
        db_path, _ = search_db
        monkeypatch.setenv("LUCIDE_SEARCH_DB_PATH", str(db_path))

        result = search._resolve_search_db(allow_download=False)
        assert result == db_path

    def test_returns_none_when_not_found(self, tmp_path, monkeypatch):
        monkeypatch.delenv("LUCIDE_SEARCH_DB_PATH", raising=False)
        monkeypatch.setattr(search, "_get_cache_dir", lambda: tmp_path / "empty-cache")
        (tmp_path / "empty-cache").mkdir()
        monkeypatch.setattr(search, "_get_icons_version", lambda: "0.577.0")

        result = search._resolve_search_db(allow_download=False)
        assert result is None

    def test_cached_file_found(self, search_db, tmp_path, monkeypatch):
        db_path, _ = search_db
        monkeypatch.delenv("LUCIDE_SEARCH_DB_PATH", raising=False)

        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()
        cached = cache_dir / CACHED_NAME
        # Copy the test DB to the cache location
        cached.write_bytes(db_path.read_bytes())

        monkeypatch.setattr(search, "_get_cache_dir", lambda: cache_dir)
        monkeypatch.setattr(search, "_get_icons_version", lambda: "0.577.0")

        result = search._resolve_search_db(allow_download=False)
        assert result == cached

    def test_stale_schema_cache_is_discarded(self, tmp_path, monkeypatch):
        monkeypatch.delenv("LUCIDE_SEARCH_DB_PATH", raising=False)

        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()
        cached = cache_dir / CACHED_NAME
        conn = sqlite3.connect(cached)
        conn.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)")
        # No schema_version key: a pre-versioning (v1) database
        conn.execute("INSERT INTO metadata VALUES ('version', '0.577.0')")
        conn.commit()
        conn.close()

        monkeypatch.setattr(search, "_get_cache_dir", lambda: cache_dir)
        monkeypatch.setattr(search, "_get_icons_version", lambda: "0.577.0")

        result = search._resolve_search_db(allow_download=False)
        assert result is None
        assert not cached.exists()

    def test_incompatible_download_raises(self, tmp_path, monkeypatch):
        monkeypatch.delenv("LUCIDE_SEARCH_DB_PATH", raising=False)

        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()
        monkeypatch.setattr(search, "_get_cache_dir", lambda: cache_dir)
        monkeypatch.setattr(search, "_get_icons_version", lambda: "0.577.0")

        v1_db = tmp_path / "v1.db"
        conn = sqlite3.connect(v1_db)
        conn.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)")
        conn.execute("INSERT INTO metadata VALUES ('version', '0.577.0')")
        conn.commit()
        conn.close()
        v1_bytes = v1_db.read_bytes()

        def fake_urlopen(_url, *, timeout=None):
            assert timeout == search.SEARCH_DB_DOWNLOAD_TIMEOUT
            return io.BytesIO(v1_bytes)

        with (
            mock.patch.object(
                search.urllib.request, "urlopen", side_effect=fake_urlopen
            ),
            pytest.raises(search.SearchNotAvailableError, match="schema"),
        ):
            search._resolve_search_db(allow_download=True)
        assert not (cache_dir / CACHED_NAME).exists()
        assert list(cache_dir.iterdir()) == []

    def test_valid_download_atomically_populates_cache(
        self, search_db, tmp_path, monkeypatch
    ):
        db_path, _ = search_db
        monkeypatch.delenv("LUCIDE_SEARCH_DB_PATH", raising=False)

        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()
        monkeypatch.setattr(search, "_get_cache_dir", lambda: cache_dir)
        monkeypatch.setattr(search, "_get_icons_version", lambda: "0.577.0")

        db_bytes = db_path.read_bytes()
        urls = []

        def fake_urlopen(url, *, timeout=None):
            assert timeout == search.SEARCH_DB_DOWNLOAD_TIMEOUT
            urls.append(url)
            return io.BytesIO(db_bytes)

        with mock.patch.object(
            search.urllib.request, "urlopen", side_effect=fake_urlopen
        ):
            result = search._resolve_search_db(allow_download=True)

        expected = cache_dir / CACHED_NAME
        assert result == expected
        assert expected.exists()
        assert list(cache_dir.iterdir()) == [expected]
        assert urls == [
            "https://github.com/mmacpherson/python-lucide/releases/download/"
            f"search-v0.577.0/lucide-search-{PACKAGE_VERSION}.db"
        ]

    def test_download_prunes_only_aged_out_other_versions(
        self, search_db, tmp_path, monkeypatch
    ):
        db_path, _ = search_db
        monkeypatch.delenv("LUCIDE_SEARCH_DB_PATH", raising=False)
        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()
        monkeypatch.setattr(search, "_get_cache_dir", lambda: cache_dir)
        monkeypatch.setattr(search, "_get_icons_version", lambda: "0.577.0")

        aged = cache_dir / "lucide-search-1.84.0-schema2.db"
        recent = cache_dir / "lucide-search-9.9.8.db"
        unrelated = cache_dir / "notes.txt"
        for path in (aged, recent, unrelated):
            path.write_bytes(b"x")
        long_ago = time.time() - 31 * 86400
        os.utime(aged, (long_ago, long_ago))
        os.utime(unrelated, (long_ago, long_ago))

        with mock.patch.object(
            search.urllib.request,
            "urlopen",
            side_effect=lambda *_a, **_k: io.BytesIO(db_path.read_bytes()),
        ):
            search._resolve_search_db(allow_download=True)

        assert {p.name for p in cache_dir.iterdir()} == {
            CACHED_NAME,
            recent.name,
            unrelated.name,
        }

    def test_prune_tolerates_a_file_vanishing_mid_scan(self, tmp_path, monkeypatch):
        keep = tmp_path / CACHED_NAME
        keep.write_bytes(b"x")
        gone = tmp_path / "lucide-search-1.0.0-schema2.db"
        real_glob = type(tmp_path).glob
        monkeypatch.setattr(
            type(tmp_path),
            "glob",
            lambda self, pattern: [*real_glob(self, pattern), gone],
        )

        search._prune_cached_search_dbs(keep=keep)

        assert keep.exists()

    def test_uninstalled_package_has_nothing_to_download(self, tmp_path, monkeypatch):
        monkeypatch.delenv("LUCIDE_SEARCH_DB_PATH", raising=False)
        monkeypatch.setattr(search, "_get_cache_dir", lambda: tmp_path)
        monkeypatch.setattr(search, "_get_package_version", lambda: None)

        assert search._resolve_search_db() is None
        with pytest.raises(search.SearchNotAvailableError, match="not installed"):
            search._resolve_search_db(allow_download=True)

    @pytest.mark.parametrize("via", ["argument", "env"])
    def test_explicit_missing_path_raises_without_fallback(
        self, search_db, tmp_path, monkeypatch, via
    ):
        db_path, _ = search_db
        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()
        # A valid cached DB exists, but an explicit path must not fall back to it
        (cache_dir / CACHED_NAME).write_bytes(db_path.read_bytes())
        monkeypatch.setattr(search, "_get_cache_dir", lambda: cache_dir)
        monkeypatch.setattr(search, "_get_icons_version", lambda: "0.577.0")
        missing = tmp_path / "missing.db"
        if via == "env":
            monkeypatch.setenv("LUCIDE_SEARCH_DB_PATH", str(missing))
            kwargs = {}
        else:
            monkeypatch.delenv("LUCIDE_SEARCH_DB_PATH", raising=False)
            kwargs = {"db_path": missing}

        with (
            mock.patch.object(search.urllib.request, "urlopen") as urlopen,
            pytest.raises(search.SearchNotAvailableError, match="not found"),
        ):
            search._resolve_search_db(allow_download=True, **kwargs)
        urlopen.assert_not_called()

    def test_explicit_wrong_schema_raises(self, tmp_path, monkeypatch):
        old = tmp_path / "old.db"
        with contextlib.closing(sqlite3.connect(old)) as conn, conn:
            conn.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)")
        monkeypatch.setenv("LUCIDE_SEARCH_DB_PATH", str(old))
        with pytest.raises(search.SearchNotAvailableError, match="schema 1"):
            search._resolve_search_db()

    def test_argument_overrides_env(self, search_db, tmp_path, monkeypatch):
        db_path, _ = search_db
        monkeypatch.setenv("LUCIDE_SEARCH_DB_PATH", str(tmp_path / "missing.db"))
        assert search._resolve_search_db(db_path) == db_path


class TestSearchDbPathArgument:
    def test_search_icons_uses_db_path_and_keys_cache_by_file(
        self, search_db, tmp_path, monkeypatch
    ):
        db_path, _ = search_db
        monkeypatch.delenv("LUCIDE_SEARCH_DB_PATH", raising=False)
        other = tmp_path / "other.db"
        other.write_bytes(db_path.read_bytes())
        with contextlib.closing(sqlite3.connect(other)) as conn, conn:
            conn.execute("DELETE FROM icon_embeddings WHERE name != 'bird'")

        with mock.patch.dict("sys.modules", {"candle_embed": mock.MagicMock()}):
            search._embedder_instances[DEFAULT_SEARCH_MODEL_ID] = FakeEmbedder()
            first = search.search_icons("x", threshold=-1.0, db_path=db_path)
            second = search.search_icons("x", threshold=-1.0, db_path=other)

        assert {r.name for r in first} == {"heart", "credit-card", "bird"}
        assert [r.name for r in second] == ["bird"]


class TestModelSelection:
    def test_unknown_model_raises(self, search_db, monkeypatch):
        db_path, _ = search_db
        monkeypatch.setenv("LUCIDE_SEARCH_DB_PATH", str(db_path))

        with (
            mock.patch.dict("sys.modules", {"candle_embed": mock.MagicMock()}),
            pytest.raises(ValueError, match="Unknown embedding model"),
        ):
            search.search_icons("test", model="not-a-model")

    def test_no_embeddings_for_model_raises(self, search_db, monkeypatch):
        # The fixture DB only has rows for the default model
        other = next(mid for mid in EMBEDDING_MODELS if mid != DEFAULT_SEARCH_MODEL_ID)
        db_path, _ = search_db
        monkeypatch.setenv("LUCIDE_SEARCH_DB_PATH", str(db_path))
        monkeypatch.setattr(search, "_get_icons_version", lambda: "0.577.0")

        with mock.patch.dict("sys.modules", {"candle_embed": mock.MagicMock()}):
            search._embedder_instances[other] = FakeEmbedder()
            with pytest.raises(search.SearchNotAvailableError, match="no embeddings"):
                search.search_icons("test", model=other)
