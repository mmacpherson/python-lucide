"""Tests for the build-time search data pipeline."""

import contextlib
import email.message
import io
import json
import sqlite3
import urllib.error
from typing import ClassVar

import candle_embed
import numpy as np
import pytest

from lucide import build_search, cli
from lucide.build_search import IconMetadata
from lucide.config import (
    DEFAULT_VLM_MODEL,
    EMBEDDING_MODELS,
    SEARCH_DB_SCHEMA_VERSION,
)

# --- Fixtures ---

ICON_METADATA: dict[str, IconMetadata] = {
    "heart": {"tags": ["emotion", "love"], "categories": ["emoji", "social"]},
    "star": {"tags": ["favorite", "rating"], "categories": ["social"]},
    "circle": {"tags": [], "categories": []},
}


@pytest.fixture
def main_db(tmp_path):
    """Create a temporary main icons database with test icons."""
    db_path = tmp_path / "lucide-icons.db"
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("CREATE TABLE icons (name TEXT PRIMARY KEY, svg TEXT NOT NULL)")
    cursor.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    cursor.execute("INSERT INTO metadata VALUES ('version', '0.577.0')")
    cursor.execute("CREATE TABLE icon_tags (name TEXT NOT NULL, tag TEXT NOT NULL)")
    cursor.execute(
        "CREATE TABLE icon_categories (name TEXT NOT NULL, category TEXT NOT NULL)"
    )
    for name, meta in ICON_METADATA.items():
        # Inserted in reverse so the test shows readers sort, not rely on rowid
        cursor.executemany(
            "INSERT INTO icon_tags VALUES (?, ?)",
            [(name, t) for t in reversed(meta["tags"])],
        )
        cursor.executemany(
            "INSERT INTO icon_categories VALUES (?, ?)",
            [(name, c) for c in reversed(meta["categories"])],
        )

    xmlns = "http://www.w3.org/2000/svg"
    for name in ("heart", "star", "circle"):
        svg = (
            f'<svg xmlns="{xmlns}" width="24" height="24" viewBox="0 0 24 24">'
            f"<circle cx='12' cy='12' r='10'></circle></svg>"
        )
        cursor.execute("INSERT INTO icons VALUES (?, ?)", (name, svg))

    conn.commit()
    conn.close()
    return db_path


@pytest.fixture
def search_db(tmp_path):
    """Return a path for the search database (not yet created)."""
    return tmp_path / "lucide-search.db"


@pytest.fixture
def jsonl_path(tmp_path):
    """Return a path for the descriptions JSONL (not yet created)."""
    return tmp_path / "gemini-icon-descriptions.jsonl"


@pytest.fixture
def sample_jsonl(jsonl_path):
    """Create a JSONL file with sample descriptions."""
    for name in ("heart", "star", "circle"):
        record = {
            "name": name,
            "description": f"A {name} icon for testing",
            "model": DEFAULT_VLM_MODEL,
            "prompt_template_hash": build_search._PROMPT_TEMPLATE_HASH,
            "lucide_version": "0.577.0",
            **ICON_METADATA[name],
            "timestamp": "2026-03-25T00:00:00+00:00",
        }
        with open(jsonl_path, "a") as f:
            f.write(json.dumps(record) + "\n")
    return jsonl_path


# --- Tests ---


class TestEnsureSearchTables:
    def test_creates_tables(self, search_db):
        build_search.ensure_search_tables(search_db)

        conn = sqlite3.connect(search_db)
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        conn.close()

        assert "icon_descriptions" in tables
        assert "icon_embeddings" in tables
        assert "metadata" in tables

    def test_idempotent(self, search_db):
        build_search.ensure_search_tables(search_db)
        build_search.ensure_search_tables(search_db)

        conn = sqlite3.connect(search_db)
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        conn.close()
        assert "icon_descriptions" in tables


class TestReadIconMetadata:
    def test_reads_sorted_tags_and_categories_from_icons_db(self, main_db):
        assert build_search.read_icon_metadata(main_db) == ICON_METADATA

    def test_metadata_line(self):
        line = build_search._format_metadata_line(ICON_METADATA["heart"])
        assert (
            line == "Its existing tags are: emotion, love. Categories: emoji, social."
        )
        assert build_search._format_metadata_line(ICON_METADATA["circle"]) == ""


class TestIsDescriptionCurrent:
    def _record(self, **overrides):
        return {
            "name": "heart",
            "description": "d",
            "model": DEFAULT_VLM_MODEL,
            "prompt_template_hash": build_search._PROMPT_TEMPLATE_HASH,
            **ICON_METADATA["heart"],
            **overrides,
        }

    def test_current(self):
        record = self._record(tags=["love", "emotion"])  # order is ignored
        assert build_search.is_description_current(record, ICON_METADATA["heart"])

    @pytest.mark.parametrize(
        "overrides",
        [
            {"prompt_template_hash": "0ld"},
            {"model": "older-model"},
            {"tags": ["love", "emotion", "$group:feeling"]},
            {"categories": ["social"]},
        ],
    )
    def test_stale(self, overrides):
        record = self._record(**overrides)
        assert not build_search.is_description_current(record, ICON_METADATA["heart"])


class TestLoadDescriptionsJsonl:
    def test_loads_records(self, sample_jsonl):
        records = build_search.load_descriptions_jsonl(sample_jsonl)
        assert set(records.keys()) == {"heart", "star", "circle"}
        assert records["heart"]["description"] == "A heart icon for testing"
        assert records["heart"]["model"] == DEFAULT_VLM_MODEL

    def test_empty_file(self, jsonl_path):
        jsonl_path.write_text("")
        records = build_search.load_descriptions_jsonl(jsonl_path)
        assert records == {}


class TestGenerateDescriptions:
    def test_requires_api_key(self, main_db, jsonl_path, monkeypatch):
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        with pytest.raises(ValueError, match="Gemini API key"):
            build_search.generate_descriptions(main_db, jsonl_path)

    def test_writes_jsonl(self, main_db, jsonl_path, monkeypatch):
        prompts = {}

        def fake_gemini(prompt, _image, _key, **_kw):
            prompts[prompt.split('"')[1]] = prompt
            return "Description for icon"

        monkeypatch.setattr(build_search, "_call_gemini", fake_gemini)
        monkeypatch.setattr(
            build_search,
            "_render_svg_to_png",
            lambda svg, **kw: b"\x89PNG fake data",
        )

        count = build_search.generate_descriptions(
            main_db,
            jsonl_path,
            api_key="fake-key",
        )

        assert count == 3
        assert "Its existing tags are: emotion, love." in prompts["heart"]
        assert jsonl_path.exists()

        records = build_search.load_descriptions_jsonl(jsonl_path)
        assert len(records) == 3
        assert all(r["model"] == DEFAULT_VLM_MODEL for r in records.values())
        assert records["heart"]["tags"] == ["emotion", "love"]
        assert records["circle"]["tags"] == []
        assert records["heart"]["lucide_version"] == "0.577.0"

    def test_incremental_skips_existing(self, main_db, sample_jsonl, monkeypatch):
        monkeypatch.setattr(
            build_search,
            "_call_gemini",
            lambda prompt, image, key, **kw: "New description",
        )
        monkeypatch.setattr(
            build_search,
            "_render_svg_to_png",
            lambda svg, **kw: b"\x89PNG fake data",
        )

        # sample_jsonl already has heart, star, circle
        count = build_search.generate_descriptions(
            main_db,
            sample_jsonl,
            api_key="fake-key",
            incremental=True,
        )
        assert count == 0  # All already exist

    @pytest.mark.parametrize(
        ("field", "stale_value"),
        [
            ("prompt_template_hash", "0ld-pr0mpt-hash"),
            ("tags", ["$extends:love-heart"]),
        ],
    )
    def test_incremental_regenerates_stale_records(
        self, main_db, sample_jsonl, monkeypatch, field, stale_value
    ):
        records = build_search.load_descriptions_jsonl(sample_jsonl)
        records["heart"][field] = stale_value
        with open(sample_jsonl, "w") as f:
            for rec in records.values():
                f.write(json.dumps(rec) + "\n")

        monkeypatch.setattr(
            build_search,
            "_call_gemini",
            lambda prompt, image, key, **kw: "Regenerated description",
        )
        monkeypatch.setattr(
            build_search,
            "_render_svg_to_png",
            lambda svg, **kw: b"\x89PNG fake data",
        )

        count = build_search.generate_descriptions(
            main_db,
            sample_jsonl,
            api_key="fake-key",
            incremental=True,
        )
        assert count == 1  # Only the stale record is regenerated

        records = build_search.load_descriptions_jsonl(sample_jsonl)
        assert records["heart"]["description"] == "Regenerated description"
        assert build_search.is_description_current(
            records["heart"], ICON_METADATA["heart"]
        )
        assert records["star"]["description"] == "A star icon for testing"


class _FakeTextEmbedding:
    """Stand-in for candle-embed so tests stay offline and fast.

    Vectors are deterministic per (model, text) so identical inputs embed
    identically across calls.
    """

    texts_seen: ClassVar[list[str]] = []

    def __init__(self, model_name: str, **_kwargs):
        self.model_name = model_name
        self.dim = next(
            cfg.dim
            for cfg in EMBEDDING_MODELS.values()
            if cfg.python_model == model_name
        )

    def embed(self, texts):
        for text in texts:
            _FakeTextEmbedding.texts_seen.append(text)
            seed = abs(hash((self.model_name, text))) % (2**32)
            rng = np.random.default_rng(seed)
            yield rng.standard_normal(self.dim).astype(np.float32)


@pytest.fixture
def fake_embedder(monkeypatch):
    """Replace candle_embed's TextEmbedding with the offline fake."""
    monkeypatch.setattr(candle_embed, "TextEmbedding", _FakeTextEmbedding)
    monkeypatch.setattr(_FakeTextEmbedding, "texts_seen", [])
    return _FakeTextEmbedding


MODEL_IDS = set(EMBEDDING_MODELS)


@pytest.fixture
def sample_clusters(tmp_path):
    """Create a clusters JSON file."""
    data = {
        "clusters": {
            "0": {"icons": ["heart", "star"], "theme": "Love & Favorites"},
            "1": {"icons": ["circle"], "theme": "Shapes"},
            "-1": {"icons": [], "theme": "Unclustered"},
        },
        "generated_at": "2026-03-26T00:00:00+00:00",
        "naming_model": "test",
    }
    path = tmp_path / "clusters.json"
    path.write_text(json.dumps(data))
    return path


class TestBuildSearchDb:
    @pytest.mark.usefixtures("fake_embedder")
    def test_builds_db_from_jsonl(
        self, sample_jsonl, search_db, sample_clusters, main_db
    ):
        build_search.build_search_db(
            sample_jsonl, search_db, sample_clusters, icons_db_path=main_db
        )

        conn = sqlite3.connect(search_db)

        # Check descriptions
        desc_rows = conn.execute(
            "SELECT name, description FROM icon_descriptions ORDER BY name"
        ).fetchall()
        assert len(desc_rows) == 3
        assert desc_rows[0][0] == "circle"

        # One embedding per icon per model
        emb_rows = conn.execute(
            "SELECT name, embedding, model FROM icon_embeddings"
        ).fetchall()
        assert len(emb_rows) == 3 * len(MODEL_IDS)
        for name, blob, model_id in emb_rows:
            assert model_id in MODEL_IDS
            emb = np.frombuffer(blob, dtype=np.float32)
            assert emb.shape == (EMBEDDING_MODELS[model_id].dim,)
            assert name in {"heart", "star", "circle"}

        # Check metadata
        meta = dict(conn.execute("SELECT key, value FROM metadata").fetchall())
        assert meta["version"] == "0.577.0"
        assert meta["schema_version"] == str(SEARCH_DB_SCHEMA_VERSION)
        assert set(json.loads(meta["embedding_models"])) == MODEL_IDS
        assert "built_at" in meta

        # Check clusters were loaded
        cluster_rows = conn.execute(
            "SELECT name, theme FROM icon_clusters ORDER BY name"
        ).fetchall()
        assert len(cluster_rows) == 3
        themes = {r[1] for r in cluster_rows}
        assert "Love & Favorites" in themes
        assert "Shapes" in themes

        conn.close()

    @pytest.mark.usefixtures("fake_embedder")
    def test_rebuilds_from_scratch(
        self, sample_jsonl, search_db, sample_clusters, main_db
    ):
        for _ in range(2):  # the second build replaces, not duplicates
            build_search.build_search_db(
                sample_jsonl, search_db, sample_clusters, icons_db_path=main_db
            )

        conn = sqlite3.connect(search_db)
        count = conn.execute("SELECT COUNT(*) FROM icon_descriptions").fetchone()[0]
        emb_count = conn.execute("SELECT COUNT(*) FROM icon_embeddings").fetchone()[0]
        conn.close()
        assert count == 3
        assert emb_count == 3 * len(MODEL_IDS)

    @pytest.mark.usefixtures("fake_embedder")
    def test_embedding_text_uses_icons_db_metadata(
        self, sample_jsonl, search_db, sample_clusters, main_db, caplog
    ):
        records = build_search.load_descriptions_jsonl(sample_jsonl)
        records["heart"]["tags"] = ["$group:feeling", "stale-tag"]
        records["heart"]["categories"] = ["$extends:heart-pulse"]
        sample_jsonl.write_text("".join(json.dumps(r) + "\n" for r in records.values()))

        build_search.build_search_db(
            sample_jsonl, search_db, sample_clusters, icons_db_path=main_db
        )

        heart_texts = [t for t in _FakeTextEmbedding.texts_seen if "heart icon" in t]
        assert heart_texts
        for text in heart_texts:
            assert "Tags: emotion, love. Categories: emoji, social." in text
            assert "$" not in text
            assert "stale-tag" not in text
        assert "1 descriptions were generated from a different" in caplog.text

    @pytest.mark.usefixtures("fake_embedder")
    def test_skips_descriptions_for_icons_not_in_db(
        self, sample_jsonl, search_db, sample_clusters, main_db
    ):
        with open(sample_jsonl, "a") as f:
            f.write(json.dumps({"name": "removed-icon", "description": "x"}) + "\n")

        build_search.build_search_db(
            sample_jsonl, search_db, sample_clusters, icons_db_path=main_db
        )

        with contextlib.closing(sqlite3.connect(search_db)) as conn, conn:
            names = {r[0] for r in conn.execute("SELECT name FROM icon_descriptions")}
        assert names == {"heart", "star", "circle"}


def test_embedding_text_format():
    text = build_search.embedding_text("arrow-up", "An arrow.", ICON_METADATA["star"])
    assert text == "arrow up. Tags: favorite, rating. Categories: social. An arrow."
    bare = build_search.embedding_text("circle", "A circle.", ICON_METADATA["circle"])
    assert bare == "circle. A circle."


@pytest.mark.usefixtures("fake_embedder")
@pytest.mark.parametrize("contents", ["", '{"name": "gone", "description": "x"}\n'])
def test_build_search_db_fails_when_nothing_to_build(
    jsonl_path, search_db, sample_clusters, main_db, contents
):
    jsonl_path.write_text(contents)
    with pytest.raises(ValueError, match="No descriptions"):
        build_search.build_search_db(
            jsonl_path, search_db, sample_clusters, icons_db_path=main_db
        )
    assert not search_db.exists()


@pytest.mark.usefixtures("fake_embedder")
class TestVerifySearchDb:
    @pytest.fixture
    def built(self, sample_jsonl, search_db, sample_clusters, main_db):
        build_search.build_search_db(
            sample_jsonl, search_db, sample_clusters, icons_db_path=main_db
        )
        return search_db

    def test_accepts_fresh_build(self, built, main_db):
        build_search.verify_search_db(built, main_db)

    def test_missing_file(self, search_db, main_db):
        with pytest.raises(ValueError, match="not built"):
            build_search.verify_search_db(search_db, main_db)

    def test_reports_every_problem(self, built, main_db):
        with contextlib.closing(sqlite3.connect(built)) as conn, conn:
            conn.execute("UPDATE metadata SET value = '1' WHERE key = 'schema_version'")
            conn.execute("UPDATE metadata SET value = '0.1.0' WHERE key = 'version'")
            conn.execute("DELETE FROM icon_embeddings WHERE name = 'heart'")
        with pytest.raises(ValueError) as excinfo:
            build_search.verify_search_db(built, main_db)
        message = str(excinfo.value)
        assert "schema_version is '1'" in message
        assert "Lucide version is '0.1.0'" in message
        for model_id in EMBEDDING_MODELS:
            assert f"{model_id}: 2 embeddings for 3 descriptions" in message


def _gemini_ok(text="A described icon"):
    body = {"candidates": [{"content": {"parts": [{"text": text}]}}]}
    return io.BytesIO(json.dumps(body).encode())


def _http_error(code, retry_after=None):
    headers = email.message.Message()
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return urllib.error.HTTPError("https://example.invalid", code, "err", headers, None)


class TestCallGemini:
    def _call(self, monkeypatch, outcomes):
        requests = []
        delays = []
        responses = iter(outcomes)

        def fake_urlopen(req, timeout):
            assert timeout > 0
            requests.append(req)
            outcome = next(responses)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        monkeypatch.setattr(build_search.urllib.request, "urlopen", fake_urlopen)
        text = build_search._call_gemini(
            "prompt", b"png", "secret-key", sleep=delays.append
        )
        return text, requests, delays

    def test_key_sent_in_header_not_url(self, monkeypatch):
        text, requests, _ = self._call(monkeypatch, [_gemini_ok()])
        assert text == "A described icon"
        assert "secret-key" not in requests[0].full_url
        assert requests[0].get_header("X-goog-api-key") == "secret-key"

    @pytest.mark.parametrize(
        "error",
        [
            _http_error(429),
            _http_error(503),
            urllib.error.URLError("connection reset"),
            TimeoutError("timed out"),
        ],
    )
    def test_retries_transient_failures(self, monkeypatch, error):
        text, requests, delays = self._call(monkeypatch, [error, error, _gemini_ok()])
        assert text == "A described icon"
        assert len(requests) == 3
        assert len(delays) == 2
        assert all(0 <= d <= build_search._GEMINI_BACKOFF_MAX_SECONDS for d in delays)

    def test_honours_retry_after(self, monkeypatch):
        _, _, delays = self._call(
            monkeypatch, [_http_error(429, retry_after="7"), _gemini_ok()]
        )
        assert delays == [7.0]

    @pytest.mark.parametrize("code", [400, 403, 404])
    def test_does_not_retry_client_errors(self, monkeypatch, code):
        text, requests, delays = self._call(monkeypatch, [_http_error(code)])
        assert text is None
        assert len(requests) == 1
        assert delays == []

    def test_gives_up_after_max_attempts(self, monkeypatch):
        attempts = build_search._GEMINI_MAX_ATTEMPTS
        text, requests, delays = self._call(monkeypatch, [_http_error(500)] * attempts)
        assert text is None
        assert len(requests) == attempts
        assert len(delays) == attempts - 1

    def test_empty_text_is_a_failure(self, monkeypatch):
        text, _, _ = self._call(monkeypatch, [_gemini_ok(text="  ")])
        assert text is None


class TestDescribeFailures:
    def test_raises_when_icons_left_undescribed(self, main_db, jsonl_path, monkeypatch):
        monkeypatch.setattr(
            build_search,
            "_call_gemini",
            lambda prompt, _image, _key, **_kw: None if '"star"' in prompt else "ok",
        )
        monkeypatch.setattr(
            build_search, "_render_svg_to_png", lambda svg, **kw: b"png"
        )

        with pytest.raises(build_search.DescriptionsIncompleteError) as excinfo:
            build_search.generate_descriptions(main_db, jsonl_path, api_key="k")

        assert excinfo.value.missing == ["star"]
        assert excinfo.value.generated == 2
        assert "1 of 3 icons" in str(excinfo.value)
        # Successful descriptions are kept, so a rerun only retries the rest
        assert set(build_search.load_descriptions_jsonl(jsonl_path)) == {
            "heart",
            "circle",
        }

    def test_cli_describe_exits_nonzero(self, main_db, jsonl_path, monkeypatch):
        monkeypatch.setattr(build_search, "_call_gemini", lambda *_args, **_kw: None)
        monkeypatch.setattr(
            build_search, "_render_svg_to_png", lambda svg, **kw: b"png"
        )
        monkeypatch.setenv("GEMINI_API_KEY", "k")
        argv = ["lucide", "describe", "--icons-db", str(main_db), "-o", str(jsonl_path)]
        monkeypatch.setattr("sys.argv", argv)
        assert cli.main() == 1
