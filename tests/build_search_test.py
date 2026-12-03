"""Tests for the build-time search data pipeline."""

import contextlib
import email.message
import hashlib
import io
import json
import os
import pathlib
import re
import shutil
import sqlite3
import subprocess
import urllib.error
from typing import Any, ClassVar
from unittest import mock

import candle_embed
import numpy as np
import pytest

from lucide.config import (
    DEFAULT_VLM_MODEL,
    EMBEDDING_MODELS,
    SEARCH_DB_SCHEMA_VERSION,
)
from lucide.db import IconMetadata, read_icon_metadata
from lucide_data import build_search, cli

# --- Fixtures ---

ICON_METADATA: dict[str, IconMetadata] = {
    "heart": {"tags": ["emotion", "love"], "categories": ["emoji", "social"]},
    "star": {"tags": ["favorite", "rating"], "categories": ["social"]},
    "circle": {"tags": [], "categories": []},
}


def _svg(body: str) -> str:
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24"'
        ' viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">'
        f"{body}</svg>"
    )


ICON_SVGS = {
    "heart": _svg('<path d="M12 21 3 12a5 5 0 0 1 9-6 5 5 0 0 1 9 6z"/>'),
    "star": _svg(
        '<polygon points="12 2 15 9 22 9 16 14 18 21 12 17 6 21 8 14 2 9 9 9"/>'
    ),
    "circle": _svg('<circle cx="12" cy="12" r="10"/>'),
}


def _current_record(name: str, **overrides) -> Any:
    """A record generated from the fixture icon's current inputs."""
    inputs = build_search.description_inputs({name: ICON_SVGS[name]})
    record = {
        "name": name,
        "description": f"A {name} icon for testing",
        "model": inputs[name].model,
        "prompt_template_hash": inputs[name].prompt_template_hash,
        "render_recipe": inputs[name].render_recipe,
        "svg_sha256": inputs[name].svg_sha256,
        "provenance": "verified",
        "lucide_version": "0.577.0",
        **ICON_METADATA[name],
        "timestamp": "2026-03-25T00:00:00+00:00",
    }
    record.update(overrides)
    return record


def _write_jsonl(path, records) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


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

    for name, svg in ICON_SVGS.items():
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
    """Create a JSONL file with current descriptions for every fixture icon."""
    _write_jsonl(jsonl_path, [_current_record(n) for n in ("heart", "star", "circle")])
    return jsonl_path


# --- Tests ---


class TestReadIconMetadata:
    def test_reads_sorted_tags_and_categories_from_icons_db(self, main_db):
        assert read_icon_metadata(main_db) == ICON_METADATA

    def test_metadata_line(self):
        line = build_search._format_metadata_line(ICON_METADATA["heart"])
        assert (
            line == "Its existing tags are: emotion, love. Categories: emoji, social."
        )
        assert build_search._format_metadata_line(ICON_METADATA["circle"]) == ""


class TestSvgSha256:
    def test_shape(self):
        digest = build_search.svg_sha256(ICON_SVGS["circle"])
        assert len(digest) == 16
        assert set(digest) <= set("0123456789abcdef")

    def test_any_edit_changes_it(self):
        moved = ICON_SVGS["circle"].replace('cx="12"', 'cx="12.5"')
        assert build_search.svg_sha256(moved) != build_search.svg_sha256(
            ICON_SVGS["circle"]
        )

    def test_needs_no_renderer(self):
        with mock.patch.dict("sys.modules", {"cairosvg": None, "cairocffi": None}):
            assert build_search.description_inputs(ICON_SVGS)


class TestDescriptionStatus:
    def _status(self, record, svg=None):
        name = record["name"] if record else "heart"
        inputs = build_search.description_inputs({name: svg or ICON_SVGS[name]})
        return build_search.description_status(record, inputs[name])

    def test_current(self):
        assert self._status(_current_record("heart")) == "current"

    def test_missing(self):
        assert self._status(None) == "missing"

    @pytest.mark.parametrize(
        "overrides",
        [
            # Tag, category and Lucide version edits don't touch the picture
            # or the prompt template, so the description stands
            {"tags": ["completely", "different"]},
            {"categories": []},
            {"lucide_version": "9.9.9"},
            # Aliases are not a description input at all; listed for the
            # record that renaming an alias cannot reach description_status
        ],
    )
    def test_metadata_edits_do_not_invalidate(self, overrides):
        assert self._status(_current_record("heart", **overrides)) == "current"

    @pytest.mark.parametrize(
        "overrides",
        [
            {"prompt_template_hash": "0ld-pr0mpt"},
            {"model": "an-older-vlm"},
            {"render_recipe": "cairosvg-48px/v0"},
            {"tags": ["love", "$group:feeling"]},
            {"categories": ["$extends:heart-pulse"]},
        ],
    )
    def test_stale(self, overrides):
        assert self._status(_current_record("heart", **overrides)) == "stale"

    def test_redrawn_icon_is_stale(self):
        redrawn = ICON_SVGS["circle"].replace('r="10"', 'r="6"')
        assert self._status(_current_record("circle"), svg=redrawn) == "stale"

    def test_legacy_record_is_accepted_but_marked(self):
        legacy = _current_record("heart")
        for key in ("render_recipe", "svg_sha256", "provenance"):
            del legacy[key]
        inputs = build_search.description_inputs({"heart": ICON_SVGS["heart"]})
        migrated = build_search._migrate_legacy(legacy, inputs["heart"])
        assert migrated["provenance"] == "legacy"
        assert build_search.description_status(migrated, inputs["heart"]) == "legacy"

    def test_legacy_with_directives_is_stale(self):
        legacy = _current_record("heart", provenance="legacy", tags=["$group:love"])
        assert self._status(legacy) == "stale"


class TestCompactDescriptions:
    def test_folds_duplicates_drops_removed_and_sorts(self, jsonl_path):
        legacy_star = _current_record("star")
        for key in ("render_recipe", "svg_sha256", "provenance"):
            del legacy_star[key]
        _write_jsonl(
            jsonl_path,
            [
                _current_record("star", description="old"),
                _current_record("heart"),
                {"name": "gone", "description": "an icon removed upstream"},
                legacy_star,
            ],
        )
        inputs = build_search.description_inputs(
            {n: ICON_SVGS[n] for n in ("heart", "star")}
        )

        assert build_search.compact_descriptions(jsonl_path, inputs) == 2

        lines = [json.loads(line) for line in jsonl_path.read_text().splitlines()]
        assert [r["name"] for r in lines] == ["heart", "star"]
        # The last record per name wins, and ones without an SVG hash become legacy
        assert lines[1]["description"] == "A star icon for testing"
        assert lines[1]["provenance"] == "legacy"
        assert lines[1]["svg_sha256"] == inputs["star"].svg_sha256
        assert not list(jsonl_path.parent.glob(".*.tmp"))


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
            ("svg_sha256", "0" * 16),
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

        count = build_search.generate_descriptions(
            main_db,
            sample_jsonl,
            api_key="fake-key",
            incremental=True,
        )
        assert count == 1  # Only the stale record is regenerated

        records = build_search.load_descriptions_jsonl(sample_jsonl)
        assert records["heart"]["description"] == "Regenerated description"
        assert records["heart"]["provenance"] == "verified"
        assert (
            build_search.description_status(
                records["heart"],
                build_search.description_inputs({"heart": ICON_SVGS["heart"]})["heart"],
            )
            == "current"
        )
        # Compacted: one line per icon, sorted
        names = [
            json.loads(line)["name"] for line in sample_jsonl.read_text().splitlines()
        ]
        assert names == ["circle", "heart", "star"]
        assert records["star"]["description"] == "A star icon for testing"


class _FakeTextEmbedding:
    """Stand-in for candle-embed so tests stay offline and fast.

    Vectors are deterministic per (model, text) across processes (``hash``
    is salted per process, so it can't seed them), and texts mentioning
    ``icon-NN`` land near one of four axes by NN, so clustering tests get
    real, stable clusters rather than noise.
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
            digest = hashlib.sha256(f"{self.model_name}\0{text}".encode()).digest()
            rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
            group = re.search(r"icon-(\d+)", text)
            if group is None:
                yield rng.standard_normal(self.dim).astype(np.float32)
                continue
            center = np.zeros(self.dim)
            center[int(group.group(1)) % 4] = 1.0
            yield (center + rng.normal(0.0, 0.03, self.dim)).astype(np.float32)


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
        "coords": {"heart": [0.1, 0.2], "star": [0.3, 0.4], "circle": [0.5, 0.6]},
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
        self, sample_jsonl, search_db, sample_clusters, main_db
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

    def test_accepts_fresh_build(self, built, main_db, sample_clusters):
        build_search.verify_search_db(built, main_db, sample_clusters)

    def test_rejects_icons_without_descriptions(
        self, sample_jsonl, search_db, sample_clusters, main_db
    ):
        # An icon update landed without GEMINI_API_KEY: "star" has no
        # description, so the search DB silently omits it
        records = build_search.load_descriptions_jsonl(sample_jsonl)
        del records["star"]
        sample_jsonl.write_text("".join(json.dumps(r) + "\n" for r in records.values()))
        build_search.build_search_db(
            sample_jsonl, search_db, sample_clusters, icons_db_path=main_db
        )
        with pytest.raises(ValueError, match="1 icons without a description: star"):
            build_search.verify_search_db(search_db, main_db, sample_clusters)

    def test_missing_file(self, search_db, main_db, sample_clusters):
        with pytest.raises(ValueError, match="not built"):
            build_search.verify_search_db(search_db, main_db, sample_clusters)

    def test_reports_every_problem(self, built, main_db, sample_clusters):
        with contextlib.closing(sqlite3.connect(built)) as conn, conn:
            conn.execute("UPDATE metadata SET value = '1' WHERE key = 'schema_version'")
            conn.execute("UPDATE metadata SET value = '0.1.0' WHERE key = 'version'")
            conn.execute("DELETE FROM icon_embeddings WHERE name = 'heart'")
        with pytest.raises(ValueError) as excinfo:
            build_search.verify_search_db(built, main_db, sample_clusters)
        message = str(excinfo.value)
        assert "schema_version is '1'" in message
        assert "Lucide version is '0.1.0'" in message
        for model_id in EMBEDDING_MODELS:
            assert f"{model_id}: 1 icons without an embedding: heart" in message

    def test_rejects_bad_vectors(self, built, main_db, sample_clusters):
        with contextlib.closing(sqlite3.connect(built)) as conn, conn:
            conn.execute(
                "UPDATE icon_embeddings SET embedding = ? WHERE name = 'star'",
                (np.full(3, np.nan, dtype=np.float32).tobytes(),),
            )
        with pytest.raises(ValueError, match="wrong size or not finite: star"):
            build_search.verify_search_db(built, main_db, sample_clusters)

    def test_rejects_cluster_rows_out_of_step_with_file(
        self, built, main_db, sample_clusters
    ):
        with contextlib.closing(sqlite3.connect(built)) as conn, conn:
            conn.execute(
                "UPDATE icon_clusters SET theme = 'Renamed' WHERE name = 'star'"
            )
        with pytest.raises(ValueError, match="does not match the clusters file"):
            build_search.verify_search_db(built, main_db, sample_clusters)


class TestClusterLayoutProblems:
    ICONS = frozenset({"heart", "star", "circle"})

    def _layout(self, **overrides):
        data = {
            "clusters": {
                "0": {"icons": ["heart", "star"], "theme": "Love"},
                "-1": {"icons": ["circle"], "theme": "Unclustered"},
            },
            "coords": {"heart": [0.0, 1.0], "star": [1.0, 0.0], "circle": [2, 2]},
        }
        data.update(overrides)
        return data

    def test_noise_counts_as_coverage(self):
        assert (
            build_search.cluster_layout_problems(self._layout(), set(self.ICONS)) == []
        )

    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            (
                {"clusters": {"0": {"icons": ["heart", "star"], "theme": "Love"}}},
                "1 icons in no cluster (not even noise): circle",
            ),
            (
                {
                    "clusters": {
                        "0": {"icons": ["heart", "star", "circle"], "theme": "Love"},
                        "-1": {"icons": ["circle"], "theme": "Unclustered"},
                    }
                },
                "1 icons in several clusters: circle",
            ),
            (
                {
                    "clusters": {
                        "0": {"icons": ["heart", "star", "circle"], "theme": " "}
                    }
                },
                "cluster 0 has no theme",
            ),
            (
                {"coords": {"heart": [0.0, 1.0], "star": [1.0, 0.0]}},
                "1 icons without map coordinates: circle",
            ),
            (
                {
                    "coords": {
                        "heart": [0.0],
                        "star": [1.0, None],
                        "circle": [float("inf"), 0],
                    }
                },
                "3 malformed coordinates",
            ),
        ],
    )
    def test_reports(self, overrides, message):
        problems = build_search.cluster_layout_problems(
            self._layout(**overrides), set(self.ICONS)
        )
        assert any(message in p for p in problems), problems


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

    def test_partial_failure_still_compacts(self, main_db, sample_jsonl, monkeypatch):
        # heart and star are stale and get regenerated (appended); star fails
        records = build_search.load_descriptions_jsonl(sample_jsonl)
        for name in ("heart", "star"):
            records[name]["model"] = "an-older-vlm"
        _write_jsonl(sample_jsonl, records.values())
        monkeypatch.setattr(
            build_search,
            "_call_gemini",
            lambda prompt, _image, _key, **_kw: None if '"star"' in prompt else "new",
        )

        with pytest.raises(build_search.DescriptionsIncompleteError):
            build_search.generate_descriptions(main_db, sample_jsonl, api_key="k")

        names = [
            json.loads(line)["name"] for line in sample_jsonl.read_text().splitlines()
        ]
        assert names == ["circle", "heart", "star"]

    def test_cli_describe_exits_nonzero(self, main_db, jsonl_path, monkeypatch):
        monkeypatch.setattr(build_search, "_call_gemini", lambda *_args, **_kw: None)
        monkeypatch.setenv("GEMINI_API_KEY", "k")
        argv = [
            "describe",
            "--icons-db",
            str(main_db),
            "-o",
            str(jsonl_path),
            "--allow-paid",
        ]
        assert cli.main(argv) == 1


@pytest.fixture
def data_dir(tmp_path, fake_embedder):
    """A 40-icon data directory with a current description for each icon."""
    del fake_embedder  # requested for its patch only
    db = tmp_path / "lucide-icons.db"
    svgs = {
        f"icon-{i:02d}": _svg(
            f'<circle cx="{4 + i % 8 * 2}" cy="{4 + i // 8 * 4}" r="3"/>'
        )
        for i in range(40)
    }
    with contextlib.closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE TABLE icons (name TEXT PRIMARY KEY, svg TEXT NOT NULL)")
        conn.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)")
        conn.execute("INSERT INTO metadata VALUES ('version', '1.0.0')")
        conn.execute("CREATE TABLE icon_tags (name TEXT, tag TEXT)")
        conn.execute("CREATE TABLE icon_categories (name TEXT, category TEXT)")
        conn.executemany("INSERT INTO icons VALUES (?, ?)", svgs.items())
    inputs = build_search.description_inputs(svgs)
    _write_jsonl(
        tmp_path / "gemini-icon-descriptions.jsonl",
        [
            {
                **_current_record("circle"),
                "name": n,
                "description": f"Icon number {n}",
                "svg_sha256": inputs[n].svg_sha256,
                "tags": [],
                "categories": [],
            }
            for n in svgs
        ],
    )
    return tmp_path


def _run(*argv):
    return cli.main(list(argv))


def _name_all(data, **_kwargs):
    for cid, cluster in data["clusters"].items():
        cluster["theme"] = "Unclustered" if cid == "-1" else f"Theme {cid}"
    return data


class TestSearchDataCommands:
    def _paths(self, d):
        return ["--icons-db", str(d / "lucide-icons.db")]

    def test_describe_is_a_dry_run_without_allow_paid(
        self, data_dir, monkeypatch, capsys
    ):
        def no_gemini(*_args, **_kwargs):
            raise AssertionError("Gemini must not be called")

        monkeypatch.setattr(build_search, "_call_gemini", no_gemini)
        assert _run("describe", *self._paths(data_dir)) == 0
        out = capsys.readouterr().out
        assert "40 current" in out
        assert "Would describe 0 icons" in out

    def test_describe_accepts_the_flag_the_makefile_passes(self, data_dir, capsys):
        jsonl = data_dir / "gemini-icon-descriptions.jsonl"
        args = [*self._paths(data_dir), "--descriptions-file", str(jsonl)]
        assert _run("describe", *args) == 0
        assert "Would describe 0 icons" in capsys.readouterr().out

    def test_cluster_refuses_without_allow_paid(self, data_dir):
        assert _run("cluster", *self._paths(data_dir)) == 2

    def test_refit_then_weekly_placement(self, data_dir, monkeypatch):
        monkeypatch.setattr("lucide_data.build_clusters.name_clusters", _name_all)
        summary = data_dir / "summary.json"
        assert (
            _run(
                "cluster",
                *self._paths(data_dir),
                "--allow-paid",
                "--summary-json",
                str(summary),
            )
            == 0
        )
        report = json.loads(summary.read_text())
        assert report["placeholders"] == []
        assert {"clusters", "unclustered", "changes"} <= report.keys()
        assert (data_dir / "lucide-icon-clusters-fit.npy").exists()
        assert _run("data", "check", *self._paths(data_dir)) == 0

        # A weekly update adds an icon: it is described, then placed for free
        svg = _svg('<circle cx="9" cy="9" r="3"/>')
        icons_db = data_dir / "lucide-icons.db"
        with contextlib.closing(sqlite3.connect(icons_db)) as conn, conn:
            conn.execute("INSERT INTO icons VALUES ('icon-new', ?)", (svg,))
        inputs = build_search.description_inputs({"icon-new": svg})
        with open(data_dir / "gemini-icon-descriptions.jsonl", "a") as f:
            record = {
                **_current_record("circle"),
                "name": "icon-new",
                "svg_sha256": inputs["icon-new"].svg_sha256,
            }
            f.write(json.dumps(record) + "\n")
        fit_before = (data_dir / "lucide-icon-clusters-fit.npy").read_bytes()

        assert _run("build-search", *self._paths(data_dir)) == 0

        layout = json.loads((data_dir / "lucide-icon-clusters.json").read_text())
        assert layout["placed"] == ["icon-new"]
        assert "icon-new" in layout["coords"]
        assert (data_dir / "lucide-icon-clusters-fit.npy").read_bytes() == fit_before
        search_db = data_dir / "lucide-search.db"
        assert (
            _run(
                "data",
                "check",
                *self._paths(data_dir),
                "--search-db",
                str(search_db),
            )
            == 0
        )

    def test_cluster_exits_1_on_placeholder_names(self, data_dir, monkeypatch):
        def placeholders(data, **_kwargs):
            for cid, cluster in data["clusters"].items():
                cluster["theme"] = "Unclustered" if cid == "-1" else f"Cluster {cid}"
            return data

        monkeypatch.setattr("lucide_data.build_clusters.name_clusters", placeholders)
        assert _run("cluster", *self._paths(data_dir), "--allow-paid") == 1

    def test_data_check_exit_status(self, data_dir, monkeypatch, capsys):
        monkeypatch.setattr("lucide_data.build_clusters.name_clusters", _name_all)
        assert _run("cluster", *self._paths(data_dir), "--allow-paid") == 0
        jsonl = data_dir / "gemini-icon-descriptions.jsonl"
        records = build_search.load_descriptions_jsonl(jsonl)
        del records["icon-03"]
        records["icon-04"]["model"] = "an-older-vlm"
        _write_jsonl(jsonl, records.values())
        capsys.readouterr()

        assert _run("data", "check", *self._paths(data_dir)) == 1
        out = capsys.readouterr().out
        assert "1 missing descriptions: icon-03" in out
        assert "1 stale descriptions: icon-04" in out

        assert _run("data", "check", *self._paths(data_dir), "--report-only") == 0
        capsys.readouterr()
        _run("data", "check", *self._paths(data_dir), "--json")
        report = json.loads(capsys.readouterr().out)
        assert report["descriptions"]["missing"] == 1
        assert report["descriptions"]["stale"] == 1
        assert report["layout_fitted"] is True

    def test_data_check_lists_each_layout_problem_once(
        self, data_dir, monkeypatch, capsys
    ):
        monkeypatch.setattr("lucide_data.build_clusters.name_clusters", _name_all)
        assert _run("cluster", *self._paths(data_dir), "--allow-paid") == 0
        clusters = data_dir / "lucide-icon-clusters.json"
        layout = json.loads(clusters.read_text())
        del layout["coords"]["icon-07"]
        clusters.write_text(json.dumps(layout))
        capsys.readouterr()

        search_db = ["--search-db", str(data_dir / "lucide-search.db")]
        assert _run("data", "check", *self._paths(data_dir), *search_db) == 1
        out = capsys.readouterr().out
        assert out.count("icons without map coordinates") == 1

    def test_missing_clusters_file_is_the_only_layout_complaint(
        self, data_dir, monkeypatch, capsys
    ):
        monkeypatch.setattr("lucide_data.build_clusters.name_clusters", _name_all)
        assert _run("cluster", *self._paths(data_dir), "--allow-paid") == 0
        (data_dir / "lucide-icon-clusters.json").unlink()
        capsys.readouterr()

        search_db = ["--search-db", str(data_dir / "lucide-search.db")]
        assert _run("data", "check", *self._paths(data_dir), *search_db) == 1
        out = capsys.readouterr().out
        assert "clusters file not found" in out
        assert "does not match the clusters file" not in out

    def test_layout_is_not_fitted_without_its_fit_input(
        self, data_dir, monkeypatch, capsys
    ):
        monkeypatch.setattr("lucide_data.build_clusters.name_clusters", _name_all)
        assert _run("cluster", *self._paths(data_dir), "--allow-paid") == 0
        (data_dir / "lucide-icon-clusters-fit.npy").unlink()
        capsys.readouterr()

        _run("data", "check", *self._paths(data_dir), "--json")
        assert json.loads(capsys.readouterr().out)["layout_fitted"] is False

    def test_rebuild_with_nothing_new_leaves_the_clusters_file_alone(
        self, data_dir, monkeypatch
    ):
        monkeypatch.setattr("lucide_data.build_clusters.name_clusters", _name_all)
        assert _run("cluster", *self._paths(data_dir), "--allow-paid") == 0
        clusters = data_dir / "lucide-icon-clusters.json"
        os.utime(clusters, ns=(0, 0))

        assert _run("build-search", *self._paths(data_dir)) == 0
        assert clusters.stat().st_mtime_ns == 0

    def test_describe_help_matches_its_dry_run_exit_status(self, capsys):
        with pytest.raises(SystemExit):
            _run("describe", "--help")
        help_text = " ".join(capsys.readouterr().out.split())
        assert "exits 0" in help_text
        assert "2 " not in help_text.split("Exit status:")[1]

    def test_verbose_logs_the_traceback(self, data_dir, capsys, caplog):
        args = ("build-search", *self._paths(data_dir))
        assert _run(*args) == 1
        assert "Run with --verbose" in capsys.readouterr().err
        assert "Traceback" not in caplog.text

        assert _run(*args, "--verbose") == 1
        assert "Run with --verbose" not in capsys.readouterr().err
        assert "FileNotFoundError" in caplog.text
        assert "Traceback" in caplog.text


_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


@pytest.mark.skipif(shutil.which("make") is None, reason="needs make")
@pytest.mark.parametrize(
    ("allow_paid", "expected"),
    [(None, False), ("1", True), ("0", None), ("false", None), ("yes", None)],
)
def test_makefile_passes_allow_paid_only_for_1(allow_paid, expected):
    """ALLOW_PAID=1 alone turns paid calls on; other values are rejected."""
    env = {k: v for k, v in os.environ.items() if k not in {"ALLOW_PAID", "MAKEFLAGS"}}
    argv = ["make", "-n", "describe", "recluster", "DEFAULT_LUCIDE_TAG=0.0.0"]
    if allow_paid is not None:
        argv.append(f"ALLOW_PAID={allow_paid}")
    result = subprocess.run(
        argv, cwd=_REPO_ROOT, env=env, capture_output=True, text=True, check=False
    )
    if expected is None:
        assert result.returncode != 0
        assert "ALLOW_PAID must be 1 or unset" in result.stderr
        assert "lucide_data" not in result.stdout
    else:
        assert result.returncode == 0, result.stderr
        commands = [
            line for line in result.stdout.splitlines() if "lucide_data" in line
        ]
        assert len(commands) == 2
        assert all(("--allow-paid" in c) is expected for c in commands)
