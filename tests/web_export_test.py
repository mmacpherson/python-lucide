import contextlib
import importlib.metadata
import importlib.util
import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from lucide.config import EMBEDDING_MODELS

SCRIPT = Path(__file__).parent.parent / "web" / "scripts" / "export-data.py"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("export_data", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_db(path, statements):
    path.unlink(missing_ok=True)
    with contextlib.closing(sqlite3.connect(path)) as conn, conn:
        for sql, rows in statements:
            if rows is None:
                conn.execute(sql)
            else:
                conn.executemany(sql, rows)


def write_icons_db(path, names, version="1.0.0"):
    write_db(
        path,
        [
            ("CREATE TABLE icons (name TEXT, svg TEXT)", None),
            ("INSERT INTO icons VALUES (?, '<svg/>')", [(n,) for n in names]),
            ("CREATE TABLE icon_tags (name TEXT, tag TEXT)", None),
            ("CREATE TABLE icon_categories (name TEXT, category TEXT)", None),
            ("CREATE TABLE metadata (key TEXT, value TEXT)", None),
            ("INSERT INTO metadata VALUES ('version', ?)", [(version,)]),
        ],
    )


def vector(name, dim):
    return np.full(dim, len(name), dtype=np.float32).tobytes()


def write_search_db(path, themes, version="1.0.0"):
    """Build a released search DB; a theme of None leaves the icon as noise."""
    write_db(
        path,
        [
            ("CREATE TABLE icon_descriptions (name TEXT, description TEXT)", None),
            (
                "INSERT INTO icon_descriptions VALUES (?, 'words')",
                [(n,) for n in themes],
            ),
            ("CREATE TABLE icon_embeddings (name TEXT, embedding, model TEXT)", None),
            (
                "INSERT INTO icon_embeddings VALUES (?, ?, ?)",
                [
                    (n, vector(n, cfg.dim), cfg.id)
                    for n in themes
                    for cfg in EMBEDDING_MODELS.values()
                ],
            ),
            ("CREATE TABLE icon_clusters (name TEXT, theme TEXT)", None),
            (
                "INSERT INTO icon_clusters VALUES (?, ?)",
                [(n, t) for n, t in themes.items() if t is not None],
            ),
            ("CREATE TABLE metadata (key TEXT, value TEXT)", None),
            ("INSERT INTO metadata VALUES ('version', ?)", [(version,)]),
        ],
    )


def write_clusters(path, themes, coords):
    clusters = {}
    ids = {None: "-1"}
    for name, theme in themes.items():
        cid = ids.setdefault(theme, str(len(ids)))
        entry = clusters.setdefault(cid, {"theme": theme or "Noise", "icons": []})
        entry["icons"].append(name)
    path.write_text(json.dumps({"clusters": clusters, "coords": coords}))


RELEASED = {"ant": "Animals", "bee": "Animals", "cog": None}
COORDS = {"ant": [0.0, 0.0], "bee": [1.0, 2.0], "cog": [2.0, 4.0]}


@pytest.fixture
def snapshot(script, tmp_path, monkeypatch):
    """A coherent set of export inputs that individual tests then skew."""
    paths = {
        "ICONS_DB": tmp_path / "icons.db",
        "SEARCH_DB": tmp_path / "search.db",
        "CLUSTERS_JSON": tmp_path / "clusters.json",
        "OUTPUT_DIR": tmp_path / "out",
    }
    for attribute, path in paths.items():
        monkeypatch.setattr(script, attribute, path)
    write_icons_db(paths["ICONS_DB"], RELEASED)
    write_search_db(paths["SEARCH_DB"], RELEASED)
    write_clusters(paths["CLUSTERS_JSON"], RELEASED, COORDS)
    return paths


def read_output(snapshot, name):
    return json.loads((snapshot["OUTPUT_DIR"] / name).read_text())


def test_export_keeps_names_coords_and_vectors_aligned(script, snapshot):
    script.main()

    icons = read_output(snapshot, "icons.json")["icons"]
    names = [icon["name"] for icon in icons]
    assert names == sorted(RELEASED)
    assert [icon["cluster"] for icon in icons] == ["Animals", "Animals", ""]
    assert list(read_output(snapshot, "umap-coords.json")) == names
    for cfg in EMBEDDING_MODELS.values():
        if not cfg.web_model:
            continue
        raw = (snapshot["OUTPUT_DIR"] / f"embeddings-{cfg.id}.bin").read_bytes()
        assert len(raw) == len(names) * cfg.dim * 4


def test_export_labels_the_data_with_the_deployed_release(script, snapshot):
    # The deploy runs main's code, whose installed version may be unreleased.
    script.main(["--package-version", "0.0.7"])
    assert read_output(snapshot, "icons.json")["packageVersion"] == "0.0.7"


def test_local_export_labels_the_data_with_the_installed_version(script, snapshot):
    script.main()
    installed = importlib.metadata.version("python-lucide")
    assert read_output(snapshot, "icons.json")["packageVersion"] == installed


def test_export_rejects_an_empty_release_version(script, snapshot):
    with pytest.raises(SystemExit):
        script.main(["--package-version", ""])
    assert not list(snapshot["OUTPUT_DIR"].glob("*"))


def test_export_ignores_coords_of_icons_the_release_lacks(script, snapshot):
    # Placing new icons into a fixed layout leaves released ones untouched.
    write_clusters(
        snapshot["CLUSTERS_JSON"],
        RELEASED | {"new": "Animals"},
        COORDS | {"new": [100.0, 100.0]},
    )
    script.main()
    coords = read_output(snapshot, "umap-coords.json")
    assert list(coords) == sorted(RELEASED)
    assert coords["cog"] == [1.0, 1.0]


@pytest.mark.parametrize(
    ("themes", "coords", "message"),
    [
        (RELEASED | {"ant": "Insects", "bee": "Insects"}, COORDS, "theme"),
        (RELEASED | {"cog": "Animals"}, COORDS, "theme"),
        (RELEASED, {"ant": [0.0, 0.0]}, "coordinates"),
    ],
)
def test_export_rejects_a_layout_from_another_snapshot(
    script, snapshot, themes, coords, message
):
    write_clusters(snapshot["CLUSTERS_JSON"], themes, coords)
    with pytest.raises(SystemExit, match=message):
        script.main()
    assert not list(snapshot["OUTPUT_DIR"].glob("*"))


def test_export_rejects_icons_from_another_lucide_version(script, snapshot):
    write_icons_db(snapshot["ICONS_DB"], [*RELEASED, "new"], version="2.0.0")
    with pytest.raises(SystemExit, match=r"2\.0\.0"):
        script.main()
    assert not list(snapshot["OUTPUT_DIR"].glob("*"))
