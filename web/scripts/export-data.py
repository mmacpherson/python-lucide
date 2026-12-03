"""Export icon data from SQLite databases to JSON/binary for the web SPA.

Reads from:
  - lucide-icons.db (SVGs, resolved tags and categories)
  - lucide-search.db (descriptions, clusters, embeddings)
  - lucide-icon-clusters.json (map coordinates)

All three must come from one snapshot. The deploy pairs the released search DB
with the data files of the same release, not with whatever main holds; the
export refuses a mix. It also names that release with --package-version,
because the installed package is main's and may carry an unreleased version.
Local runs omit the flag and get the installed version.

Writes:
  - public/data/icons.json
  - public/data/umap-coords.json
  - public/data/embeddings-{model}.bin (one per embedding model)

The embedding matrices are the exact vectors candle-embed produced at build
time — the browser only embeds the query, so Python and web search score
against identical document vectors.
"""

import argparse
import contextlib
import importlib.metadata
import json
import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from lucide.config import DEFAULT_SEARCH_MODEL_ID, EMBEDDING_MODELS
from lucide.db import read_icon_metadata

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = REPO_ROOT / "src" / "lucide" / "data"
ICONS_DB = DATA_DIR / "lucide-icons.db"
SEARCH_DB = DATA_DIR / "lucide-search.db"
CLUSTERS_JSON = DATA_DIR / "lucide-icon-clusters.json"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "public" / "data"


def _web_models() -> list:
    """Registry entries usable in the browser (server-only models excluded)."""
    return [cfg for cfg in EMBEDDING_MODELS.values() if cfg.web_model]


def _model_manifest() -> list[dict]:
    """Build the web manifest model list from the shared registry."""
    return [
        {
            "id": cfg.id,
            "dim": cfg.dim,
            "file": f"embeddings-{cfg.id}.bin",
            "hfModel": cfg.web_model,
            "pooling": cfg.pooling,
            "dtype": cfg.web_dtype,
            "queryPrefix": cfg.query_prefix,
            "label": cfg.label,
            "default": cfg.id == DEFAULT_SEARCH_MODEL_ID,
            # The model whose embeddings produced the UMAP layout and
            # clusters; Explore must use the same space for neighbor lines
            "clusterSource": cfg.id == DEFAULT_SEARCH_MODEL_ID,
        }
        for cfg in _web_models()
    ]


def _export_names() -> list[str]:
    """Icon names included in the export, in manifest order.

    The embedding matrices are indexed positionally against icons.json, so
    every exporter must use this exact list.
    """
    icons_conn = sqlite3.connect(f"file:{ICONS_DB}?mode=ro", uri=True)
    svgs = {r[0] for r in icons_conn.execute("SELECT name FROM icons")}
    icons_conn.close()

    search_conn = sqlite3.connect(f"file:{SEARCH_DB}?mode=ro", uri=True)
    described = {
        r[0] for r in search_conn.execute("SELECT name FROM icon_descriptions")
    }
    search_conn.close()

    return sorted(svgs & described)


def export_icons(names: list[str], package_version: str) -> None:
    """Export icon metadata and SVGs to icons.json."""
    icons_conn = sqlite3.connect(f"file:{ICONS_DB}?mode=ro", uri=True)
    search_conn = sqlite3.connect(f"file:{SEARCH_DB}?mode=ro", uri=True)

    version_row = icons_conn.execute(
        "SELECT value FROM metadata WHERE key = 'version'"
    ).fetchone()
    version = version_row[0] if version_row else "unknown"

    svgs = dict(icons_conn.execute("SELECT name, svg FROM icons").fetchall())
    icons_conn.close()
    metadata = read_icon_metadata(ICONS_DB)

    descriptions: dict[str, str] = {}
    for name, desc in search_conn.execute(
        "SELECT name, description FROM icon_descriptions"
    ):
        descriptions[name] = desc

    cluster_themes: dict[str, str] = {}
    for name, theme in search_conn.execute("SELECT name, theme FROM icon_clusters"):
        cluster_themes[name] = theme

    search_conn.close()

    icons = []
    for name in names:
        icons.append(
            {
                "name": name,
                "svg": svgs[name],
                "description": descriptions[name],
                "tags": metadata[name]["tags"],
                "categories": metadata[name]["categories"],
                "cluster": cluster_themes.get(name, ""),
            }
        )

    output = {
        "version": version,
        "packageVersion": package_version,
        "models": _model_manifest(),
        "icons": icons,
    }

    out_path = OUTPUT_DIR / "icons.json"
    out_path.write_text(json.dumps(output, ensure_ascii=False, separators=(",", ":")))
    size_mb = out_path.stat().st_size / 1024 / 1024
    print(f"Wrote {len(icons)} icons to {out_path} ({size_mb:.1f} MB)", file=sys.stderr)


def export_embeddings(names: list[str]) -> None:
    """Export per-model embedding matrices as raw float32 binaries.

    Rows follow *names* order; vectors are L2-normalized so the web app can
    score with a plain dot product.
    """
    conn = sqlite3.connect(f"file:{SEARCH_DB}?mode=ro", uri=True)
    for cfg in _web_models():
        model_id = cfg.id
        rows = dict(
            conn.execute(
                "SELECT name, embedding FROM icon_embeddings WHERE model = ?",
                (model_id,),
            )
        )
        missing = [n for n in names if n not in rows]
        if missing:
            conn.close()
            raise SystemExit(
                f"Search DB has no {model_id!r} embeddings for {len(missing)} "
                f"icons (e.g. {missing[:5]}); rebuild with 'make build-search'"
            )

        matrix = np.stack(
            [np.frombuffer(rows[n], dtype=np.float32) for n in names]
        ).astype(np.float32)
        if matrix.shape[1] != cfg.dim:
            conn.close()
            raise SystemExit(
                f"{model_id!r} embeddings are {matrix.shape[1]}d, expected "
                f"{cfg.dim}d; rebuild with 'make build-search'"
            )

        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1
        matrix = (matrix / norms).astype(np.float32)

        out_path = OUTPUT_DIR / f"embeddings-{model_id}.bin"
        out_path.write_bytes(matrix.tobytes())
        size_mb = out_path.stat().st_size / 1024 / 1024
        print(
            f"Wrote {matrix.shape[0]}x{matrix.shape[1]} {model_id} embeddings "
            f"to {out_path} ({size_mb:.1f} MB)",
            file=sys.stderr,
        )
    conn.close()


def _installed_version() -> str:
    try:
        return importlib.metadata.version("python-lucide")
    except importlib.metadata.PackageNotFoundError:
        return ""


def _read_version(db_path: Path) -> str:
    with contextlib.closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as c:
        row = c.execute("SELECT value FROM metadata WHERE key = 'version'").fetchone()
    return row[0] if row else "unknown"


def _check_versions() -> None:
    icons, search = _read_version(ICONS_DB), _read_version(SEARCH_DB)
    if icons != search:
        raise SystemExit(
            f"Icons DB is Lucide {icons} but search DB is Lucide {search}; "
            "export both from the same release, or rebuild with 'make build-search'"
        )


def _load_coords(names: list[str]) -> np.ndarray:
    """Map coordinates for *names*, verified to belong to the search DB's layout.

    The search DB carries themes but no coordinates, so matching themes are the
    evidence that the clusters file describes the same layout. Extra icons in
    the file are fine: placing new icons does not move released ones.
    """
    layout = json.loads(CLUSTERS_JSON.read_text())
    coords = layout.get("coords", {})
    file_themes = {
        name: cluster.get("theme", f"Cluster {cid}")
        for cid, cluster in layout["clusters"].items()
        if cid != "-1"
        for name in cluster["icons"]
    }
    with contextlib.closing(
        sqlite3.connect(f"file:{SEARCH_DB}?mode=ro", uri=True)
    ) as conn:
        db_themes = dict(conn.execute("SELECT name, theme FROM icon_clusters"))

    for problem, bad in (
        ("have no map coordinates", [n for n in names if n not in coords]),
        (
            "have a different theme than in the search DB",
            [n for n in names if file_themes.get(n) != db_themes.get(n)],
        ),
    ):
        if bad:
            raise SystemExit(
                f"{len(bad)} icons in {CLUSTERS_JSON.name} {problem} "
                f"(e.g. {bad[:5]}); export both from the same release, "
                "or rebuild locally with 'make build-search'"
            )
    return np.array([coords[n] for n in names], dtype=np.float64)


def export_umap_coords(names: list[str], coords_array: np.ndarray) -> None:
    """Export the 2D map as coords normalized to the 0..1 range."""
    mins = coords_array.min(axis=0)
    ranges = coords_array.max(axis=0) - mins
    ranges[ranges == 0] = 1
    normalized = (coords_array - mins) / ranges

    coords = {
        names[i]: [round(float(normalized[i, 0]), 5), round(float(normalized[i, 1]), 5)]
        for i in range(len(names))
    }

    out_path = OUTPUT_DIR / "umap-coords.json"
    out_path.write_text(json.dumps(coords, separators=(",", ":")))
    size_kb = out_path.stat().st_size / 1024
    print(
        f"Wrote {len(coords)} UMAP coords to {out_path} ({size_kb:.1f} KB)",
        file=sys.stderr,
    )


def main(argv: Sequence[str] = ()) -> None:
    """Export all web app data files.

    Args:
        argv: Command-line arguments, without the program name.
    """
    parser = argparse.ArgumentParser(description="Export the web app's data files.")
    parser.add_argument(
        "--package-version",
        help="release the data comes from (default: the installed version)",
    )
    package_version = parser.parse_args(argv).package_version
    if package_version is None:
        package_version = _installed_version()
    elif not package_version.strip():
        parser.error("--package-version must not be empty")

    _check_versions()
    names = _export_names()
    coords = _load_coords(names)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    export_icons(names, package_version)
    export_embeddings(names)
    export_umap_coords(names, coords)


if __name__ == "__main__":
    main(sys.argv[1:])
