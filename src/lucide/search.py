"""Semantic search for Lucide icons.

Provides embedding-based search so users can find icons by natural language
queries like "payment", "hard work", or "bird". Search data is downloaded
on first use and cached locally.

Requires the ``search`` extra: ``pip install 'python-lucide[search]'``
"""

import importlib.metadata
import logging
import os
import pathlib
import shutil
import sqlite3
import tempfile
import time
import urllib.request
from typing import Any, NamedTuple

from .config import (
    DEFAULT_LUCIDE_TAG,
    DEFAULT_SEARCH_MODEL_ID,
    EMBEDDING_MODELS,
    SEARCH_DB_CACHE_RETENTION_DAYS,
    SEARCH_DB_SCHEMA_VERSION,
    SEARCH_DB_URL_TEMPLATE,
)
from .db import get_db_connection, sqlite_ro_uri

SEARCH_DB_DOWNLOAD_TIMEOUT = 60.0

PathArg = str | os.PathLike[str]

logger = logging.getLogger(__name__)


class SearchNotAvailableError(Exception):
    """Raised when search is attempted but search data is not available."""


class SearchResult(NamedTuple):
    """A single icon search result."""

    name: str
    score: float
    description: str


# ---------------------------------------------------------------------------
# Dependency check
# ---------------------------------------------------------------------------


def _check_search_deps() -> None:
    """Raise a clear error if the search extra is not installed."""
    try:
        import candle_embed  # noqa: F401, PLC0415
    except ImportError:
        raise ImportError(
            "Semantic search requires the 'search' extra. "
            "Install with: pip install 'python-lucide[search]'"
        ) from None


# ---------------------------------------------------------------------------
# Search DB resolution and download
# ---------------------------------------------------------------------------


def _get_icons_version() -> str:
    """Read the Lucide icon-set version from the main database metadata."""
    with get_db_connection() as conn:
        if conn is None:
            return DEFAULT_LUCIDE_TAG
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT value FROM metadata WHERE key = 'version'")
            row = cursor.fetchone()
            return row[0] if row else DEFAULT_LUCIDE_TAG
        except sqlite3.Error:
            return DEFAULT_LUCIDE_TAG


def _get_cache_dir() -> pathlib.Path:
    """Return (and create) the local cache directory for search data."""
    cache_dir = pathlib.Path.home() / ".cache" / "python-lucide"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def _read_schema_version(path: pathlib.Path) -> int:
    """Read the schema version a search DB declares about itself.

    Returns 1 for pre-versioning databases (the key was introduced with
    schema 2) and 0 for files that cannot be read as a search DB at all.
    """
    try:
        conn = sqlite3.connect(sqlite_ro_uri(path), uri=True)
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT value FROM metadata WHERE key = 'schema_version'")
            row = cursor.fetchone()
            return int(row[0]) if row else 1
        finally:
            conn.close()
    except (sqlite3.Error, ValueError):
        return 0


def _download_search_db(url: str, dest: pathlib.Path) -> None:
    """Download, validate, and atomically move a search database into place."""
    with tempfile.NamedTemporaryFile(
        dir=dest.parent,
        prefix=f".{dest.name}.",
        suffix=".tmp",
        delete=False,
    ) as tmp:
        tmp_path = pathlib.Path(tmp.name)
    try:
        try:
            with (
                urllib.request.urlopen(url, timeout=SEARCH_DB_DOWNLOAD_TIMEOUT) as resp,
                open(tmp_path, "wb") as out,
            ):
                shutil.copyfileobj(resp, out)
        except Exception as e:
            raise SearchNotAvailableError(
                f"Failed to download search database: {e}\n"
                f"URL: {url}\n"
                "Check your connection and try again, or point"
                " LUCIDE_SEARCH_DB_PATH at a downloaded copy of that file."
            ) from e

        downloaded_schema = _read_schema_version(tmp_path)
        if downloaded_schema != SEARCH_DB_SCHEMA_VERSION:
            raise SearchNotAvailableError(
                f"Downloaded search database has schema {downloaded_schema}, "
                f"but this version of python-lucide requires "
                f"{SEARCH_DB_SCHEMA_VERSION}. The published search data may "
                "not match this package version yet.\n"
                "Upgrade python-lucide (pip install -U 'python-lucide[search]'),"
                " or try again after the next release."
            )
        tmp_path.replace(dest)
    finally:
        tmp_path.unlink(missing_ok=True)


def _validate_explicit_search_db(
    path: pathlib.Path, source: str | None = None
) -> pathlib.Path:
    """Check a caller-chosen search DB instead of silently looking elsewhere.

    Falling through to the cache or a download when an explicit path is
    wrong would search data the caller never asked for.
    """
    label = f"Search database {path}" + (f" (from {source})" if source else "")
    if not path.is_file():
        raise SearchNotAvailableError(f"{label} not found")
    schema = _read_schema_version(path)
    if schema != SEARCH_DB_SCHEMA_VERSION:
        raise SearchNotAvailableError(
            f"{label} has schema {schema}, but "
            f"this version of python-lucide requires {SEARCH_DB_SCHEMA_VERSION}. "
            "Use a search database published for this version, or unset the"
            " path to download the matching one."
        )
    return path


def _get_package_version() -> str | None:
    """The installed python-lucide version, or None when not installed."""
    try:
        return importlib.metadata.version("python-lucide")
    except importlib.metadata.PackageNotFoundError:
        return None


def _cached_search_db_path(package_version: str) -> pathlib.Path:
    return _get_cache_dir() / f"lucide-search-{package_version}.db"


def _prune_cached_search_dbs(keep: pathlib.Path) -> None:
    """Delete cached search DBs for other versions that have aged out."""
    cutoff = time.time() - SEARCH_DB_CACHE_RETENTION_DAYS * 86400
    for path in keep.parent.glob("lucide-search-*.db"):
        if path == keep:
            continue
        # Another process may prune the same cache concurrently
        try:
            aged_out = path.stat().st_mtime < cutoff
        except FileNotFoundError:
            continue
        if aged_out:
            path.unlink(missing_ok=True)


def _resolve_search_db(
    db_path: PathArg | None = None, *, allow_download: bool = False
) -> pathlib.Path | None:
    """Locate the search database file.

    Resolution order:
        1. *db_path*, when given
        2. ``LUCIDE_SEARCH_DB_PATH`` environment variable
        3. Cached file in ``~/.cache/python-lucide/``
        4. Download from GitHub release (only when *allow_download* is True)

    An explicit path (1 or 2) must exist and carry this package's schema;
    it never falls through to the cache or a download. A cached file whose
    self-declared schema doesn't match (e.g. corrupted) is deleted and
    re-downloaded. The cache and the download are keyed by the installed
    python-lucide version, so an upgrade always gets the data built for it.

    Args:
        db_path: Explicit search database to use.
        allow_download: If True, download the search DB when no local copy
            exists.

    Returns:
        Path to the search database, or None if unavailable.

    Raises:
        SearchNotAvailableError: If an explicit path is missing or has the
            wrong schema, or *allow_download* is True but the download fails
            or yields a DB with an incompatible schema.
    """
    if db_path is not None:
        return _validate_explicit_search_db(pathlib.Path(db_path))
    env_path = os.environ.get("LUCIDE_SEARCH_DB_PATH")
    if env_path:
        return _validate_explicit_search_db(
            pathlib.Path(env_path), "LUCIDE_SEARCH_DB_PATH"
        )

    package_version = _get_package_version()
    if package_version is None:
        if allow_download:
            raise SearchNotAvailableError(
                "python-lucide is not installed as a package, so there is no "
                "published search database to download for it. Set "
                "LUCIDE_SEARCH_DB_PATH to a search database, or install "
                "python-lucide[search]."
            )
        return None

    cached = _cached_search_db_path(package_version)
    if cached.exists():
        if _read_schema_version(cached) == SEARCH_DB_SCHEMA_VERSION:
            return cached
        cached.unlink()

    if allow_download:
        url = SEARCH_DB_URL_TEMPLATE.format(
            version=_get_icons_version(), package=package_version
        )
        logger.info("Downloading search database from %s", url)
        _download_search_db(url, cached)
        _prune_cached_search_dbs(keep=cached)
        return cached

    return None


# ---------------------------------------------------------------------------
# In-memory search index (module-level cache)
# ---------------------------------------------------------------------------

_embedder_instances: dict[str, Any] = {}
# Keyed by (model, resolved DB path, mtime) so a different or replaced DB
# file is never answered from a stale index
_search_indexes: dict[tuple[str, str, int], dict[str, Any]] = {}


def _resolve_model(model: str) -> str:
    """Validate a model id against the registry."""
    if model not in EMBEDDING_MODELS:
        raise ValueError(
            f"Unknown embedding model {model!r}. "
            f"Available: {', '.join(sorted(EMBEDDING_MODELS))}"
        )
    return model


def _get_embedder(model: str) -> Any:
    """Return a cached candle-embed TextEmbedding instance for *model*."""
    if model not in _embedder_instances:
        _check_search_deps()
        from candle_embed import TextEmbedding  # noqa: PLC0415

        cfg = EMBEDDING_MODELS[model]
        _embedder_instances[model] = TextEmbedding(
            model_name=cfg.python_model,
            pooling=cfg.pooling,
        )
    return _embedder_instances[model]


def _embed_query(model: str, query: str) -> Any:
    """Embed a query with the model's query prefix applied."""
    import numpy as np  # noqa: PLC0415

    prefixed = f"{EMBEDDING_MODELS[model].query_prefix}{query}"
    embedder = _get_embedder(model)
    return np.array(next(iter(embedder.embed([prefixed]))), dtype=np.float32)


def _load_search_index(model: str, db_path: PathArg | None = None) -> dict[str, Any]:
    """Load and cache the search index for one embedding model.

    The index contains pre-normalized embedding vectors for fast cosine
    similarity via a single matrix-vector dot product.
    """
    import numpy as np  # noqa: PLC0415

    resolved = _resolve_search_db(db_path, allow_download=True)
    if resolved is None:
        raise SearchNotAvailableError(
            "Search database not found and could not be downloaded."
            " Try again, or set LUCIDE_SEARCH_DB_PATH to a local copy."
        )
    key = (model, str(resolved.resolve()), resolved.stat().st_mtime_ns)
    cached_index = _search_indexes.get(key)
    if cached_index is not None:
        return cached_index

    conn = sqlite3.connect(sqlite_ro_uri(resolved), uri=True)
    try:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT e.name, e.embedding, d.description "
            "FROM icon_embeddings e "
            "JOIN icon_descriptions d ON e.name = d.name "
            "WHERE e.model = ? "
            "ORDER BY e.name",
            (model,),
        )
        rows = cursor.fetchall()
    finally:
        conn.close()

    if not rows:
        raise SearchNotAvailableError(
            f"Search database contains no embeddings for model {model!r}"
        )

    names = [row[0] for row in rows]
    descriptions = {row[0]: row[2] for row in rows}
    matrix = np.stack([np.frombuffer(row[1], dtype=np.float32) for row in rows])

    # Pre-normalize so cosine similarity is a plain dot product
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    matrix = (matrix / norms).astype(np.float32)

    _search_indexes[key] = {
        "names": names,
        "matrix": matrix,
        "descriptions": descriptions,
    }
    return _search_indexes[key]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def search_icons(
    query: str,
    limit: int = 10,
    threshold: float = 0.0,
    model: str = DEFAULT_SEARCH_MODEL_ID,
    db_path: PathArg | None = None,
) -> list[SearchResult]:
    """Search for icons by natural language query.

    On the first call the search database is downloaded and cached in
    ``~/.cache/python-lucide/``.  The embedding model's weights are also
    downloaded once by *candle-embed* (about 133 MB for ``bge-small``,
    471 MB for ``multilingual``).

    Args:
        query: Natural language search query (e.g. "payment", "hard work").
        limit: Maximum number of results to return.
        threshold: Minimum cosine-similarity score (0.0-1.0) to include.
        model: Embedding model id from ``EMBEDDING_MODELS``.
        db_path: Search database to use instead of ``LUCIDE_SEARCH_DB_PATH``
            or the downloaded cache.

    Returns:
        Results ordered by descending similarity score.

    Raises:
        ImportError: If the ``search`` extra is not installed.
        ValueError: If *model* is not a known embedding model id.
        SearchNotAvailableError: If search data cannot be loaded, or an
            explicit *db_path* / ``LUCIDE_SEARCH_DB_PATH`` is missing or has
            the wrong schema.
    """
    _check_search_deps()
    import numpy as np  # noqa: PLC0415

    model = _resolve_model(model)
    index = _load_search_index(model, db_path)

    query_vec = _embed_query(model, query)
    norm = np.linalg.norm(query_vec)
    if norm > 0:
        query_vec /= norm

    scores = index["matrix"] @ query_vec

    results = [
        SearchResult(
            name=index["names"][i],
            score=float(scores[i]),
            description=index["descriptions"][index["names"][i]],
        )
        for i in range(len(index["names"]))
        if scores[i] >= threshold
    ]
    results.sort(key=lambda r: r.score, reverse=True)
    return results[:limit]


def get_icon_description(icon_name: str, db_path: PathArg | None = None) -> str | None:
    """Get the VLM-generated text description for an icon.

    Does not trigger a download — returns None if the search database is
    not cached locally.

    Args:
        icon_name: The icon name (e.g. "heart", "credit-card").
        db_path: Search database to use instead of ``LUCIDE_SEARCH_DB_PATH``
            or the downloaded cache.

    Returns:
        The description string, or None if not available.

    Raises:
        SearchNotAvailableError: If an explicit *db_path* or
            ``LUCIDE_SEARCH_DB_PATH`` is missing or has the wrong schema.
    """
    resolved = _resolve_search_db(db_path, allow_download=False)
    if resolved is None:
        return None

    try:
        conn = sqlite3.connect(sqlite_ro_uri(resolved), uri=True)
        try:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT description FROM icon_descriptions WHERE name = ?",
                (icon_name,),
            )
            row = cursor.fetchone()
            return row[0] if row else None
        finally:
            conn.close()
    except sqlite3.Error:
        return None


def search_available(db_path: PathArg | None = None) -> bool:
    """Check whether search data is available locally (without downloading).

    Args:
        db_path: Search database to check instead of ``LUCIDE_SEARCH_DB_PATH``
            or the downloaded cache.

    Returns:
        True if the search database exists, has this package's schema, and
        contains embeddings.
    """
    try:
        resolved = _resolve_search_db(db_path, allow_download=False)
    except SearchNotAvailableError:
        return False
    if resolved is None:
        return False

    try:
        conn = sqlite3.connect(sqlite_ro_uri(resolved), uri=True)
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM icon_embeddings")
            count: int = cursor.fetchone()[0]
            return count > 0
        finally:
            conn.close()
    except sqlite3.Error:
        return False
