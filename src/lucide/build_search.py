"""Build-time pipeline for generating icon search data.

Used by the ``lucide-db`` CLI and CI to produce descriptions (via a VLM) and
embeddings (via candle-embed) for semantic icon search.  Not imported at runtime
by library consumers.

Pipeline:
    1. ``generate_descriptions()`` — call VLM, write JSONL
    2. ``build_search_db()`` — read JSONL, compute embeddings, write SQLite

The JSONL file is the durable source of truth for descriptions.  The SQLite
search DB is a derived artifact rebuilt from it.

Requires build-time dependencies: ``cairosvg``, ``candle-embed``, and a
``GEMINI_API_KEY`` for VLM description generation.
"""

import base64
import concurrent.futures
import hashlib
import json
import logging
import os
import pathlib
import random
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from http import HTTPStatus
from typing import TypedDict

from .config import (
    DEFAULT_VLM_MODEL,
    EMBEDDING_MODELS,
    SEARCH_DB_SCHEMA_VERSION,
)
from .db import sqlite_ro_uri

logger = logging.getLogger(__name__)


class DescriptionsIncompleteError(RuntimeError):
    """Raised when ``generate_descriptions`` leaves icons undescribed."""

    def __init__(self, message: str, *, generated: int, missing: list[str]) -> None:
        """Record what the run produced alongside the message.

        Args:
            message: Human-readable summary.
            generated: Descriptions generated and saved by this run.
            missing: Icons still without a current description.
        """
        super().__init__(message)
        self.generated = generated
        self.missing = missing


class IconMetadata(TypedDict):
    """Resolved Lucide tags and categories for one icon."""

    tags: list[str]
    categories: list[str]


class DescriptionRecord(TypedDict):
    """Schema for one line of the descriptions JSONL file.

    ``tags`` and ``categories`` record what the VLM prompt was given, for
    staleness checks; consumers read current metadata from the icons DB.
    """

    name: str
    description: str
    model: str
    prompt_template_hash: str
    lucide_version: str
    tags: list[str]
    categories: list[str]
    timestamp: str


GEMINI_API_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)

# Retry policy for Gemini calls. With 20 concurrent workers, rate limiting
# (429) is expected, and 5xx errors are transient on Google's side.
_GEMINI_MAX_ATTEMPTS = 6
_GEMINI_BACKOFF_BASE_SECONDS = 2.0
_GEMINI_BACKOFF_MAX_SECONDS = 60.0

VLM_PROMPT_TEMPLATE = """\
This is a 24\u00d724 SVG icon named "{name}" from the Lucide icon library.
{metadata_line}
Describe this icon in 30\u201360 words. Cover:
1. What it visually depicts
2. Concepts, actions, or emotions it represents

Do not mention where the icon might be used in a UI. \
Return ONLY the description text."""

# Default concurrency for Gemini API calls
_DEFAULT_CONCURRENCY = 20

# Short hash of the prompt template for provenance tracking
_PROMPT_TEMPLATE_HASH = hashlib.sha256(VLM_PROMPT_TEMPLATE.encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------
# JSONL helpers
# ---------------------------------------------------------------------------


def load_descriptions_jsonl(
    jsonl_path: pathlib.Path,
) -> dict[str, DescriptionRecord]:
    """Load a descriptions JSONL file into a dict keyed by icon name.

    Args:
        jsonl_path: Path to the JSONL file.

    Returns:
        Dict mapping icon name to the full record.
    """
    records: dict[str, DescriptionRecord] = {}
    with open(jsonl_path) as f:
        for raw_line in f:
            stripped = raw_line.strip()
            if not stripped:
                continue
            record: DescriptionRecord = json.loads(stripped)
            records[record["name"]] = record
    return records


def _append_jsonl(jsonl_path: pathlib.Path, record: DescriptionRecord) -> None:
    """Append a single JSON record to a JSONL file."""
    with open(jsonl_path, "a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Lucide metadata helpers
# ---------------------------------------------------------------------------


def read_icon_metadata(icons_db_path: pathlib.Path) -> dict[str, IconMetadata]:
    """Read every icon's resolved tags and categories from the icons database.

    The icons DB is the single source for this metadata: ``lucide db`` has
    already expanded Lucide's ``$extends:``/``$group:`` markers, which the raw
    JSON sidecars still contain. The DB stores no ordering, so both lists are
    sorted to keep prompts and embedding text deterministic.

    Args:
        icons_db_path: The icons database.

    Returns:
        Map of icon name to its tags and categories (empty lists when the
        icon has none).
    """
    conn = sqlite3.connect(sqlite_ro_uri(icons_db_path), uri=True)
    try:
        metadata: dict[str, IconMetadata] = {
            name: {"tags": [], "categories": []}
            for (name,) in conn.execute("SELECT name FROM icons")
        }
        for name, tag in conn.execute(
            "SELECT name, tag FROM icon_tags ORDER BY name, tag"
        ):
            if name in metadata:
                metadata[name]["tags"].append(tag)
        for name, category in conn.execute(
            "SELECT name, category FROM icon_categories ORDER BY name, category"
        ):
            if name in metadata:
                metadata[name]["categories"].append(category)
    finally:
        conn.close()
    return metadata


def _format_metadata_line(meta: IconMetadata) -> str:
    """Format tags/categories metadata for the VLM prompt."""
    parts = []
    if meta["tags"]:
        parts.append(f"Its existing tags are: {', '.join(meta['tags'])}.")
    if meta["categories"]:
        parts.append(f"Categories: {', '.join(meta['categories'])}.")
    return " ".join(parts)


def is_description_current(record: DescriptionRecord, meta: IconMetadata) -> bool:
    """Whether a description was generated from the current prompt inputs.

    A record goes stale when the prompt template or VLM model changes, or
    when the icon's tags or categories differ from those the prompt saw.
    Tag order is ignored: the DB keeps none, and records written before tags
    came from the DB list them in sidecar order.

    Args:
        record: A descriptions JSONL record.
        meta: The icon's current metadata from the icons DB.

    Returns:
        True if the description can be reused.
    """
    return (
        record.get("prompt_template_hash") == _PROMPT_TEMPLATE_HASH
        and record.get("model") == DEFAULT_VLM_MODEL
        and sorted(record.get("tags", [])) == meta["tags"]
        and sorted(record.get("categories", [])) == meta["categories"]
    )


# ---------------------------------------------------------------------------
# SVG rendering
# ---------------------------------------------------------------------------


def _render_svg_to_png(svg_content: str, size: int = 96) -> bytes:
    """Render an SVG string to a PNG byte-string.

    Renders at 4\u00d7 native size (96px from 24px source) for better VLM
    interpretation.
    """
    try:
        import cairosvg  # noqa: PLC0415
    except ImportError:
        raise ImportError(
            "cairosvg is required to render icons for description generation. "
            "Install dev dependencies with: uv sync --dev"
        ) from None

    result: bytes = cairosvg.svg2png(
        bytestring=svg_content.encode("utf-8"),
        output_width=size,
        output_height=size,
    )
    return result


# ---------------------------------------------------------------------------
# Gemini API
# ---------------------------------------------------------------------------


def _is_retryable(error: Exception) -> bool:
    """Whether a failed Gemini request is worth retrying."""
    if isinstance(error, urllib.error.HTTPError):
        return (
            error.code == HTTPStatus.TOO_MANY_REQUESTS
            or error.code >= HTTPStatus.INTERNAL_SERVER_ERROR
        )
    # Connection resets, DNS hiccups and timeouts; HTTPError is a URLError
    # subclass, so it's handled above.
    return isinstance(error, (urllib.error.URLError, TimeoutError, ConnectionError))


def _retry_delay(error: Exception, attempt: int) -> float:
    """Seconds to wait before retry *attempt* (1-based)."""
    if isinstance(error, urllib.error.HTTPError) and error.headers:
        retry_after = error.headers.get("Retry-After")
        if retry_after and retry_after.isdigit():
            return min(float(retry_after), _GEMINI_BACKOFF_MAX_SECONDS)
    # Full jitter, so 20 workers throttled at once don't retry in lockstep
    ceiling = min(
        _GEMINI_BACKOFF_BASE_SECONDS * 2 ** (attempt - 1), _GEMINI_BACKOFF_MAX_SECONDS
    )
    return random.uniform(0, ceiling)


def _call_gemini(
    prompt: str,
    image_data: bytes,
    api_key: str,
    model: str = DEFAULT_VLM_MODEL,
    *,
    sleep: Callable[[float], None] = time.sleep,
) -> str | None:
    """Send a prompt + image to the Gemini API and return the text response.

    Rate limits (429), server errors (5xx) and network failures are retried
    with exponential backoff up to ``_GEMINI_MAX_ATTEMPTS`` times; other
    errors, and a response with no text, are not.

    Args:
        prompt: Text prompt.
        image_data: PNG bytes sent inline with the prompt.
        api_key: Gemini API key, sent in a header so it stays out of URLs
            that proxies and error messages may log.
        model: Gemini model name.
        sleep: Called with the backoff delay; injectable for tests.

    Returns:
        The response text, or None if the call ultimately failed.
    """
    url = GEMINI_API_URL.format(model=model)
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {
                        "inline_data": {
                            "mime_type": "image/png",
                            "data": base64.b64encode(image_data).decode("ascii"),
                        }
                    },
                ]
            }
        ]
    }
    body = json.dumps(payload).encode("utf-8")

    for attempt in range(1, _GEMINI_MAX_ATTEMPTS + 1):
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                result = json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            if isinstance(e, urllib.error.HTTPError):
                e.close()  # an HTTPError holds the open error response
            if attempt < _GEMINI_MAX_ATTEMPTS and _is_retryable(e):
                delay = _retry_delay(e, attempt)
                logger.info(
                    "Gemini call failed (%s); retry %d/%d in %.1fs",
                    e,
                    attempt,
                    _GEMINI_MAX_ATTEMPTS - 1,
                    delay,
                )
                sleep(delay)
                continue
            logger.warning("Gemini API call failed after %d attempts: %s", attempt, e)
            return None

        candidates = result.get("candidates", [])
        if candidates:
            parts = candidates[0].get("content", {}).get("parts", [])
            if parts:
                text: str = parts[0].get("text", "")
                return text.strip() or None
        return None
    return None


# ---------------------------------------------------------------------------
# Step 1: Generate descriptions → JSONL
# ---------------------------------------------------------------------------


def generate_descriptions(  # noqa: PLR0915
    main_db_path: pathlib.Path,
    jsonl_path: pathlib.Path,
    *,
    api_key: str | None = None,
    incremental: bool = True,
    verbose: bool = False,
) -> int:
    """Generate VLM text descriptions and write them to a JSONL file.

    Reads SVG content and resolved tags/categories from *main_db_path*,
    renders each icon to PNG, and sends it to the Gemini API along with the
    icon name and its metadata.

    Args:
        main_db_path: The icons database (SVGs and metadata).
        jsonl_path: Output JSONL file (appended to, not overwritten).
        api_key: Gemini API key.  Falls back to ``GEMINI_API_KEY`` env var.
        incremental: Skip icons that already have entries in the JSONL.
        verbose: Log progress for every icon (not just every 100).

    Returns:
        Number of descriptions generated.

    Raises:
        ValueError: If no API key is available.
        DescriptionsIncompleteError: If any icon is still without a current
            description; the ones generated are already saved.
    """
    api_key = api_key or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "Gemini API key required. Pass --gemini-api-key or set GEMINI_API_KEY."
        )

    # Read version and icon names from the main DB
    main_conn = sqlite3.connect(sqlite_ro_uri(main_db_path), uri=True)
    try:
        all_names = [
            row[0]
            for row in main_conn.execute(
                "SELECT name FROM icons ORDER BY name"
            ).fetchall()
        ]
        row = main_conn.execute(
            "SELECT value FROM metadata WHERE key = 'version'"
        ).fetchone()
        lucide_version = row[0] if row else "unknown"
    finally:
        main_conn.close()

    metadata = read_icon_metadata(main_db_path)

    # Reuse a description only if it came from the current prompt inputs
    existing: set[str] = set()
    if incremental and jsonl_path.exists():
        prior = load_descriptions_jsonl(jsonl_path)
        existing = {
            name
            for name, rec in prior.items()
            if name in metadata and is_description_current(rec, metadata[name])
        }
        stale = sum(1 for name in prior if name in metadata) - len(existing)
        if stale:
            logger.info(
                "%d descriptions were generated with a stale prompt template,"
                " model, or tags/categories; regenerating",
                stale,
            )

    names = [n for n in all_names if n not in existing]
    if not names:
        logger.info("All icons already have descriptions in %s", jsonl_path)
        return 0

    logger.info("Generating descriptions for %d icons", len(names))

    # Read SVG content from the main DB
    main_conn = sqlite3.connect(sqlite_ro_uri(main_db_path), uri=True)
    svgs: dict[str, str] = {}
    try:
        for name in names:
            row = main_conn.execute(
                "SELECT svg FROM icons WHERE name = ?", (name,)
            ).fetchone()
            if row:
                svgs[name] = row[0]
    finally:
        main_conn.close()

    generated = 0
    failed: list[str] = []
    write_lock = threading.Lock()

    def _process_icon(name: str) -> bool:
        svg_content = svgs.get(name)
        if not svg_content:
            logger.warning("No SVG found for icon: %s", name)
            return False

        png_data = _render_svg_to_png(svg_content)
        meta = metadata[name]
        prompt = VLM_PROMPT_TEMPLATE.format(
            name=name, metadata_line=_format_metadata_line(meta)
        )

        description = _call_gemini(prompt, png_data, api_key)
        if not description:
            logger.warning("No description returned for icon: %s", name)
            return False

        record: DescriptionRecord = {
            "name": name,
            "description": description,
            "model": DEFAULT_VLM_MODEL,
            "prompt_template_hash": _PROMPT_TEMPLATE_HASH,
            "lucide_version": lucide_version,
            "tags": meta["tags"],
            "categories": meta["categories"],
            "timestamp": datetime.now(tz=UTC).isoformat(),
        }
        with write_lock:
            _append_jsonl(jsonl_path, record)
        return True

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=_DEFAULT_CONCURRENCY
    ) as pool:
        futures = {pool.submit(_process_icon, name): name for name in names}
        for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
            if future.result():
                generated += 1
            else:
                failed.append(futures[future])
            if verbose or i % 100 == 0:
                logger.info(
                    "Progress: %d/%d done (%d described)",
                    i,
                    len(names),
                    generated,
                )

    logger.info("Generated %d descriptions", generated)
    _raise_if_incomplete(failed, generated, len(all_names))
    return generated


def _raise_if_incomplete(failed: list[str], generated: int, total: int) -> None:
    """Fail a describe run that left icons without a description."""
    if not failed:
        return
    preview_limit = 20
    preview = ", ".join(sorted(failed)[:preview_limit])
    if len(failed) > preview_limit:
        preview += ", ..."
    raise DescriptionsIncompleteError(
        f"{len(failed)} of {total} icons have no current description after this"
        f" run ({generated} generated and saved; rerun to retry the rest):"
        f" {preview}",
        generated=generated,
        missing=sorted(failed),
    )


# ---------------------------------------------------------------------------
# Step 2: JSONL → SQLite search DB
# ---------------------------------------------------------------------------


def _ensure_search_tables(conn: sqlite3.Connection) -> None:
    """Create the search DB tables if they don't exist (idempotent)."""
    conn.execute(
        "CREATE TABLE IF NOT EXISTS icon_descriptions ("
        "  name TEXT PRIMARY KEY,"
        "  description TEXT NOT NULL,"
        "  model TEXT NOT NULL"
        ")"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS icon_embeddings ("
        "  name TEXT NOT NULL,"
        "  embedding BLOB NOT NULL,"
        "  model TEXT NOT NULL,"
        "  PRIMARY KEY (name, model)"
        ")"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS metadata ("
        "  key TEXT PRIMARY KEY,"
        "  value TEXT NOT NULL"
        ")"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS icon_clusters ("
        "  name TEXT NOT NULL,"
        "  cluster_id INTEGER NOT NULL,"
        "  theme TEXT NOT NULL"
        ")"
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_cluster_name ON icon_clusters(name)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_cluster_theme ON icon_clusters(theme)")
    conn.commit()


def _write_search_db(  # noqa: PLR0913
    search_db_path: pathlib.Path,
    ordered_names: list[str],
    records: dict[str, DescriptionRecord],
    embeddings: dict[str, dict[str, object]],
    clusters_path: pathlib.Path,
    *,
    version: str | None = None,
    verbose: bool = False,
) -> None:
    """Write descriptions, embeddings, clusters, and metadata to SQLite.

    Args:
        search_db_path: Output SQLite path (recreated from scratch).
        ordered_names: Icon names in insertion order.
        records: Description records keyed by icon name.
        embeddings: Embedding vectors as ``{model_id: {icon_name: vector}}``.
            A model may cover only a subset of icons; absent names are
            simply not inserted for that model.
        clusters_path: JSON file with cluster assignments.
        version: Lucide icon-set version for the metadata table.
        verbose: Verbose logging.
    """
    import numpy as np  # noqa: PLC0415

    search_db_path.parent.mkdir(parents=True, exist_ok=True)
    # Recreate rather than DELETE-and-reuse: the schema itself may have
    # changed since the last build (CREATE IF NOT EXISTS won't migrate it)
    search_db_path.unlink(missing_ok=True)
    conn = sqlite3.connect(search_db_path)
    try:
        _ensure_search_tables(conn)

        for name in ordered_names:
            rec = records[name]
            conn.execute(
                "INSERT INTO icon_descriptions (name, description, model)"
                " VALUES (?, ?, ?)",
                (name, rec["description"], rec["model"]),
            )

        for model_id, vectors_by_name in embeddings.items():
            for name in ordered_names:
                if name not in vectors_by_name:
                    continue
                blob = np.array(vectors_by_name[name], dtype=np.float32).tobytes()
                conn.execute(
                    "INSERT INTO icon_embeddings (name, embedding, model)"
                    " VALUES (?, ?, ?)",
                    (name, blob, model_id),
                )

        # Load clusters
        cluster_data = json.loads(clusters_path.read_text())
        for cid, cluster in cluster_data["clusters"].items():
            theme = cluster.get("theme", f"Cluster {cid}")
            if cid == "-1":
                continue
            for icon_name in cluster["icons"]:
                conn.execute(
                    "INSERT INTO icon_clusters (name, cluster_id, theme)"
                    " VALUES (?, ?, ?)",
                    (icon_name, int(cid), theme),
                )

        # Icons absent from the clusters file entirely (vs. assigned to the
        # noise cluster) mean the clusters predate these icons.
        seen_by_clustering = {
            icon_name
            for cluster in cluster_data["clusters"].values()
            for icon_name in cluster["icons"]
        }
        unclustered = [n for n in ordered_names if n not in seen_by_clustering]
        if unclustered:
            preview_limit = 20
            preview = ", ".join(unclustered[:preview_limit])
            if len(unclustered) > preview_limit:
                preview += ", ..."
            logger.warning(
                "%d icons missing from clusters file %s — regenerate with"
                " 'lucide cluster': %s",
                len(unclustered),
                clusters_path,
                preview,
            )

        # Metadata
        first = records[ordered_names[0]]
        resolved_version = version or first.get("lucide_version", "unknown")
        now = datetime.now(tz=UTC).isoformat()
        model_dims = json.dumps({mid: EMBEDDING_MODELS[mid].dim for mid in embeddings})
        for key, value in [
            ("version", resolved_version),
            ("schema_version", str(SEARCH_DB_SCHEMA_VERSION)),
            ("embedding_models", model_dims),
            ("description_model", DEFAULT_VLM_MODEL),
            ("built_at", now),
        ]:
            conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                (key, value),
            )

        conn.commit()
        conn.execute("VACUUM")
    finally:
        conn.close()

    if verbose:
        size_kb = search_db_path.stat().st_size / 1024
        logger.info("Search DB written: %s (%.0f KB)", search_db_path, size_kb)


def _read_icons_db_info(
    icons_db_path: pathlib.Path,
) -> tuple[set[str], str | None]:
    """Read icon names and version from the icons database."""
    conn = sqlite3.connect(icons_db_path)
    try:
        names = {r[0] for r in conn.execute("SELECT name FROM icons").fetchall()}
        row = conn.execute(
            "SELECT value FROM metadata WHERE key = 'version'"
        ).fetchone()
        return names, row[0] if row else None
    finally:
        conn.close()


def embedding_text(name: str, description: str, meta: IconMetadata) -> str:
    """Compose the document text embedded for one icon.

    Args:
        name: Icon name.
        description: VLM description.
        meta: The icon's tags and categories from the icons DB.

    Returns:
        Name, tags, categories and description joined as sentences.
    """
    parts = [name.replace("-", " ")]
    if meta["tags"]:
        parts.append(f"Tags: {', '.join(meta['tags'])}")
    if meta["categories"]:
        parts.append(f"Categories: {', '.join(meta['categories'])}")
    parts.append(description)
    return ". ".join(parts)


def build_search_db(
    jsonl_path: pathlib.Path,
    search_db_path: pathlib.Path,
    clusters_path: pathlib.Path,
    *,
    icons_db_path: pathlib.Path,
    verbose: bool = False,
) -> None:
    """Build the SQLite search database from descriptions, embeddings, and clusters.

    Reads descriptions from *jsonl_path*, computes one embedding set per
    model in ``EMBEDDING_MODELS`` with candle-embed, loads cluster assignments
    from *clusters_path*, and writes everything to *search_db_path*.  The DB
    is rebuilt from scratch each time.

    Only icons present in *icons_db_path* are included. Their tags and
    categories in the embedding text, and the version metadata, come from
    that database rather than from the JSONL, so a rebuilt icons DB is
    reflected without regenerating descriptions.

    Args:
        jsonl_path: Input JSONL file with VLM descriptions.
        search_db_path: Output SQLite database path.
        clusters_path: JSON file with cluster assignments.
        icons_db_path: Icons database for filtering, metadata and version.
        verbose: Verbose logging.

    Raises:
        ValueError: If no description matches an icon in *icons_db_path*.
    """
    try:
        from candle_embed import TextEmbedding  # noqa: PLC0415
    except ImportError:
        raise ImportError(
            "candle-embed is required to build the search database. "
            "Install with: pip install 'python-lucide[search]'"
        ) from None

    records = load_descriptions_jsonl(jsonl_path)
    if not records:
        raise ValueError(f"No descriptions found in {jsonl_path}")

    _, icons_version = _read_icons_db_info(icons_db_path)
    metadata = read_icon_metadata(icons_db_path)
    skipped = sorted(set(records) - set(metadata))
    if skipped:
        logger.info("Skipping %d stale descriptions: %s", len(skipped), skipped)
    ordered_names = sorted(n for n in records if n in metadata)

    if not ordered_names:
        raise ValueError(
            f"No descriptions in {jsonl_path} match icons in {icons_db_path}"
        )

    logger.info("Building search DB from %d descriptions", len(ordered_names))

    outdated = [
        n for n in ordered_names if not is_description_current(records[n], metadata[n])
    ]
    if outdated:
        logger.warning(
            "%d descriptions were generated from a different prompt, model, or"
            " tags/categories than the icons DB now has; regenerate them with"
            " 'lucide describe'",
            len(outdated),
        )

    base_texts = [
        embedding_text(n, records[n]["description"], metadata[n]) for n in ordered_names
    ]
    embeddings: dict[str, dict[str, object]] = {}
    for model_id, model_cfg in EMBEDDING_MODELS.items():
        texts = [f"{model_cfg.document_prefix}{t}" for t in base_texts]
        embedder = TextEmbedding(
            model_name=model_cfg.python_model,
            pooling=model_cfg.pooling,
        )
        vecs = list(embedder.embed(texts))
        embeddings[model_id] = dict(zip(ordered_names, vecs, strict=True))
        logger.info(
            "Computed %d embeddings with %s", len(texts), model_cfg.python_model
        )

    _write_search_db(
        search_db_path,
        ordered_names,
        records,
        embeddings,
        clusters_path,
        version=icons_version,
        verbose=verbose,
    )


def verify_search_db(search_db_path: pathlib.Path, icons_db_path: pathlib.Path) -> None:
    """Check a built search DB is fit to publish for *icons_db_path*.

    Args:
        search_db_path: The built search database.
        icons_db_path: The icons database it was built against.

    Raises:
        ValueError: Listing every problem found: missing file, wrong schema or
            Lucide version, no descriptions, or a registry model without an
            embedding for every described icon.
    """
    if not search_db_path.is_file():
        raise ValueError(f"Search database not built: {search_db_path}")

    _, icons_version = _read_icons_db_info(icons_db_path)
    problems: list[str] = []
    conn = sqlite3.connect(sqlite_ro_uri(search_db_path), uri=True)
    try:
        meta = dict(conn.execute("SELECT key, value FROM metadata").fetchall())
        if meta.get("schema_version") != str(SEARCH_DB_SCHEMA_VERSION):
            problems.append(
                f"schema_version is {meta.get('schema_version')!r},"
                f" expected {SEARCH_DB_SCHEMA_VERSION}"
            )
        if meta.get("version") != icons_version:
            problems.append(
                f"Lucide version is {meta.get('version')!r},"
                f" icons DB has {icons_version!r}"
            )
        described = conn.execute("SELECT COUNT(*) FROM icon_descriptions").fetchone()[0]
        if described == 0:
            problems.append("no icon descriptions")
        for model_id in EMBEDDING_MODELS:
            embedded = conn.execute(
                "SELECT COUNT(*) FROM icon_embeddings e"
                " JOIN icon_descriptions d ON d.name = e.name WHERE e.model = ?",
                (model_id,),
            ).fetchone()[0]
            if embedded != described:
                problems.append(
                    f"{model_id}: {embedded} embeddings for {described} descriptions"
                )
    finally:
        conn.close()

    if problems:
        raise ValueError(
            f"Search database {search_db_path} failed verification: "
            + "; ".join(problems)
        )


# ---------------------------------------------------------------------------
# Combined pipeline
# ---------------------------------------------------------------------------


def build_search_data(  # noqa: PLR0913
    main_db_path: pathlib.Path,
    search_db_path: pathlib.Path,
    clusters_path: pathlib.Path,
    *,
    jsonl_path: pathlib.Path | None = None,
    api_key: str | None = None,
    incremental: bool = True,
    verbose: bool = False,
) -> None:
    """Run the full search data pipeline: descriptions then build DB.

    Args:
        main_db_path: The icons database (source of SVGs).
        search_db_path: The search database (output SQLite).
        clusters_path: JSON file with cluster assignments.
        jsonl_path: Path for the descriptions JSONL.  Defaults to
            ``gemini-icon-descriptions.jsonl`` alongside the search DB.
        api_key: Gemini API key.
        incremental: Only generate descriptions for new icons.
        verbose: Verbose logging.
    """
    if jsonl_path is None:
        jsonl_path = search_db_path.parent / "gemini-icon-descriptions.jsonl"

    generate_descriptions(
        main_db_path,
        jsonl_path,
        api_key=api_key,
        incremental=incremental,
        verbose=verbose,
    )

    build_search_db(
        jsonl_path,
        search_db_path,
        clusters_path,
        icons_db_path=main_db_path,
        verbose=verbose,
    )

    logger.info("Search data complete: %s", search_db_path)


# Keep this around for the test suite and backward compat with the CLI
def ensure_search_tables(search_db_path: pathlib.Path) -> None:
    """Create the search DB tables if they don't exist (idempotent).

    Args:
        search_db_path: Path to the search SQLite database file.
    """
    conn = sqlite3.connect(search_db_path)
    try:
        _ensure_search_tables(conn)
    finally:
        conn.close()
