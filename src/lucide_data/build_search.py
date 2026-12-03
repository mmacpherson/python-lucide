"""Build-time pipeline for generating icon search data.

Run by maintainers and CI through ``python -m lucide_data`` (the Makefile's
``describe``, ``build-search``, ``recluster`` and ``data-check`` targets).
This dev-only package is not in the wheel.

Pipeline:
    1. ``generate_descriptions()`` — call the VLM for missing or stale
       icons, append to the JSONL, then compact it
    2. ``build_search_db()`` — read the JSONL, embed once per model, place
       new icons into the fixed cluster layout (or, with ``recluster``,
       re-fit and rename it), and write the SQLite search DB
    3. ``check_search_data()`` — read-only report and release gate

The JSONL file is the durable source of truth for descriptions.  The SQLite
search DB is a derived artifact rebuilt from it.

Requires build-time dependencies: ``cairosvg``, ``candle-embed``, and a
``GEMINI_API_KEY`` for VLM description generation.
"""

import base64
import concurrent.futures
import dataclasses
import hashlib
import json
import logging
import os
import pathlib
import random
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from http import HTTPStatus
from typing import Any, Literal, TypedDict

from lucide.config import (
    DEFAULT_SEARCH_MODEL_ID,
    DEFAULT_VLM_MODEL,
    EMBEDDING_MODELS,
    SEARCH_DB_SCHEMA_VERSION,
)
from lucide.db import IconMetadata, read_icon_metadata, sqlite_ro_uri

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


DescriptionStatus = Literal["missing", "stale", "legacy", "current"]
Provenance = Literal["verified", "legacy"]


class DescriptionRecord(TypedDict):
    """Schema for one line of the descriptions JSONL file.

    ``prompt_template_hash``, ``model``, ``render_recipe`` and
    ``svg_sha256`` are the inputs that decide whether the
    description is still current (see ``description_status``).
    ``tags``, ``categories`` and ``lucide_version`` record what the prompt
    saw, for provenance only: tag edits don't invalidate a description, and
    consumers read current tags from the icons DB.

    ``provenance`` is ``"verified"`` when ``svg_sha256`` is of the SVG the
    VLM was actually shown, and ``"legacy"`` for records written before the
    hash existed, whose hash was taken later from the SVG current at
    migration time and so is accepted rather than proven.
    """

    name: str
    description: str
    model: str
    prompt_template_hash: str
    render_recipe: str
    svg_sha256: str
    provenance: Provenance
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

# How icons are rendered for the VLM. Bump the recipe string whenever this
# changes: every description goes stale.
RENDER_SIZE = 96
RENDER_RECIPE = "cairosvg-96px/v1"

_DIRECTIVE_MARKER = re.compile(r"^\$[a-zA-Z]")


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


def _format_metadata_line(meta: IconMetadata) -> str:
    """Format tags/categories metadata for the VLM prompt."""
    parts = []
    if meta["tags"]:
        parts.append(f"Its existing tags are: {', '.join(meta['tags'])}.")
    if meta["categories"]:
        parts.append(f"Categories: {', '.join(meta['categories'])}.")
    return " ".join(parts)


# ---------------------------------------------------------------------------
# SVG rendering
# ---------------------------------------------------------------------------


def _render_svg_to_png(svg_content: str, size: int = RENDER_SIZE) -> bytes:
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


def svg_sha256(svg: str) -> str:
    """Identify an icon's drawing by its SVG source.

    Staleness compares the SVG text rather than a rendering: rendered bytes
    differ between cairo releases, so a rendered hash would depend on the
    machine checking it. Across eight Lucide updates (1.47.0 to 1.84.0) all
    88 edits to existing icons changed their elements or attributes; none
    was formatting only, so hashing the text costs no needless regeneration.

    Args:
        svg: The icon's SVG source as stored in the icons database.

    Returns:
        The first 16 hex digits of the SHA-256 of the UTF-8 text.
    """
    return hashlib.sha256(svg.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class DescriptionInputs:
    """What a description of one icon depends on, as of now.

    Generation and validation both derive staleness from this, so the
    describe step and ``data check`` cannot disagree.
    """

    prompt_template_hash: str
    model: str
    render_recipe: str
    svg_sha256: str


def description_inputs(svgs: dict[str, str]) -> dict[str, DescriptionInputs]:
    """Derive every icon's current description inputs.

    Args:
        svgs: SVG source keyed by icon name.

    Returns:
        Inputs keyed by icon name.
    """
    return {
        name: DescriptionInputs(
            prompt_template_hash=_PROMPT_TEMPLATE_HASH,
            model=DEFAULT_VLM_MODEL,
            render_recipe=RENDER_RECIPE,
            svg_sha256=svg_sha256(svg),
        )
        for name, svg in svgs.items()
    }


def _prompt_had_directives(record: DescriptionRecord) -> bool:
    """Whether the prompt carried raw ``$group:``/``$extends:`` markers.

    Records written before directives were resolved showed the VLM those
    strings as if they were tags; such descriptions are stale regardless of
    provenance.
    """
    values = [*record.get("tags", []), *record.get("categories", [])]
    return any(_DIRECTIVE_MARKER.match(v) for v in values)


def description_status(
    record: DescriptionRecord | None, inputs: DescriptionInputs
) -> DescriptionStatus:
    """Classify an icon's description against its current inputs.

    Args:
        record: The icon's JSONL record, if any (after legacy migration).
        inputs: The icon's current description inputs.

    Returns:
        ``"missing"`` with no record; ``"stale"`` when the prompt template,
        model, render recipe or SVG changed, or the prompt carried raw
        directive markers; ``"legacy"`` for an otherwise current record
        with accepted legacy provenance; else ``"current"``.
    """
    if record is None:
        return "missing"
    if (
        record.get("prompt_template_hash") != inputs.prompt_template_hash
        or record.get("model") != inputs.model
        or record.get("render_recipe") != inputs.render_recipe
        or record.get("svg_sha256") != inputs.svg_sha256
        or _prompt_had_directives(record)
    ):
        return "stale"
    return "legacy" if record.get("provenance") == "legacy" else "current"


def _migrate_legacy(
    record: DescriptionRecord, inputs: DescriptionInputs | None
) -> DescriptionRecord:
    """Give a record without an SVG hash today's hash, marked as legacy.

    Mike's decision (2026-12-02): accept existing descriptions rather than
    regenerate them, but keep them distinguishable from verified records.
    """
    if "svg_sha256" in record or inputs is None:
        return record
    return {
        **record,
        "render_recipe": inputs.render_recipe,
        "svg_sha256": inputs.svg_sha256,
        "provenance": "legacy",
    }


def compact_descriptions(
    jsonl_path: pathlib.Path, inputs: dict[str, DescriptionInputs]
) -> int:
    """Rewrite the JSONL as one record per current icon, sorted by name.

    Generation appends during a run so an interrupted run keeps its work;
    this folds the appended duplicates (the last record per name wins),
    migrates records without an SVG hash to legacy provenance, drops icons no
    longer in the set, and replaces the file atomically.

    Args:
        jsonl_path: The descriptions JSONL.
        inputs: Current description inputs for every icon.

    Returns:
        Number of records written.
    """
    if not jsonl_path.exists():
        return 0
    records = load_descriptions_jsonl(jsonl_path)
    kept = [
        _migrate_legacy(records[name], inputs[name])
        for name in sorted(records)
        if name in inputs
    ]
    tmp = jsonl_path.with_name(f".{jsonl_path.name}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for record in kept:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    tmp.replace(jsonl_path)
    return len(kept)


def read_icon_svgs(icons_db_path: pathlib.Path) -> tuple[dict[str, str], str]:
    """Read every icon's SVG and the Lucide version from the icons database.

    Args:
        icons_db_path: The icons database.

    Returns:
        ``(svgs keyed by name, version)``; version is ``"unknown"`` if unset.
    """
    conn = sqlite3.connect(sqlite_ro_uri(icons_db_path), uri=True)
    try:
        svgs = dict(conn.execute("SELECT name, svg FROM icons ORDER BY name"))
        row = conn.execute(
            "SELECT value FROM metadata WHERE key = 'version'"
        ).fetchone()
    finally:
        conn.close()
    return svgs, row[0] if row else "unknown"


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


def description_plan(
    icons_db_path: pathlib.Path, jsonl_path: pathlib.Path
) -> tuple[dict[str, DescriptionStatus], dict[str, str], dict[str, DescriptionInputs]]:
    """Classify every icon's description without calling any API.

    Args:
        icons_db_path: The icons database.
        jsonl_path: The descriptions JSONL (may not exist yet).

    Returns:
        ``(status by icon, SVG by icon, inputs by icon)``.
    """
    svgs, _ = read_icon_svgs(icons_db_path)
    inputs = description_inputs(svgs)
    records = load_descriptions_jsonl(jsonl_path) if jsonl_path.exists() else {}
    statuses = {
        name: description_status(
            _migrate_legacy(records[name], inputs[name]) if name in records else None,
            inputs[name],
        )
        for name in svgs
    }
    return statuses, svgs, inputs


def generate_descriptions(
    main_db_path: pathlib.Path,
    jsonl_path: pathlib.Path,
    *,
    api_key: str | None = None,
    incremental: bool = True,
    verbose: bool = False,
) -> int:
    """Generate VLM text descriptions for icons that lack a current one.

    Renders every icon, classifies existing records with
    ``description_status``, and sends each missing or stale icon's image,
    name and tags to Gemini. Records are appended as they arrive, so an
    interrupted run keeps its work; the file is then compacted to one
    record per current icon, sorted by name, even when the run fails.

    Args:
        main_db_path: The icons database (SVGs and metadata).
        jsonl_path: Descriptions JSONL, updated in place.
        api_key: Gemini API key.  Falls back to ``GEMINI_API_KEY`` env var.
        incremental: Only describe missing or stale icons; False redoes all.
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

    _, lucide_version = read_icon_svgs(main_db_path)
    metadata = read_icon_metadata(main_db_path)
    statuses, svgs, inputs = description_plan(main_db_path, jsonl_path)
    all_names = sorted(statuses)
    names = [
        n for n in all_names if not incremental or statuses[n] in ("missing", "stale")
    ]
    stale = sum(1 for n in names if statuses[n] == "stale")
    if stale:
        logger.info("%d descriptions are stale; regenerating", stale)
    if not names:
        logger.info("All icons have current descriptions in %s", jsonl_path)
        compact_descriptions(jsonl_path, inputs)
        return 0

    logger.info("Generating descriptions for %d icons", len(names))
    generated = 0
    failed: list[str] = []
    write_lock = threading.Lock()

    def _process_icon(name: str) -> bool:
        meta = metadata[name]
        prompt = VLM_PROMPT_TEMPLATE.format(
            name=name, metadata_line=_format_metadata_line(meta)
        )
        description = _call_gemini(prompt, _render_svg_to_png(svgs[name]), api_key)
        if not description:
            logger.warning("No description returned for icon: %s", name)
            return False

        current = inputs[name]
        record: DescriptionRecord = {
            "name": name,
            "description": description,
            "model": current.model,
            "prompt_template_hash": current.prompt_template_hash,
            "render_recipe": current.render_recipe,
            "svg_sha256": current.svg_sha256,
            "provenance": "verified",
            "lucide_version": lucide_version,
            "tags": meta["tags"],
            "categories": meta["categories"],
            "timestamp": datetime.now(tz=UTC).isoformat(),
        }
        with write_lock:
            _append_jsonl(jsonl_path, record)
        return True

    try:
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
                        "Progress: %d/%d done (%d described)", i, len(names), generated
                    )
    finally:
        # Also on failure: a partial run must not leave duplicate lines
        compact_descriptions(jsonl_path, inputs)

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
    embeddings: dict[str, Any],
    cluster_data: dict,
    *,
    version: str | None = None,
    verbose: bool = False,
) -> None:
    """Write descriptions, embeddings, clusters, and metadata to SQLite.

    Args:
        search_db_path: Output SQLite path (recreated from scratch).
        ordered_names: Icon names in insertion order.
        records: Description records keyed by icon name.
        embeddings: One matrix per model, rows in *ordered_names* order.
        cluster_data: Cluster assignments (see ``build_clusters``).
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

        for model_id, matrix in embeddings.items():
            for name, vector in zip(ordered_names, matrix, strict=True):
                conn.execute(
                    "INSERT INTO icon_embeddings (name, embedding, model)"
                    " VALUES (?, ?, ?)",
                    (name, np.asarray(vector, dtype=np.float32).tobytes(), model_id),
                )

        for cid, cluster in cluster_data["clusters"].items():
            if cid == "-1":
                continue
            theme = cluster.get("theme") or f"Cluster {cid}"
            for icon_name in cluster["icons"]:
                conn.execute(
                    "INSERT INTO icon_clusters (name, cluster_id, theme)"
                    " VALUES (?, ?, ?)",
                    (icon_name, int(cid), theme),
                )

        seen_by_clustering = {
            icon_name
            for cluster in cluster_data["clusters"].values()
            for icon_name in cluster["icons"]
        }
        unclustered = [n for n in ordered_names if n not in seen_by_clustering]
        if unclustered:
            logger.warning(
                "%d icons missing from the cluster layout: %s",
                len(unclustered),
                _preview(unclustered),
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


def compute_embeddings(texts: list[str]) -> dict[str, Any]:
    """Embed documents once with every registry model.

    Args:
        texts: Document texts (``embedding_text``), without model prefixes.

    Returns:
        ``{model_id: float32 matrix of shape (len(texts), dim)}``.
    """
    import numpy as np  # noqa: PLC0415

    try:
        from candle_embed import TextEmbedding  # noqa: PLC0415
    except ImportError:
        raise ImportError(
            "candle-embed is required to build the search database. "
            "Install with: pip install 'python-lucide[search]'"
        ) from None

    embeddings: dict[str, Any] = {}
    for model_id, cfg in EMBEDDING_MODELS.items():
        embedder = TextEmbedding(model_name=cfg.python_model, pooling=cfg.pooling)
        vectors = list(embedder.embed([f"{cfg.document_prefix}{t}" for t in texts]))
        embeddings[model_id] = np.asarray(vectors, dtype=np.float32).reshape(
            len(texts), cfg.dim
        )
        logger.info("Computed %d embeddings with %s", len(texts), cfg.python_model)
    return embeddings


@dataclass
class SearchBuild:
    """What one ``build_search_db`` run produced.

    Attributes:
        cluster_data: The cluster layout written alongside the DB.
        placed: Icons placed into the existing layout by this run.
        theme_changes: Old-to-new theme pairs, for a full re-cluster only.
        placeholders: Cluster ids whose naming fell back to a placeholder.
    """

    cluster_data: dict
    placed: list[str]
    theme_changes: list[dict]
    placeholders: list[str]


def build_search_db(  # noqa: PLR0913
    jsonl_path: pathlib.Path,
    search_db_path: pathlib.Path,
    clusters_path: pathlib.Path,
    *,
    icons_db_path: pathlib.Path,
    recluster: bool = False,
    api_key: str | None = None,
    naming_model: Any = None,
    min_cluster_size: int = 5,
    verbose: bool = False,
) -> SearchBuild:
    """Build the search DB and keep the cluster layout in step, in one pass.

    Embeds every described icon once per model, then either places icons
    new since the last fit into the existing layout (default; free, no
    re-fit, existing clusters and names untouched) or, with *recluster*,
    fits a new layout and names every cluster with Gemini (paid). The
    clusters file is updated, and the search DB rebuilt from scratch.

    Only icons present in *icons_db_path* are included. Their tags and
    categories in the embedding text, and the version metadata, come from
    that database rather than from the JSONL.

    Args:
        jsonl_path: Input JSONL file with VLM descriptions.
        search_db_path: Output SQLite database path.
        clusters_path: Cluster layout JSON, read and updated in place.
        icons_db_path: Icons database for filtering, metadata and version.
        recluster: Fit and name a new layout instead of placing new icons.
        api_key: Gemini key for naming, when re-clustering.
        naming_model: Naming model override (tests), when re-clustering.
        min_cluster_size: HDBSCAN minimum cluster size, when re-clustering.
        verbose: Verbose logging.

    Returns:
        What changed in the layout.

    Raises:
        ValueError: If no description matches an icon in *icons_db_path*.
        PlacementError: If new icons can't be placed (see ``place_icons``).
    """
    from .build_clusters import (  # noqa: PLC0415
        discover_clusters,
        load_clusters,
        name_clusters,
        place_icons,
        placeholder_clusters,
        save_clusters,
        theme_changes,
    )

    records = load_descriptions_jsonl(jsonl_path)
    if not records:
        raise ValueError(f"No descriptions found in {jsonl_path}")

    _, icons_version = _read_icons_db_info(icons_db_path)
    metadata = read_icon_metadata(icons_db_path)
    skipped = sorted(set(records) - set(metadata))
    if skipped:
        logger.info("Skipping %d descriptions of removed icons", len(skipped))
    ordered_names = sorted(n for n in records if n in metadata)
    if not ordered_names:
        raise ValueError(
            f"No descriptions in {jsonl_path} match icons in {icons_db_path}"
        )

    logger.info("Building search DB from %d descriptions", len(ordered_names))
    embeddings = compute_embeddings(
        [
            embedding_text(n, records[n]["description"], metadata[n])
            for n in ordered_names
        ]
    )
    layout_matrix = embeddings[DEFAULT_SEARCH_MODEL_ID]

    previous = load_clusters(clusters_path) if clusters_path.exists() else None
    if recluster:
        data = discover_clusters(
            ordered_names,
            layout_matrix,
            {n: records[n]["description"] for n in ordered_names},
            min_cluster_size=min_cluster_size,
        )
        name_clusters(data, api_key=api_key, model=naming_model)
        placed: list[str] = []
        changes = theme_changes(previous, data)
    else:
        if previous is None:
            raise FileNotFoundError(
                f"Clusters file not found: {clusters_path}."
                " Create a layout with: make recluster ALLOW_PAID=1"
            )
        data = previous
        placed = place_icons(data, ordered_names, layout_matrix)
        changes = []

    save_clusters(data, clusters_path)
    _write_search_db(
        search_db_path,
        ordered_names,
        records,
        embeddings,
        data,
        version=icons_version,
        verbose=verbose,
    )
    return SearchBuild(
        cluster_data=data,
        placed=placed,
        theme_changes=changes,
        placeholders=placeholder_clusters(data),
    )


def _preview(names: list[str], limit: int = 10) -> str:
    shown = ", ".join(sorted(names)[:limit])
    return shown + (", ..." if len(names) > limit else "")


def cluster_layout_problems(clusters_data: dict, icon_names: set[str]) -> list[str]:
    """Check a clusters file covers every icon exactly once, with coordinates.

    Noise (cluster ``-1``) counts as coverage: HDBSCAN leaves some icons
    unclustered by design, and they still need a place on the map.

    Args:
        clusters_data: Parsed clusters JSON.
        icon_names: Every icon in the icons database.

    Returns:
        Human-readable problems; empty when the layout is complete.
    """
    import math  # noqa: PLC0415

    problems: list[str] = []
    membership: dict[str, list[str]] = {}
    for cid, cluster in clusters_data.get("clusters", {}).items():
        if cid != "-1" and not (cluster.get("theme") or "").strip():
            problems.append(f"cluster {cid} has no theme")
        for name in cluster.get("icons", []):
            membership.setdefault(name, []).append(cid)

    repeated = [n for n, cids in membership.items() if len(cids) > 1]
    if repeated:
        problems.append(
            f"{len(repeated)} icons in several clusters: {_preview(repeated)}"
        )
    unclustered = list(icon_names - membership.keys())
    if unclustered:
        problems.append(
            f"{len(unclustered)} icons in no cluster (not even noise):"
            f" {_preview(unclustered)}"
        )

    coords = clusters_data.get("coords", {})
    no_coords = list(icon_names - coords.keys())
    if no_coords:
        problems.append(
            f"{len(no_coords)} icons without map coordinates: {_preview(no_coords)}"
        )
    bad_coords = [
        name
        for name, xy in coords.items()
        if not (
            isinstance(xy, list)
            and len(xy) == 2  # noqa: PLR2004
            and all(isinstance(v, int | float) and math.isfinite(v) for v in xy)
        )
    ]
    if bad_coords:
        problems.append(
            f"{len(bad_coords)} malformed coordinates: {_preview(bad_coords)}"
        )
    return problems


def _embedding_problems(conn: sqlite3.Connection, icon_names: set[str]) -> list[str]:
    """Check every icon has a finite, right-sized vector for every model."""
    import numpy as np  # noqa: PLC0415

    problems: list[str] = []
    for model_id, cfg in EMBEDDING_MODELS.items():
        vectors = dict(
            conn.execute(
                "SELECT name, embedding FROM icon_embeddings WHERE model = ?",
                (model_id,),
            )
        )
        unembedded = list(icon_names - vectors.keys())
        if unembedded:
            problems.append(
                f"{model_id}: {len(unembedded)} icons without an embedding:"
                f" {_preview(unembedded)}"
            )
        bad = []
        for name, blob in vectors.items():
            vec = np.frombuffer(blob, dtype=np.float32)
            if vec.shape != (cfg.dim,) or not np.isfinite(vec).all():
                bad.append(name)
        if bad:
            problems.append(
                f"{model_id}: {len(bad)} embeddings of the wrong size or"
                f" not finite: {_preview(bad)}"
            )
    return problems


def search_db_problems(
    search_db_path: pathlib.Path,
    icons_db_path: pathlib.Path,
    clusters_path: pathlib.Path,
) -> list[str]:
    """List everything that makes a built search DB unfit to publish.

    The DB must have this package's schema and the icons DB's Lucide
    version; every icon in the icons DB needs a description and a finite
    embedding of the right size for every registry model; the clusters file
    must cover every icon (see ``cluster_layout_problems``); and the DB's
    cluster rows must match that file's non-noise memberships and themes.

    Args:
        search_db_path: The built search database.
        icons_db_path: The icons database it was built against.
        clusters_path: The clusters JSON it was built with.

    Returns:
        Human-readable problems; empty when the DB is fit to publish.
    """
    if not search_db_path.is_file():
        return [f"search database not built: {search_db_path}"]
    if not clusters_path.is_file():
        return [f"clusters file not found: {clusters_path}"]

    icon_names, icons_version = _read_icons_db_info(icons_db_path)
    clusters_data = json.loads(clusters_path.read_text())
    return cluster_layout_problems(clusters_data, icon_names) + _built_db_problems(
        search_db_path, clusters_data, icon_names, icons_version
    )


def _built_db_problems(
    search_db_path: pathlib.Path,
    clusters_data: dict,
    icon_names: set[str],
    icons_version: str | None,
) -> list[str]:
    """Problems with the search DB itself, beyond the cluster layout."""
    if not search_db_path.is_file():
        return [f"search database not built: {search_db_path}"]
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

        described = {
            name
            for (name,) in conn.execute(
                "SELECT name FROM icon_descriptions WHERE trim(description) != ''"
            )
        }
        undescribed = list(icon_names - described)
        if undescribed:
            problems.append(
                f"{len(undescribed)} icons without a description:"
                f" {_preview(undescribed)}"
            )

        problems += _embedding_problems(conn, icon_names)

        db_rows = conn.execute(
            "SELECT name, cluster_id, theme FROM icon_clusters"
        ).fetchall()
    finally:
        conn.close()

    db_names = [name for name, _, _ in db_rows]
    if len(db_names) != len(set(db_names)):
        dupes = [n for n in set(db_names) if db_names.count(n) > 1]
        problems.append(f"icon_clusters repeats {len(dupes)} icons: {_preview(dupes)}")
    expected = {
        (name, int(cid), cluster.get("theme"))
        for cid, cluster in clusters_data.get("clusters", {}).items()
        if cid != "-1"
        for name in cluster.get("icons", [])
        if name in icon_names
    }
    # With no clusters file there is nothing to match; its absence is
    # reported by the caller
    if clusters_data and set(db_rows) != expected:
        problems.append(
            "icon_clusters does not match the clusters file"
            f" ({len(set(db_rows) ^ expected)} differing rows)"
        )
    return problems


def verify_search_db(
    search_db_path: pathlib.Path,
    icons_db_path: pathlib.Path,
    clusters_path: pathlib.Path,
) -> None:
    """Raise unless a built search DB is fit to publish.

    Args:
        search_db_path: The built search database.
        icons_db_path: The icons database it was built against.
        clusters_path: The clusters JSON it was built with.

    Raises:
        ValueError: Listing every problem ``search_db_problems`` finds.
    """
    problems = search_db_problems(search_db_path, icons_db_path, clusters_path)
    if problems:
        raise ValueError(
            f"Search database {search_db_path} failed verification: "
            + "; ".join(problems)
        )


@dataclass
class DataReport:
    """Read-only state of the search data, from ``check_search_data``.

    Attributes:
        icons: Icons in the icons database.
        descriptions: Count of icons per status: ``current``, ``legacy``
            (accepted, unverified provenance), ``stale``, ``missing``,
            and ``failed`` (a record exists but its text is empty).
        orphaned: Records for icons no longer in the icons DB.
        duplicate_lines: Extra JSONL lines beyond one per icon (compaction
            pending, e.g. after an interrupted describe run).
        placed: Icons placed into the layout since its last full fit.
        layout_fitted: Whether the clusters file has a stored fit and its
            fit input file exists, which placing new icons requires.
        problems: Everything that should block publishing.
    """

    icons: int
    descriptions: dict[str, int]
    orphaned: int
    duplicate_lines: int
    placed: int
    layout_fitted: bool
    problems: list[str]

    def as_dict(self) -> dict:
        """JSON-ready form of the report."""
        return dataclasses.asdict(self)


def check_search_data(
    icons_db_path: pathlib.Path,
    jsonl_path: pathlib.Path,
    clusters_path: pathlib.Path,
    *,
    search_db_path: pathlib.Path | None = None,
    allow_stale: bool = False,
) -> DataReport:
    """Report the state of every search-data stage without calling any API.

    Uses the same ``description_status`` as ``generate_descriptions``, so
    the check and the generator cannot disagree about what is stale.

    Args:
        icons_db_path: The icons database.
        jsonl_path: The descriptions JSONL.
        clusters_path: The cluster layout JSON.
        search_db_path: A built search DB to verify too, if given.
        allow_stale: Don't count stale descriptions as problems.

    Returns:
        Counts per stage and the list of blocking problems.
    """
    from .build_clusters import fit_matrix_path  # noqa: PLC0415

    statuses, _, inputs = description_plan(icons_db_path, jsonl_path)
    records = load_descriptions_jsonl(jsonl_path) if jsonl_path.exists() else {}
    lines = (
        sum(1 for line in jsonl_path.read_text().splitlines() if line.strip())
        if jsonl_path.exists()
        else 0
    )
    failed = {
        n for n in statuses if n in records and not records[n]["description"].strip()
    }
    by_status: dict[str, list[str]] = {
        k: [] for k in ("current", "legacy", "stale", "missing", "failed")
    }
    for name, status in statuses.items():
        by_status["failed" if name in failed else status].append(name)
    blocking = ("missing", "failed", *(() if allow_stale else ("stale",)))
    problems = [
        f"{len(by_status[k])} {k} descriptions: {_preview(by_status[k])}"
        for k in blocking
        if by_status[k]
    ]

    clusters_data = (
        json.loads(clusters_path.read_text()) if clusters_path.exists() else {}
    )
    if not clusters_data:
        problems.append(f"clusters file not found: {clusters_path}")
    else:
        problems += cluster_layout_problems(clusters_data, set(inputs))
    if search_db_path is not None:
        # Layout problems are already listed above; only add the DB's own
        icon_names, icons_version = _read_icons_db_info(icons_db_path)
        problems += _built_db_problems(
            search_db_path, clusters_data, icon_names, icons_version
        )

    return DataReport(
        icons=len(statuses),
        descriptions={k: len(v) for k, v in by_status.items()},
        orphaned=len(set(records) - set(statuses)),
        duplicate_lines=lines - len(records),
        placed=len(clusters_data.get("placed", [])),
        layout_fitted=bool(clusters_data.get("fit"))
        and fit_matrix_path(clusters_path).is_file(),
        problems=problems,
    )
