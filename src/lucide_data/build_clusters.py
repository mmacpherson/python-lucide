"""Discover semantic clusters in the icon embedding space and name them.

Uses UMAP for dimensionality reduction, HDBSCAN for density-based
clustering, and Gemini Flash to generate evocative theme names from
the icon names in each cluster.

Build-time only — requires ``raso`` and ``plotly`` (both in the dev
dependency group).
"""

import json
import logging
import os
import pathlib
from collections import Counter
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, field_validator
from pydantic_ai import Agent
from pydantic_ai.models import Model

from lucide.config import DEFAULT_SEARCH_MODEL_ID

logger = logging.getLogger(__name__)

CLUSTER_NAMING_MODEL = "gemini-2.5-flash"

NAMING_INSTRUCTIONS = """\
You name clusters of icons. Given icon names that form a visual/semantic
cluster, respond with a short, evocative theme name (2-4 words).
Be specific about what unifies the icons.
Do not use generic labels like "UI elements" or "miscellaneous"."""

# Generous bound for a "2-4 word" name; anything longer means the model
# ignored the instruction (e.g. leaked its reasoning)
MAX_THEME_LENGTH = 40


def _sanitize_theme(raw: str) -> str | None:
    """Validate a model-proposed theme name.

    Models occasionally return their full chain-of-thought instead of just
    the name — two shipped clusters once carried ~4k-char reasoning dumps
    as their theme. Reject anything multi-line or implausibly long rather
    than trying to salvage it.

    Args:
        raw: The raw model response text.

    Returns:
        The cleaned theme name, or None if the response is unusable.
    """
    theme = raw.strip().strip("\"'").strip()
    if not theme or "\n" in theme or len(theme) > MAX_THEME_LENGTH:
        return None
    return theme


class ClusterTheme(BaseModel):
    """Structured output for cluster naming.

    A failed validation here becomes a retry request to the model, so a
    leaked chain-of-thought gets re-asked instead of stored or discarded.
    """

    theme: str

    @field_validator("theme")
    @classmethod
    def _must_be_short_single_line(cls, value: str) -> str:
        clean = _sanitize_theme(value)
        if clean is None:
            raise ValueError(
                f"theme must be a single line of at most {MAX_THEME_LENGTH} "
                "characters — return only the 2-4 word name itself"
            )
        return clean


# Layout parameters. A change here changes every coordinate, so it only
# takes effect at the next full re-cluster (``make recluster``).
UMAP_PARAMS: dict = {
    "n_components": 2,
    "n_neighbors": 15,
    "min_dist": 0.1,
    "metric": "cosine",
    "random_state": 42,
}
HDBSCAN_PARAMS: dict = {"metric": "euclidean", "cluster_selection_method": "eom"}

# Placement of icons added after the fit: the majority cluster among this
# many nearest fitted icons on the map, if it holds at least this share;
# otherwise noise. Chosen by holding out icons from a full fit (see
# python-lucide-pby.4): ~73% agreement with the cluster a full re-fit gives,
# against a ~76% ceiling (how often icons that were not held out keep their
# cluster across the same re-fit).
PLACEMENT_NEIGHBORS = 10
PLACEMENT_MIN_SHARE = 0.5

# Saved coords are rounded to 5 decimals
_COORD_TOLERANCE = 1e-4
FIT_MATRIX_SUFFIX = "-fit.npy"
NOISE = "-1"


def placement_vote(neighbour_labels: list[str]) -> str:
    """Pick the cluster a new icon joins from its nearest fitted neighbours.

    A tie for the most votes goes to noise: picking either side would be
    arbitrary, and a set-order pick would vary with PYTHONHASHSEED.

    Args:
        neighbour_labels: Cluster ids of the nearest fitted icons.

    Returns:
        The winning cluster id, or ``NOISE`` on a tie or too small a share.
    """
    ranked = Counter(neighbour_labels).most_common()
    top, votes = ranked[0]
    if len(ranked) > 1 and ranked[1][1] == votes:
        return NOISE
    return top if votes / len(neighbour_labels) >= PLACEMENT_MIN_SHARE else NOISE


class PlacementError(RuntimeError):
    """Raised when new icons cannot be placed into the existing layout."""


def fit_matrix_path(clusters_path: pathlib.Path) -> pathlib.Path:
    """Where the layout's fit input lives, next to the clusters file."""
    return clusters_path.with_name(clusters_path.stem + FIT_MATRIX_SUFFIX)


def _as_fit_input(matrix: Any) -> Any:
    """Round vectors to the float16 values that are stored and fitted on.

    UMAP is fitted on exactly what is saved, so a refit from the file
    reproduces the layout bit for bit (verified for raso 0.2.0 across Arch
    and Debian x86-64).
    """
    import numpy as np  # noqa: PLC0415

    return np.asarray(matrix, dtype=np.float16)


def _fit_umap(fit_matrix: Any) -> tuple[Any, Any]:
    import numpy as np  # noqa: PLC0415
    from raso import UMAP  # noqa: PLC0415

    reducer = UMAP(**UMAP_PARAMS)
    coords = reducer.fit_transform(np.asarray(fit_matrix, dtype=np.float64))
    return reducer, coords


def discover_clusters(
    names: list[str],
    matrix: Any,
    descriptions: dict[str, str],
    *,
    min_cluster_size: int = 5,
) -> dict:
    """Fit the map layout and clusters from scratch (UMAP + HDBSCAN).

    Args:
        names: Icon names, one per matrix row.
        matrix: Embeddings of the default search model, shape (n, dim).
        descriptions: Icon descriptions, for the visualization hover text.
        min_cluster_size: Minimum icons to form a cluster.

    Returns:
        Clusters data: ``clusters``, ``coords``, ``placed`` (empty),
        ``fit`` metadata, plus ``fit_matrix`` and ``descriptions`` which
        are saved separately or not at all.
    """
    import importlib.metadata  # noqa: PLC0415

    from raso import HDBSCAN  # noqa: PLC0415

    fit_matrix = _as_fit_input(matrix)
    logger.info("Running UMAP on %d embeddings (%dd)...", *fit_matrix.shape)
    _, coords_array = _fit_umap(fit_matrix)

    logger.info("Running HDBSCAN (min_cluster_size=%d)...", min_cluster_size)
    labels = HDBSCAN(min_cluster_size=min_cluster_size, **HDBSCAN_PARAMS).fit_predict(
        coords_array
    )
    n_clusters = len(set(labels.tolist()) - {-1})
    logger.info(
        "Found %d clusters, %d unclustered points",
        n_clusters,
        int((labels == -1).sum()),
    )

    clusters: dict[str, dict] = {}
    for name, label in zip(names, labels.tolist(), strict=True):
        clusters.setdefault(str(label), {"icons": [], "theme": None})["icons"].append(
            name
        )
    for cluster in clusters.values():
        cluster["icons"].sort()

    return {
        "clusters": clusters,
        "coords": {
            name: [round(float(x), 5), round(float(y), 5)]
            for name, (x, y) in zip(names, coords_array.tolist(), strict=True)
        },
        "placed": [],
        "fit": {
            "icons": list(names),
            "embedding_model": DEFAULT_SEARCH_MODEL_ID,
            "umap": UMAP_PARAMS,
            "hdbscan": {**HDBSCAN_PARAMS, "min_cluster_size": min_cluster_size},
            "raso_version": importlib.metadata.version("raso"),
        },
        "fit_matrix": fit_matrix,
        "fit_matrix_is_new": True,
        "generated_at": datetime.now(tz=UTC).isoformat(),
        "naming_model": CLUSTER_NAMING_MODEL,
        "descriptions": descriptions,
    }


def place_icons(data: dict, names: list[str], matrix: Any) -> list[str]:
    """Bring the layout up to date with the current icon set, in place.

    Icons no longer present drop out. Icons without coordinates are placed
    into the fixed layout: UMAP ``transform`` against a refit of the stored
    fit input gives their coordinates, and the majority cluster of their
    nearest fitted neighbours on the map (or noise) gives their cluster.
    Nothing is re-fitted or renamed, so existing clusters stay put.

    Args:
        data: Clusters data from ``load_clusters``.
        names: Every icon to lay out, one per matrix row.
        matrix: Their embeddings with the fit's model, shape (n, dim).

    Returns:
        The newly placed icon names.

    Raises:
        PlacementError: If new icons need placing but the layout has no
            stored fit, or a refit no longer reproduces the saved layout.
    """
    import numpy as np  # noqa: PLC0415

    present = set(names)
    for cid in list(data["clusters"]):
        kept = [n for n in data["clusters"][cid]["icons"] if n in present]
        if kept or cid == NOISE:
            data["clusters"][cid]["icons"] = kept
        else:
            del data["clusters"][cid]
    data["coords"] = {n: xy for n, xy in data["coords"].items() if n in present}
    data["placed"] = [n for n in data.get("placed", []) if n in present]

    new = [n for n in names if n not in data["coords"]]
    if not new:
        return []

    fit, fit_matrix = data.get("fit"), data.get("fit_matrix")
    if not fit or fit_matrix is None:
        raise PlacementError(
            f"{len(new)} new icons need placing, but the clusters file has no"
            " stored fit. Run a full re-cluster: make recluster ALLOW_PAID=1"
        )
    reducer, fit_coords = _fit_umap(fit_matrix)

    placed_before = set(data["placed"])
    anchors = [
        (i, n)
        for i, n in enumerate(fit["icons"])
        if n in data["coords"] and n not in placed_before
    ]
    saved = np.array([data["coords"][n] for _, n in anchors])
    refit = np.round(fit_coords[[i for i, _ in anchors]], 5)
    drift = float(np.abs(refit - saved).max()) if anchors else 0.0
    if drift > _COORD_TOLERANCE:
        raise PlacementError(
            f"Refitting the stored layout moved icons by up to {drift:.3g}"
            f" (raso {fit.get('raso_version')} fitted it); new icons can't be"
            " placed consistently. Run a full re-cluster: make recluster ALLOW_PAID=1"
        )

    label_of = {
        n: cid for cid, cluster in data["clusters"].items() for n in cluster["icons"]
    }
    anchor_labels = [label_of[n] for _, n in anchors]
    rows = [names.index(n) for n in new]
    new_coords = reducer.transform(
        np.asarray(_as_fit_input(np.asarray(matrix)[rows]), dtype=np.float64)
    )

    for name, xy in zip(new, new_coords.tolist(), strict=True):
        distance = np.linalg.norm(saved - np.array(xy), axis=1)
        nearest = [anchor_labels[i] for i in np.argsort(distance)[:PLACEMENT_NEIGHBORS]]
        cid = placement_vote(nearest)
        cluster = data["clusters"].setdefault(
            cid, {"icons": [], "theme": "Unclustered"}
        )
        cluster["icons"] = sorted([*cluster["icons"], name])
        data["coords"][name] = [round(xy[0], 5), round(xy[1], 5)]
    data["placed"] = sorted({*data["placed"], *new})
    logger.info("Placed %d new icons into the existing layout", len(new))
    return new


def load_clusters(clusters_path: pathlib.Path) -> dict:
    """Read a clusters file and, when it has one, its stored fit input.

    Args:
        clusters_path: The clusters JSON.

    Returns:
        Clusters data as ``place_icons`` and ``save_clusters`` expect.
    """
    import numpy as np  # noqa: PLC0415

    data = json.loads(clusters_path.read_text())
    data.setdefault("placed", [])
    matrix_path = fit_matrix_path(clusters_path)
    if data.get("fit") and matrix_path.exists():
        data["fit_matrix"] = np.load(matrix_path)
    return data


def save_clusters(data: dict, clusters_path: pathlib.Path) -> None:
    """Write the clusters JSON, and the fit input when it was just fitted.

    Args:
        data: Clusters data.
        clusters_path: Destination JSON; the fit input goes beside it.
    """
    import numpy as np  # noqa: PLC0415

    out = {
        "clusters": {
            cid: data["clusters"][cid] for cid in sorted(data["clusters"], key=int)
        },
        "coords": dict(sorted(data["coords"].items())),
        "placed": sorted(data.get("placed", [])),
        "generated_at": data.get("generated_at") or datetime.now(tz=UTC).isoformat(),
        "naming_model": data.get("naming_model", CLUSTER_NAMING_MODEL),
    }
    if data.get("fit"):
        out["fit"] = data["fit"]
    text = json.dumps(out, indent=2, ensure_ascii=False) + "\n"
    # A no-op build leaves the file alone, so its mtime and the git tree
    # only change when the layout does
    if not clusters_path.exists() or clusters_path.read_text() != text:
        clusters_path.write_text(text)
        logger.info("Saved clusters to %s", clusters_path)
    else:
        logger.info("Clusters unchanged: %s", clusters_path)
    if data.get("fit_matrix") is not None and data.get("fit_matrix_is_new"):
        np.save(fit_matrix_path(clusters_path), data["fit_matrix"])


def placeholder_clusters(data: dict) -> list[str]:
    """Clusters whose naming fell back to the ``Cluster <id>`` placeholder."""
    return sorted(
        (
            cid
            for cid, cluster in data["clusters"].items()
            if cid != NOISE and cluster.get("theme") == f"Cluster {cid}"
        ),
        key=int,
    )


def theme_changes(old: dict | None, new: dict) -> list[dict]:
    """Pair each new cluster with the old one it overlaps most, for review.

    Args:
        old: Clusters data before a re-cluster, if there was any.
        new: Clusters data after it.

    Returns:
        One entry per new non-noise cluster, largest first: its id, size and
        theme, and the best-overlapping old cluster's theme with the Jaccard
        overlap of their memberships (``previous_theme`` is None when no
        old cluster shares an icon).
    """
    old_clusters = {
        cid: set(c["icons"])
        for cid, c in (old or {}).get("clusters", {}).items()
        if cid != NOISE
    }
    changes = []
    for cid, cluster in new["clusters"].items():
        if cid == NOISE:
            continue
        members = set(cluster["icons"])
        best, overlap = None, 0.0
        for old_cid, old_members in old_clusters.items():
            jaccard = len(members & old_members) / len(members | old_members)
            if jaccard > overlap:
                best, overlap = old_cid, jaccard
        changes.append(
            {
                "cluster": int(cid),
                "size": len(members),
                "theme": cluster.get("theme"),
                "previous_theme": old["clusters"][best]["theme"]
                if old and best
                else None,
                "overlap": round(overlap, 3),
            }
        )
    return sorted(changes, key=lambda c: (-c["size"], c["cluster"]))


def name_clusters(
    data: dict,
    *,
    api_key: str | None = None,
    model: Model | None = None,
) -> dict:
    """Name each cluster using Gemini Flash via a Pydantic AI agent.

    Output is validated by ``ClusterTheme``; an invalid response (e.g. a
    leaked chain-of-thought) triggers an automatic retry instead of being
    stored. Only after retries are exhausted does a cluster fall back to a
    ``Cluster {id}`` placeholder.

    Args:
        data: Output from ``discover_clusters()``.
        api_key: Gemini API key. Falls back to ``GEMINI_API_KEY`` env var.
        model: Model override, used by tests to avoid real API calls.

    Returns:
        The same data dict with ``theme`` populated for each cluster.
    """
    if model is None:
        from pydantic_ai.models.google import GoogleModel  # noqa: PLC0415
        from pydantic_ai.providers.google import GoogleProvider  # noqa: PLC0415

        api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("Gemini API key required. Set GEMINI_API_KEY.")
        model = GoogleModel(
            CLUSTER_NAMING_MODEL, provider=GoogleProvider(api_key=api_key)
        )

    agent = Agent(
        model,
        output_type=ClusterTheme,
        instructions=NAMING_INSTRUCTIONS,
        retries=3,
    )

    clusters = data["clusters"]
    for lid in sorted(clusters, key=lambda k: -len(clusters[k]["icons"])):
        if lid == "-1":
            clusters[lid]["theme"] = "Unclustered"
            continue

        icons = clusters[lid]["icons"]
        # Cap at 40 names to keep prompt short
        icon_names = ", ".join(icons[:40])
        try:
            result = agent.run_sync(f"Icon cluster: {icon_names}")
            clusters[lid]["theme"] = result.output.theme
            logger.info(
                "Cluster %s (%d icons): %s", lid, len(icons), result.output.theme
            )
        except Exception:
            clusters[lid]["theme"] = f"Cluster {lid}"
            logger.warning("Failed to name cluster %s", lid, exc_info=True)

    return data


def build_cluster_visualization(
    data: dict,
    output_path: pathlib.Path,
) -> None:
    """Build an interactive HTML scatter plot of the clusters."""
    import colorsys  # noqa: PLC0415

    import plotly.graph_objects as go  # noqa: PLC0415

    clusters = data["clusters"]
    coords = data["coords"]
    descriptions = data["descriptions"]

    real_clusters = [cid for cid in clusters if cid != "-1"]
    n = len(real_clusters)

    palette = []
    for i in range(n):
        h = i / n
        r, g, b = colorsys.hsv_to_rgb(h, 0.7, 0.9)
        palette.append(f"rgb({int(r * 255)},{int(g * 255)},{int(b * 255)})")

    label_colors = {cid: palette[i] for i, cid in enumerate(real_clusters)}
    label_colors["-1"] = "rgb(80,80,80)"

    fig = go.Figure()

    sorted_labels = sorted(real_clusters, key=lambda k: -len(clusters[k]["icons"]))
    if "-1" in clusters:
        sorted_labels.append("-1")

    for lid in sorted_labels:
        icons = clusters[lid]["icons"]
        theme = clusters[lid].get("theme") or f"Cluster {lid}"
        color = label_colors[lid]
        is_noise = lid == "-1"

        hover = [
            f"<b>{name}</b><br><i>{theme}</i><br><br>{descriptions.get(name, '')[:150]}"
            for name in icons
        ]

        fig.add_trace(
            go.Scatter(
                x=[coords[n][0] for n in icons],
                y=[coords[n][1] for n in icons],
                mode="markers",
                name=f"{theme} ({len(icons)})",
                marker={
                    "size": 3 if is_noise else 5,
                    "color": color,
                    "opacity": 0.3 if is_noise else 0.8,
                    "line": {"width": 0.5, "color": "white"},
                },
                text=hover,
                hoverinfo="text",
            )
        )

    fig.update_layout(
        title={
            "text": (
                "Lucide Icon Embedding Clusters \u2014 themes discovered via HDBSCAN"
            ),
            "font": {"size": 16},
        },
        width=1400,
        height=900,
        template="plotly_dark",
        legend={
            "title": "Discovered Themes",
            "font": {"size": 10},
            "itemsizing": "constant",
            "yanchor": "top",
            "y": 1,
            "xanchor": "left",
            "x": 1.02,
        },
        xaxis={"showgrid": False, "showticklabels": False, "title": ""},
        yaxis={"showgrid": False, "showticklabels": False, "title": ""},
        hovermode="closest",
    )

    fig.write_html(str(output_path), include_plotlyjs=True, full_html=True)
    size_mb = output_path.stat().st_size / (1024 * 1024)
    logger.info("Visualization written: %s (%.1f MB)", output_path, size_mb)
