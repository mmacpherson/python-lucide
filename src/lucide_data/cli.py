"""Command line for the maintainer-only search-data pipeline.

Run as ``python -m lucide_data <command>`` (or through the Makefile)::

    describe      Describe new or stale icons with a VLM (Gemini; paid)
    build-search  Embed, place new icons on the map, build the search DB
    cluster       Re-fit the cluster layout and rename clusters (Gemini; paid)
    data check    Report the state of the search data (read-only)

Paid steps run only with ``--allow-paid``.
"""

import argparse
import json
import logging
import pathlib
import sys

from lucide.cli import _resolve_icons_db, _setup_logging

logger = logging.getLogger(__name__)

# Exit statuses shared by the search-data commands (documented in --help)
EXIT_OK = 0
EXIT_FAILED = 1
EXIT_NEEDS_PAID_FLAG = 2

_DESCRIBE_EPILOG = (
    "Without --allow-paid, reports what it would describe and exits 0, so"
    " `make search-data` can run without a key. Exit status: 0 success or dry"
    " run; 1 failure or incomplete result."
)
_CLUSTER_EPILOG = (
    "Exit status: 0 success; 1 failure, incomplete result, or a cluster left"
    " with a placeholder name; 2 --allow-paid was not given."
)


def _data_paths(
    args: argparse.Namespace,
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path] | None:
    """Resolve the icons DB, descriptions JSONL and clusters JSON paths."""
    icons_db = _resolve_icons_db(args.icons_db)
    if icons_db is None:
        return None
    data_dir = icons_db.parent
    descriptions = pathlib.Path(
        args.descriptions_file or data_dir / "gemini-icon-descriptions.jsonl"
    )
    clusters = pathlib.Path(
        args.clusters_file or data_dir / "lucide-icon-clusters.json"
    )
    return icons_db, descriptions, clusters


def _report_error(e: Exception, verbose: bool) -> int:
    print(f"Error: {e}", file=sys.stderr)
    if verbose:
        logger.error("Traceback for the error above", exc_info=e)
    else:
        print("Run with --verbose for more details.", file=sys.stderr)
    return EXIT_FAILED


def _cmd_describe(args: argparse.Namespace) -> int:
    """Handle ``describe``: a dry run unless ``--allow-paid``."""
    from collections import Counter  # noqa: PLC0415

    from .build_search import description_plan, generate_descriptions  # noqa: PLC0415

    _setup_logging(args.verbose)
    paths = _data_paths(args)
    if paths is None:
        return EXIT_FAILED
    icons_db, descriptions, _ = paths

    if not args.allow_paid:
        statuses, _, _ = description_plan(icons_db, descriptions)
        counts = Counter(statuses.values())
        todo = (
            len(statuses)
            if args.no_incremental
            else counts["missing"] + counts["stale"]
        )
        print(
            ", ".join(
                f"{counts[k]} {k}" for k in ("current", "legacy", "stale", "missing")
            )
        )
        print(
            f"Would describe {todo} icons with Gemini (paid);"
            " rerun with --allow-paid to do it."
        )
        return EXIT_OK

    try:
        count = generate_descriptions(
            icons_db,
            descriptions,
            api_key=args.gemini_api_key,
            incremental=not args.no_incremental,
            verbose=args.verbose,
        )
    except Exception as e:
        return _report_error(e, args.verbose)
    print(f"Generated {count} descriptions → {descriptions}")
    return EXIT_OK


def _cmd_build_search(args: argparse.Namespace) -> int:
    """Handle ``build-search``: embed, place new icons, write the DB."""
    from .build_search import build_search_db  # noqa: PLC0415

    _setup_logging(args.verbose)
    paths = _data_paths(args)
    if paths is None:
        return EXIT_FAILED
    icons_db, descriptions, clusters = paths
    search_db = pathlib.Path(args.output or descriptions.parent / "lucide-search.db")

    try:
        result = build_search_db(
            descriptions,
            search_db,
            clusters,
            icons_db_path=icons_db,
            verbose=args.verbose,
        )
    except Exception as e:
        return _report_error(e, args.verbose)
    if result.placed:
        print(f"Placed {len(result.placed)} new icons into the layout → {clusters}")
    print(f"Search DB built → {search_db}")
    return EXIT_OK


def _cmd_cluster(args: argparse.Namespace) -> int:
    """Handle ``cluster``: full re-fit and rename (paid)."""
    from .build_clusters import build_cluster_visualization  # noqa: PLC0415
    from .build_search import build_search_db  # noqa: PLC0415

    _setup_logging(args.verbose)
    if not args.allow_paid:
        print(
            "cluster re-fits the layout and names every cluster with Gemini"
            " (paid). Rerun with --allow-paid. New icons are placed for free"
            " by: python -m lucide_data build-search",
            file=sys.stderr,
        )
        return EXIT_NEEDS_PAID_FLAG
    paths = _data_paths(args)
    if paths is None:
        return EXIT_FAILED
    icons_db, descriptions, clusters = paths
    search_db = pathlib.Path(args.output or descriptions.parent / "lucide-search.db")

    try:
        result = build_search_db(
            descriptions,
            search_db,
            clusters,
            icons_db_path=icons_db,
            recluster=True,
            api_key=args.gemini_api_key,
            min_cluster_size=args.min_cluster_size,
            verbose=args.verbose,
        )
        if args.html:
            build_cluster_visualization(result.cluster_data, pathlib.Path(args.html))
            print(f"Visualization → {args.html}")
    except Exception as e:
        return _report_error(e, args.verbose)

    data = result.cluster_data
    summary = {
        "clusters": sum(1 for cid in data["clusters"] if cid != "-1"),
        "unclustered": len(data["clusters"].get("-1", {}).get("icons", [])),
        "placeholders": result.placeholders,
        "changes": result.theme_changes,
    }
    if args.summary_json:
        pathlib.Path(args.summary_json).write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
        )
    print(f"Clusters saved → {clusters}; search DB built → {search_db}")
    if result.placeholders:
        print(
            f"Error: {len(result.placeholders)} clusters fell back to a placeholder"
            f" name: {', '.join(result.placeholders)}",
            file=sys.stderr,
        )
        return EXIT_FAILED
    return EXIT_OK


def _cmd_data(args: argparse.Namespace) -> int:
    """Handle ``data check`` (read-only, never calls an API)."""
    from .build_search import check_search_data  # noqa: PLC0415

    _setup_logging(args.verbose)
    paths = _data_paths(args)
    if paths is None:
        return EXIT_FAILED
    icons_db, descriptions, clusters = paths
    search_db = pathlib.Path(args.search_db) if args.search_db else None

    report = check_search_data(
        icons_db,
        descriptions,
        clusters,
        search_db_path=search_db,
        allow_stale=args.allow_stale,
    )
    if args.json:
        print(json.dumps(report.as_dict(), indent=2))
    else:
        counts = report.descriptions
        print(f"Icons: {report.icons}")
        print(
            "Descriptions: "
            + ", ".join(f"{counts[k]} {k}" for k in counts)
            + f" ({report.orphaned} orphaned, {report.duplicate_lines} duplicate lines)"
        )
        fitted = "stored fit" if report.layout_fitted else "no stored fit"
        print(f"Layout: {report.placed} icons placed since the last fit ({fitted})")
        for problem in report.problems:
            print(f"Problem: {problem}")
        print("OK" if not report.problems else f"{len(report.problems)} problems")
    if report.problems and not args.report_only:
        return EXIT_FAILED
    return EXIT_OK


def _add_data_path_args(
    parser: argparse.ArgumentParser, *, descriptions: bool = False
) -> None:
    """Add the data-file options shared by the search-data commands."""
    parser.add_argument(
        "--icons-db",
        help="Icons database (auto-detected if omitted)",
        default=None,
    )
    if descriptions:
        parser.add_argument(
            "--descriptions-file",
            help="Descriptions JSONL (default: alongside the icons DB)",
            default=None,
        )
    parser.add_argument(
        "--clusters-file",
        help="Cluster layout JSON (default: alongside the icons DB)",
        default=None,
    )


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run one search-data command."""
    parser = argparse.ArgumentParser(
        prog="python -m lucide_data",
        description="Maintainer-only search-data pipeline for python-lucide",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # -- describe --------------------------------------------------
    desc_parser = subparsers.add_parser(
        "describe",
        help="Generate icon descriptions via VLM (Gemini; dry run by default)",
        epilog=_DESCRIBE_EPILOG,
    )
    _add_data_path_args(desc_parser)
    desc_parser.add_argument(
        "-o",
        "--output",
        # The name the other commands use for the same file
        "--descriptions-file",
        dest="descriptions_file",
        help="Descriptions JSONL (default: alongside the icons DB)",
        default=None,
    )
    desc_parser.add_argument(
        "--allow-paid",
        action="store_true",
        help="Actually call Gemini; without it, only report what would run",
    )
    desc_parser.add_argument(
        "--gemini-api-key",
        help="Gemini API key (or set GEMINI_API_KEY env var)",
        default=None,
    )
    desc_parser.add_argument(
        "--no-incremental",
        action="store_true",
        help="Regenerate all descriptions, not just missing or stale ones",
    )
    desc_parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable verbose output"
    )

    # -- build-search ----------------------------------------------
    build_parser = subparsers.add_parser(
        "build-search",
        help="Embed descriptions, place new icons on the map, build the search DB",
        epilog="Exit status: 0 success; 1 failure. Never calls a paid API.",
    )
    _add_data_path_args(build_parser, descriptions=True)
    build_parser.add_argument(
        "-o", "--output", help="Output path for the search database", default=None
    )
    build_parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable verbose output"
    )

    # -- cluster ---------------------------------------------------
    cluster_parser = subparsers.add_parser(
        "cluster",
        help="Re-fit the cluster layout and rename every cluster (Gemini, paid)",
        epilog=_CLUSTER_EPILOG,
    )
    _add_data_path_args(cluster_parser, descriptions=True)
    cluster_parser.add_argument(
        "--allow-paid",
        action="store_true",
        help="Required: naming calls Gemini",
    )
    cluster_parser.add_argument(
        "-o", "--output", help="Output path for the search database", default=None
    )
    cluster_parser.add_argument(
        "--summary-json",
        help="Write old -> new theme names (matched by membership overlap) here",
        default=None,
    )
    cluster_parser.add_argument(
        "--html",
        help="Also generate an interactive HTML visualization",
        default=None,
    )
    cluster_parser.add_argument(
        "--min-cluster-size",
        type=int,
        default=5,
        help="Minimum icons to form a cluster",
    )
    cluster_parser.add_argument(
        "--gemini-api-key",
        help="Gemini API key for cluster naming (or set GEMINI_API_KEY)",
        default=None,
    )
    cluster_parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable verbose output"
    )

    # -- data check ------------------------------------------------
    data_parser = subparsers.add_parser(
        "data", help="Inspect the search data (read-only)"
    )
    data_sub = data_parser.add_subparsers(dest="data_command", required=True)
    check_parser = data_sub.add_parser(
        "check",
        help="Report missing, stale, failed and legacy records and layout coverage",
        epilog="Exit status: 0 nothing blocks publishing (or --report-only);"
        " 1 problems found. Never calls a paid API.",
    )
    _add_data_path_args(check_parser, descriptions=True)
    check_parser.add_argument(
        "--search-db",
        help="Also verify this built search database",
        default=None,
    )
    check_parser.add_argument(
        "--allow-stale",
        action="store_true",
        help="Don't count stale descriptions as problems",
    )
    check_parser.add_argument(
        "--report-only",
        action="store_true",
        help="Always exit 0; just report",
    )
    check_parser.add_argument(
        "--json", action="store_true", help="Print the report as JSON"
    )
    check_parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable verbose output"
    )

    args = parser.parse_args(argv)
    handlers = {
        "describe": _cmd_describe,
        "build-search": _cmd_build_search,
        "cluster": _cmd_cluster,
        "data": _cmd_data,
    }
    return handlers[args.command](args)
