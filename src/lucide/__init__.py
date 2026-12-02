"""python-lucide - A Python package for working with Lucide icons.

This package provides utilities for creating, accessing, and using Lucide
icons from a SQLite database.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("python-lucide")
except PackageNotFoundError:  # pragma: no cover -- uninstalled source checkout
    __version__ = "0.0.0+unknown"

from .core import create_placeholder_svg, get_icon_list, lucide_icon
from .db import get_db_connection, get_default_db_path
from .search import (
    SearchNotAvailableError,
    SearchResult,
    get_icon_description,
    search_available,
    search_icons,
)

__all__ = [
    "SearchNotAvailableError",
    "SearchResult",
    "create_placeholder_svg",
    "get_db_connection",
    "get_default_db_path",
    "get_icon_description",
    "get_icon_list",
    "lucide_icon",
    "search_available",
    "search_icons",
]
