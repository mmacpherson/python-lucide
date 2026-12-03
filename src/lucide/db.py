#!/usr/bin/env python3
"""Database utilities for working with the Lucide icons database."""

import contextlib
import importlib.resources
import logging
import os
import pathlib
import sqlite3
from collections.abc import Generator

logger = logging.getLogger(__name__)


def get_default_db_path() -> pathlib.Path:
    """Determines the default path for the Lucide icons database.

    The function looks for the database in the following locations (in order):
    1. The path specified in the LUCIDE_DB_PATH environment variable
    2. In the package data directory
    3. In the current working directory

    Returns:
        pathlib.Path: Where the database is expected to be. The file is not
        guaranteed to exist.
    """
    # First try environment variable
    if "LUCIDE_DB_PATH" in os.environ:
        return pathlib.Path(os.environ["LUCIDE_DB_PATH"])

    # Then try package data
    try:
        package_data = importlib.resources.files("lucide.data")
        db_file_path = package_data.joinpath("lucide-icons.db")
        # Convert to string and then to Path to handle Traversable objects
        db_path = pathlib.Path(str(db_file_path))
        if db_path.exists():
            return db_path
    except (ModuleNotFoundError, FileNotFoundError, ImportError):
        pass

    # Finally, look in current directory
    return pathlib.Path.cwd() / "lucide-icons.db"


def sqlite_ro_uri(db_path: pathlib.Path | str) -> str:
    """Build a read-only SQLite file URI that safely encodes path characters."""
    return f"{pathlib.Path(db_path).resolve().as_uri()}?mode=ro"


@contextlib.contextmanager
def get_db_connection(
    db_path: pathlib.Path | str | None = None,
) -> Generator[sqlite3.Connection | None, None, None]:
    """Provides a SQLite database connection as a context manager.

    Args:
        db_path: Path to the database file. If None, uses the default path.

    Yields:
        sqlite3.Connection or None: A database connection object or None if connection
        fails.

    Raises:
        sqlite3.Error: Errors from queries made inside the with-block propagate.
    """
    db_path = get_default_db_path() if db_path is None else pathlib.Path(db_path)

    if not db_path.exists():
        logger.error(f"Database file does not exist: {db_path}")
        yield None
        return

    # Only the connect is guarded: an error raised by the caller's with-body
    # must propagate, since a generator context manager cannot yield again.
    try:
        conn = sqlite3.connect(sqlite_ro_uri(db_path), uri=True)
    except sqlite3.Error as e:
        logger.error(f"Database connection error: {e}")
        logger.error(f"Database path: {db_path}")
        yield None
        return

    with contextlib.closing(conn):
        yield conn
