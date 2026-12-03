import contextlib
import io
import json
import sqlite3
import urllib.error
from datetime import datetime, timedelta

import pytest

from lucide import dev_utils
from lucide.config import DEFAULT_LUCIDE_TAG


def make_db(path, metadata=None, icons=()):
    with contextlib.closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE icons (name TEXT PRIMARY KEY, svg TEXT)")
        conn.executemany(
            "INSERT INTO icons VALUES (?, '<svg/>')", [(n,) for n in icons]
        )
        if metadata is not None:
            conn.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)")
            conn.executemany("INSERT INTO metadata VALUES (?, ?)", metadata.items())
    return path


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*_args, **_kwargs):
        raise urllib.error.URLError("network disabled in tests")

    monkeypatch.setattr(dev_utils.urllib.request, "urlopen", refuse)


@pytest.fixture
def db_path(tmp_path, monkeypatch):
    path = tmp_path / "icons.db"
    monkeypatch.setenv("LUCIDE_DB_PATH", str(path))
    return path


def fake_github(monkeypatch, body: bytes):
    monkeypatch.setattr(
        dev_utils.urllib.request, "urlopen", lambda *_a, **_k: io.BytesIO(body)
    )


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (json.dumps({"tag_name": "9.9.9"}).encode(), "9.9.9"),
        (json.dumps({"tag_name": 7}).encode(), None),
        (b"{}", None),
        (b"not json", None),
    ],
)
def test_get_latest_lucide_version(monkeypatch, body, expected):
    fake_github(monkeypatch, body)
    assert dev_utils.get_latest_lucide_version() == expected


def test_get_latest_lucide_version_offline():
    assert dev_utils.get_latest_lucide_version() is None


def test_database_metadata_reads_version_and_timestamp(db_path):
    make_db(db_path, {"version": "1.2.3", "created_at": "2020-01-02T03:04:05"})
    assert dev_utils.get_database_metadata() == ("1.2.3", datetime(2020, 1, 2, 3, 4, 5))


@pytest.mark.parametrize(
    "metadata", [None, {"version": "1.2.3"}, {"created_at": "garbage"}]
)
def test_database_metadata_falls_back_to_file_time(db_path, metadata):
    make_db(db_path, metadata)
    version, created_at = dev_utils.get_database_metadata()
    assert version == (metadata or {}).get("version")
    assert created_at == datetime.fromtimestamp(db_path.stat().st_mtime)


def test_database_metadata_missing_or_corrupt(db_path):
    assert dev_utils.get_database_metadata() == (None, None)
    db_path.write_bytes(b"this is not a database" * 100)
    assert dev_utils.get_database_metadata() == (None, None)


@pytest.mark.parametrize(
    "read", [dev_utils.get_database_metadata, dev_utils.get_icon_count_from_db]
)
def test_database_readers_close_their_connections(db_path, monkeypatch, read):
    make_db(db_path, {"version": "1.2.3"})
    opened = []
    real_connect = sqlite3.connect

    def tracking_connect(*args, **kwargs):
        opened.append(real_connect(*args, **kwargs))
        return opened[-1]

    monkeypatch.setattr(dev_utils.sqlite3, "connect", tracking_connect)
    read()
    (conn,) = opened
    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT 1")


def test_icon_count(db_path, tmp_path):
    assert dev_utils.get_icon_count_from_db() == 0
    make_db(db_path, icons=("a", "b"))
    assert dev_utils.get_icon_count_from_db() == 2
    assert dev_utils.get_icon_count_from_db(str(db_path)) == 2
    corrupt = tmp_path / "corrupt.db"
    corrupt.write_bytes(b"nope" * 100)
    assert dev_utils.get_icon_count_from_db(corrupt) == 0


def current_metadata(**overrides):
    created = (datetime.now() + timedelta(days=1)).isoformat()
    return {"version": DEFAULT_LUCIDE_TAG, "created_at": created} | overrides


@pytest.mark.parametrize(
    ("metadata", "needs_update", "expected"),
    [
        (current_metadata(), False, "up to date"),
        (current_metadata(version="0.0.1"), True, "doesn't match config"),
        ({"created_at": current_metadata()["created_at"]}, False, "version unknown"),
        (current_metadata(created_at="2000-01-01T00:00:00"), True, "modified after"),
    ],
)
def test_check_version_status(db_path, metadata, needs_update, expected):
    make_db(db_path, metadata)
    status = dev_utils.check_version_status()
    assert status.database_exists
    assert status.needs_update is needs_update
    assert any(expected in rec for rec in status.recommendations)


@pytest.mark.parametrize(
    ("metadata", "latest", "exit_code", "marks"),
    [
        (current_metadata(), DEFAULT_LUCIDE_TAG, 0, ["✅"]),
        (current_metadata(), "999.0.0", 0, ["⚠️"]),
        (current_metadata(version="0.0.1"), "999.0.0", 1, ["⚠️", "⚠️"]),
        (None, None, 1, ["⚠️"]),
    ],
)
def test_print_version_status(  # noqa: PLR0913, PLR0917 -- pytest fixtures
    db_path, monkeypatch, capsys, metadata, latest, exit_code, marks
):
    if metadata is not None:
        make_db(db_path, metadata)
    if latest is not None:
        fake_github(monkeypatch, json.dumps({"tag_name": latest}).encode())

    assert dev_utils.print_version_status() == exit_code

    output = capsys.readouterr().out
    recommendations = output.split("💡 Recommendations")[1].splitlines()[2:]
    assert [line.split()[0] for line in recommendations] == marks
    assert ("Unable to fetch" in output) is (latest is None)
    assert ("❌ No" in output) is (metadata is None)
