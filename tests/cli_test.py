import contextlib
import json
import pathlib
import sqlite3
import subprocess
import sys
from unittest import mock

import numpy as np
import pytest

from lucide import cli, search
from lucide.config import (
    DEFAULT_SEARCH_MODEL_ID,
    EMBEDDING_MODELS,
    SEARCH_DB_SCHEMA_VERSION,
)


@pytest.fixture
def temp_output_path(tmp_path):
    """Create a temporary path for the output database."""
    return tmp_path / "test-output.db"


@pytest.mark.parametrize("included", [set(), {"square-bookmark"}, {"circle"}])
def test_database_build_preserves_upstream_alias_metadata(tmp_path, included):
    icons_dir = tmp_path / "icons"
    icons_dir.mkdir()
    for name in ("square-bookmark", "circle"):
        (icons_dir / f"{name}.svg").write_text(
            '<svg xmlns="http://www.w3.org/2000/svg"/>'
        )
    (icons_dir / "square-bookmark.json").write_text(
        json.dumps(
            {
                "aliases": [
                    "bookmark-square",
                    "bookmark-square",
                    {"name": "saved-square", "deprecated": False},
                    {
                        "name": "album",
                        "deprecated": True,
                        "deprecationReason": "alias.name",
                    },
                ]
            }
        )
    )
    output = tmp_path / "icons.db"
    assert cli._create_database(output, icons_dir, included, tag="test")
    with contextlib.closing(sqlite3.connect(output)) as conn, conn:
        rows = conn.execute(
            "SELECT name, alias, deprecated, deprecation_reason "
            "FROM icon_aliases ORDER BY alias"
        ).fetchall()
        expected = (
            []
            if included == {"circle"}
            else [
                ("square-bookmark", "album", 1, "alias.name"),
                ("square-bookmark", "bookmark-square", 0, ""),
                ("square-bookmark", "saved-square", 0, ""),
            ]
        )
        assert rows == expected
        assert conn.execute("PRAGMA integrity_check").fetchone() == ("ok",)


def test_database_build_rejects_ambiguous_aliases(tmp_path, caplog):
    icons_dir = tmp_path / "icons"
    icons_dir.mkdir()
    for name in ("circle", "square"):
        (icons_dir / f"{name}.svg").write_text(
            '<svg xmlns="http://www.w3.org/2000/svg"/>'
        )
        (icons_dir / f"{name}.json").write_text(
            json.dumps({"aliases": ["shared-alias"]})
        )
    assert not cli._create_database(tmp_path / "icons.db", icons_dir, set())
    assert "UNIQUE constraint failed: icon_aliases.alias" in caplog.text


def _write_lucide_checkout(
    root: pathlib.Path, icons: dict, groups: dict
) -> pathlib.Path:
    icons_dir = root / "icons"
    icons_dir.mkdir()
    for name, metadata in icons.items():
        (icons_dir / f"{name}.svg").write_text(
            '<svg xmlns="http://www.w3.org/2000/svg"/>'
        )
        (icons_dir / f"{name}.json").write_text(json.dumps(metadata))
    if groups:
        groups_dir = root / "groups"
        groups_dir.mkdir()
        for name, tags in groups.items():
            (groups_dir / f"{name}.json").write_text(
                json.dumps({"description": name, "tags": tags})
            )
    return icons_dir


def test_resolve_metadata_directives_expands_in_place():
    metadata = {
        "wifi": {"tags": ["connection", "$group:signal"], "categories": ["devices"]},
        "wifi-low": {"tags": ["$extends:wifi"], "categories": ["$extends:wifi"]},
        "wifi-off": {
            "tags": ["disabled", "$extends:wifi-low", "signal"],
            "categories": ["$extends:wifi", "connectivity"],
            "aliases": ["wifi-disabled"],
        },
    }
    groups = {"signal": ["signal", "network"]}

    resolved = cli.resolve_metadata_directives(metadata, groups)

    assert resolved["wifi"]["tags"] == ["connection", "signal", "network"]
    assert resolved["wifi-low"]["tags"] == ["connection", "signal", "network"]
    assert resolved["wifi-low"]["categories"] == ["devices"]
    # Order follows marker position; duplicates keep the first occurrence.
    assert resolved["wifi-off"]["tags"] == [
        "disabled",
        "connection",
        "signal",
        "network",
    ]
    assert resolved["wifi-off"]["categories"] == ["devices", "connectivity"]
    assert resolved["wifi-off"]["aliases"] == ["wifi-disabled"]
    assert metadata["wifi-low"]["tags"] == ["$extends:wifi"]


@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        ({"a": {"tags": ["$extends:missing"]}}, "unknown icon 'missing'"),
        ({"a": {"tags": ["$group:missing"]}}, "unknown group 'missing'"),
        ({"a": {"categories": ["$group:g"]}}, "only allowed in tags"),
        (
            {"a": {"tags": ["$extends:b"]}, "b": {"tags": ["$extends:a"]}},
            "Circular",
        ),
        ({"a": {"tags": ["$extends:a"]}}, "Circular"),
    ],
)
def test_resolve_metadata_directives_rejects_bad_references(metadata, message):
    with pytest.raises(ValueError, match=message):
        cli.resolve_metadata_directives(metadata, {"g": ["x"]})


@pytest.mark.parametrize("included", [set(), {"wifi-low"}])
def test_database_build_resolves_directives(tmp_path, included):
    icons_dir = _write_lucide_checkout(
        tmp_path,
        {
            "wifi": {"tags": ["$group:signal", "wireless"], "categories": ["net"]},
            "wifi-low": {"tags": ["$extends:wifi"], "categories": ["$extends:wifi"]},
        },
        {"signal": ["signal", "network"]},
    )
    output = tmp_path / "icons.db"
    assert cli._create_database(output, icons_dir, included, tag="test")
    with contextlib.closing(sqlite3.connect(output)) as conn:
        tags = conn.execute(
            "SELECT tag FROM icon_tags WHERE name = 'wifi-low' ORDER BY tag"
        ).fetchall()
        categories = conn.execute(
            "SELECT category FROM icon_categories WHERE name = 'wifi-low'"
        ).fetchall()
    assert tags == [("network",), ("signal",), ("wireless",)]
    assert categories == [("net",)]


def test_database_build_fails_on_unresolvable_directive(tmp_path, caplog):
    icons_dir = _write_lucide_checkout(
        tmp_path, {"wifi-low": {"tags": ["$extends:wifi"]}}, {}
    )
    assert not cli._create_database(tmp_path / "icons.db", icons_dir, set())
    assert "unknown icon 'wifi'" in caplog.text


def test_bundled_icon_sql_has_no_unresolved_directives():
    sql_source = (
        pathlib.Path(cli.__file__).parent / "data" / "lucide-icons.sql"
    ).read_text(encoding="utf-8")
    with contextlib.closing(sqlite3.connect(":memory:")) as conn:
        conn.executescript(sql_source)
        leftovers = conn.execute(
            # Upstream markers are "$" + a letter; a bare "$" tag is real data.
            "SELECT name, tag FROM icon_tags WHERE tag GLOB '$[a-zA-Z]*'"
            " UNION ALL "
            "SELECT name, category FROM icon_categories"
            " WHERE category GLOB '$[a-zA-Z]*'"
        ).fetchall()
        tagless = conn.execute(
            "SELECT COUNT(*) FROM icons WHERE name NOT IN (SELECT name FROM icon_tags)"
        ).fetchone()[0]
    assert leftovers == []
    assert tagless == 0


def test_download_and_build_db_basic(temp_output_path):
    """Test basic functionality of the download_and_build_db function."""
    with (
        mock.patch("subprocess.run") as mock_run,
        mock.patch("pathlib.Path.exists", return_value=True),
        mock.patch("sqlite3.connect") as mock_connect,
        mock.patch("pathlib.Path.glob") as mock_glob,
        mock.patch("builtins.open", mock.mock_open(read_data="<svg></svg>")),
    ):
        mock_glob.return_value = [
            pathlib.Path("icons/home.svg"),
            pathlib.Path("icons/settings.svg"),
        ]

        mock_conn = mock.MagicMock()
        mock_cursor = mock.MagicMock()
        mock_connect.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor
        mock_cursor.fetchall.return_value = [("home",), ("settings",)]

        result = cli.download_and_build_db(
            output_path=temp_output_path, tag="test-tag", verbose=True
        )

        mock_run.assert_called_once()
        git_args = mock_run.call_args.args[0]
        assert "git" in git_args
        assert "clone" in git_args
        assert "--branch=test-tag" in git_args

        assert mock_connect.called
        assert mock_cursor.execute.called
        assert result == temp_output_path


def test_download_and_build_db_with_icon_list(temp_output_path):
    """Test building a database with a specific list of icons."""
    with (
        mock.patch("subprocess.run") as mock_run,
        mock.patch("pathlib.Path.exists", return_value=True),
        mock.patch("sqlite3.connect") as mock_connect,
        mock.patch("pathlib.Path.glob") as mock_glob,
        mock.patch("builtins.open", mock.mock_open(read_data="<svg></svg>")),
    ):
        mock_glob.return_value = [
            pathlib.Path("icons/home.svg"),
            pathlib.Path("icons/settings.svg"),
            pathlib.Path("icons/user.svg"),
        ]

        mock_conn = mock.MagicMock()
        mock_cursor = mock.MagicMock()
        mock_connect.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor
        mock_cursor.fetchall.return_value = [("home",)]

        result = cli.download_and_build_db(
            output_path=temp_output_path,
            tag="test-tag",
            icon_list=["home"],
            verbose=True,
        )

        assert mock_run.called
        assert mock_connect.called

        insert_calls = [
            call
            for call in mock_cursor.execute.mock_calls
            if "INSERT INTO" in str(call)
        ]
        assert len(insert_calls) > 0
        assert result == temp_output_path


def test_download_and_build_db_git_failure(temp_output_path):
    """Test behavior when git clone fails."""
    with mock.patch(
        "subprocess.run",
        side_effect=subprocess.CalledProcessError(1, "git", stderr=b"error"),
    ):
        result = cli.download_and_build_db(output_path=temp_output_path, tag="test-tag")
        assert result is None


class TestMainSubcommands:
    def test_no_command_returns_error(self):
        with mock.patch("sys.argv", ["lucide"]):
            result = cli.main()
        assert result == 1

    def test_db_subcommand(self):
        with mock.patch("lucide.cli.download_and_build_db") as mock_build:
            mock_build.return_value = pathlib.Path("test.db")
            with mock.patch(
                "sys.argv",
                ["lucide", "db", "-o", "test.db", "-t", "test-tag", "-v"],
            ):
                result = cli.main()

            mock_build.assert_called_once_with(
                output_path="test.db",
                tag="test-tag",
                icon_list=None,
                icon_file=None,
                verbose=True,
            )
            assert result == 0

    def test_db_subcommand_with_icons(self):
        with mock.patch("lucide.cli.download_and_build_db") as mock_build:
            mock_build.return_value = pathlib.Path("test.db")
            with mock.patch(
                "sys.argv",
                ["lucide", "db", "-o", "test.db", "-i", "heart,star"],
            ):
                result = cli.main()

            mock_build.assert_called_once()
            call_kwargs = mock_build.call_args.kwargs
            assert call_kwargs["icon_list"] == ["heart", "star"]
            assert result == 0

    def test_version_subcommand(self):
        with mock.patch(
            "lucide.dev_utils.print_version_status", return_value=0
        ) as mock_version:
            with mock.patch("sys.argv", ["lucide", "version"]):
                result = cli.main()
            mock_version.assert_called_once()
            assert result == 0

    def test_legacy_lucide_db_alias(self):
        with mock.patch("lucide.cli.download_and_build_db") as mock_build:
            mock_build.return_value = pathlib.Path("test.db")
            with mock.patch("sys.argv", ["lucide-db", "-o", "test.db", "-v"]):
                result = cli.main_legacy_db()

            mock_build.assert_called_once()
            assert result == 0

    def test_search_subcommand(self, tmp_path):
        dim = EMBEDDING_MODELS[DEFAULT_SEARCH_MODEL_ID].dim
        search_db = tmp_path / "test-search.db"
        conn = sqlite3.connect(search_db)
        conn.execute(
            "CREATE TABLE icon_descriptions"
            " (name TEXT PRIMARY KEY, description TEXT, model TEXT)"
        )
        conn.execute(
            "CREATE TABLE icon_embeddings"
            " (name TEXT, embedding BLOB, model TEXT, PRIMARY KEY (name, model))"
        )
        conn.execute(
            "CREATE TABLE icon_clusters (name TEXT, cluster_id INTEGER, theme TEXT)"
        )
        conn.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)")
        rng = np.random.default_rng(42)
        emb = rng.standard_normal(dim).astype(np.float32)
        conn.execute(
            "INSERT INTO icon_descriptions VALUES (?, ?, ?)",
            ("heart", "A heart icon", "test"),
        )
        conn.execute(
            "INSERT INTO icon_embeddings VALUES (?, ?, ?)",
            ("heart", emb.tobytes(), DEFAULT_SEARCH_MODEL_ID),
        )
        conn.execute("INSERT INTO metadata VALUES ('version', 'test')")
        conn.execute(
            "INSERT INTO metadata VALUES ('schema_version', ?)",
            (str(SEARCH_DB_SCHEMA_VERSION),),
        )
        conn.commit()
        conn.close()

        class FakeEmbedder:
            def embed(self, texts):
                for _ in texts:
                    yield rng.standard_normal(dim).astype(np.float32)

        search._search_indexes.clear()
        search._embedder_instances[DEFAULT_SEARCH_MODEL_ID] = FakeEmbedder()
        try:
            with (
                mock.patch.dict("sys.modules", {"candle_embed": mock.MagicMock()}),
                mock.patch(
                    "sys.argv",
                    ["lucide", "search", "love", "--search-db", str(search_db)],
                ),
            ):
                result = cli.main()
        finally:
            search._embedder_instances.clear()
            search._search_indexes.clear()
        assert result == 0

    def test_search_subcommand_no_db(self, monkeypatch, capsys):
        monkeypatch.delenv("LUCIDE_SEARCH_DB_PATH", raising=False)
        search._search_indexes.clear()
        search._embedder_instances.clear()

        with mock.patch(
            "sys.argv",
            [
                "lucide",
                "search",
                "love",
                "--search-db",
                "/nonexistent/search.db",
            ],
        ):
            result = cli.main()
        assert result == 1
        out, err = capsys.readouterr()
        assert out == ""
        assert "Error: Search database /nonexistent/search.db not found" in err
        assert "downloading" not in err

    RESULTS = (search.SearchResult("heart", 0.91, "A heart shape."),)

    def test_results_are_plain_when_piped(self, capsys, monkeypatch):
        monkeypatch.delenv("NO_COLOR", raising=False)
        graphics = mock.Mock(return_value=(True, None))
        monkeypatch.setattr(cli, "_graphics_support", graphics)
        cli._print_search_results(list(self.RESULTS), verbose=True)
        out = capsys.readouterr().out
        assert out == "  heart  91%\n    A heart shape.\n"
        graphics.assert_not_called()

    @pytest.mark.parametrize(("no_color", "coloured"), [(None, True), ("1", False)])
    def test_results_colour_on_tty_unless_no_color(
        self, capsys, monkeypatch, no_color, coloured
    ):
        if no_color is None:
            monkeypatch.delenv("NO_COLOR", raising=False)
        else:
            monkeypatch.setenv("NO_COLOR", no_color)
        monkeypatch.setattr(cli, "_graphics_support", lambda: (False, None))
        monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
        cli._print_search_results(list(self.RESULTS), verbose=False)
        out = capsys.readouterr().out
        assert ("\033[" in out) is coloured
        assert "heart" in out


class TestInlineIcons:
    GRAPHICS_ENV_VARS = (
        "TERM_PROGRAM",
        "GHOSTTY_RESOURCES_DIR",
        "KITTY_WINDOW_ID",
        "TERM",
        "TMUX",
    )

    @pytest.fixture(autouse=True)
    def clean_env(self, monkeypatch):
        for var in self.GRAPHICS_ENV_VARS:
            monkeypatch.delenv(var, raising=False)

    def test_plain_terminal_no_icons_no_tip(self, monkeypatch):
        monkeypatch.setenv("TERM", "xterm-256color")
        show, tip = cli._graphics_support()
        assert show is False
        assert tip is None

    def test_ghostty_enables_icons(self, monkeypatch):
        monkeypatch.setenv("GHOSTTY_RESOURCES_DIR", "/usr/share/ghostty")
        show, tip = cli._graphics_support()
        assert show is True
        assert tip is None

    def test_tmux_without_passthrough_tips_instead(self, monkeypatch):
        monkeypatch.setenv("GHOSTTY_RESOURCES_DIR", "/usr/share/ghostty")
        monkeypatch.setenv("TMUX", "/tmp/tmux-1000/default,1234,0")
        with mock.patch.object(cli, "_tmux_allows_passthrough", return_value=False):
            show, tip = cli._graphics_support()
        assert show is False
        assert tip is not None
        assert "allow-passthrough" in tip

    def test_tmux_with_passthrough_enables_icons(self, monkeypatch):
        monkeypatch.setenv("GHOSTTY_RESOURCES_DIR", "/usr/share/ghostty")
        monkeypatch.setenv("TMUX", "/tmp/tmux-1000/default,1234,0")
        with mock.patch.object(cli, "_tmux_allows_passthrough", return_value=True):
            show, tip = cli._graphics_support()
        assert show is True
        assert tip is None

    def test_missing_cairosvg_tips_instead(self, monkeypatch):
        monkeypatch.setenv("GHOSTTY_RESOURCES_DIR", "/usr/share/ghostty")
        with mock.patch.dict("sys.modules", {"cairosvg": None}):
            show, tip = cli._graphics_support()
        assert show is False
        assert tip is not None
        assert "cairosvg" in tip

    def test_tmux_passthrough_query_handles_missing_tmux(self):
        with mock.patch.object(cli.subprocess, "run", side_effect=FileNotFoundError):
            assert cli._tmux_allows_passthrough() is False

    SVG = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<circle cx="12" cy="12" r="9" stroke="black" fill="none"/></svg>'
    )

    def test_image_escape_bare(self, capfd):
        pytest.importorskip("cairosvg")
        assert cli._display_kitty_image(self.SVG) is True
        out = capfd.readouterr().out
        assert out.startswith("\033_G")
        assert out.endswith("\033\\")
        assert "C=1" in out and "r=1,c=2" in out

    def test_image_escape_tmux_passthrough(self, capfd, monkeypatch):
        pytest.importorskip("cairosvg")
        monkeypatch.setenv("TMUX", "/tmp/tmux-1000/default,1234,0")
        assert cli._display_kitty_image(self.SVG) is True
        out = capfd.readouterr().out
        assert out.startswith("\033Ptmux;")
        assert out.endswith("\033\\")
        body = out[len("\033Ptmux;") : -2]
        # Inside the passthrough envelope every ESC must be doubled
        i = 0
        while i < len(body):
            if body[i] == "\033":
                assert body[i + 1] == "\033"
                i += 2
            else:
                i += 1

    def test_missing_cairosvg_returns_false(self):
        with mock.patch.dict("sys.modules", {"cairosvg": None}):
            assert cli._display_kitty_image(self.SVG) is False

    def test_broken_native_cairo_tips_system_library(self, monkeypatch):
        import builtins  # noqa: PLC0415

        monkeypatch.setenv("GHOSTTY_RESOURCES_DIR", "/usr/share/ghostty")
        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            # cairocffi raises OSError from dlopen when libcairo is absent
            if name == "cairosvg":
                raise OSError("no library called 'cairo-2' was found")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        show, tip = cli._graphics_support()
        assert show is False
        assert tip is not None
        assert "cairo system library" in tip


@pytest.mark.parametrize("exit_code", [0, 1])
def test_cmd_version_propagates_exit_code(exit_code):
    """`lucide version` should return the exit code from print_version_status()."""
    with mock.patch("lucide.dev_utils.print_version_status", return_value=exit_code):
        assert cli._cmd_version(mock.MagicMock()) == exit_code
