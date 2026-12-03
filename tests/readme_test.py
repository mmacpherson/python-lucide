import contextlib
import re
import sqlite3
from pathlib import Path

ROOT = Path(__file__).parent.parent
SQL_SOURCE = ROOT / "src" / "lucide" / "data" / "lucide-icons.sql"


def test_readme_icon_count_matches_sql_source():
    with contextlib.closing(sqlite3.connect(":memory:")) as conn:
        conn.executescript(SQL_SOURCE.read_text(encoding="utf-8"))
        (count,) = conn.execute("SELECT COUNT(*) FROM icons").fetchone()
    expected = f"Access {count // 100 * 100:,}+ Lucide icons"
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    found = re.findall(r"Access [0-9,]*\+ Lucide icons", readme)
    assert found == [expected], (
        f"README.md should say '{expected}' ({count} icons), found {found}"
    )
