"""Structural checks on the committed data files.

These catch corruption only. Missing or outdated descriptions and unplaced
icons must pass: the weekly update lands new icons even without a Gemini key.
Freshness is the release gate's job.
"""

import contextlib
import json
import math
import sqlite3
from collections import Counter
from pathlib import Path

import pytest

from build_support import SQL_SOURCE, restore_database
from lucide_data.build_search import DescriptionRecord

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "lucide" / "data"
DESCRIPTIONS = DATA_DIR / "gemini-icon-descriptions.jsonl"
CLUSTERS = DATA_DIR / "lucide-icon-clusters.json"
NOISE_ID = "-1"


def strict_loads(text: str):
    """Parse JSON, rejecting the duplicate keys ``json.loads`` silently drops."""

    def unique_keys(pairs):
        repeated = [k for k, n in Counter(k for k, _ in pairs).items() if n > 1]
        if repeated:
            raise ValueError(f"duplicate keys {repeated}")
        return dict(pairs)

    return json.loads(text, object_pairs_hook=unique_keys)


def description_problems(text: str) -> list[str]:
    required = DescriptionRecord.__required_keys__
    known = required | DescriptionRecord.__optional_keys__
    problems, seen = [], set()
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = strict_loads(line)
        except ValueError as e:
            problems.append(f"line {number}: {e}")
            continue
        if not isinstance(record, dict):
            problems.append(f"line {number}: not an object")
            continue
        if unknown := sorted(record.keys() - known):
            problems.append(f"line {number}: unknown fields {unknown}")
        if missing := sorted(required - record.keys()):
            problems.append(f"line {number}: missing fields {missing}")
        for key in ("name", "description"):
            if not (isinstance(record.get(key), str) and record[key].strip()):
                problems.append(f"line {number}: {key} must be a non-empty string")
        name = record.get("name")
        if isinstance(name, str):
            if name in seen:
                problems.append(f"line {number}: second record for {name!r}")
            seen.add(name)
    return problems


def is_point(value) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 2
        and all(isinstance(v, int | float) and math.isfinite(v) for v in value)
    )


def cluster_problems(text: str) -> list[str]:
    try:
        layout = strict_loads(text)
    except ValueError as e:
        return [str(e)]
    problems = []
    members: Counter[str] = Counter()
    for cid, cluster in layout["clusters"].items():
        if not cid.removeprefix("-").isdecimal():
            problems.append(f"cluster id {cid!r} is not an integer")
        if cid != NOISE_ID and not cluster.get("theme", "").strip():
            problems.append(f"cluster {cid} has no theme")
        members.update(cluster["icons"])
    if repeated := sorted(n for n, count in members.items() if count > 1):
        problems.append(f"icons listed more than once: {repeated[:5]}")
    coords = layout["coords"]
    if bad := sorted(n for n, point in coords.items() if not is_point(point)):
        problems.append(f"coordinates are not two finite numbers: {bad[:5]}")
    if unmatched := sorted(coords.keys() ^ members.keys()):
        problems.append(f"membership and coordinates disagree: {unmatched[:5]}")
    return problems


def test_bundled_descriptions_are_well_formed():
    assert description_problems(DESCRIPTIONS.read_text(encoding="utf-8")) == []


def test_bundled_clusters_are_well_formed():
    assert cluster_problems(CLUSTERS.read_text(encoding="utf-8")) == []


def test_bundled_aliases_point_at_icons(tmp_path):
    database = tmp_path / "icons.db"
    restore_database(SQL_SOURCE, database)
    with contextlib.closing(sqlite3.connect(database)) as conn:
        dangling = conn.execute(
            "SELECT alias, name FROM icon_aliases "
            "WHERE name NOT IN (SELECT name FROM icons)"
        ).fetchall()
    assert dangling == []


def record(**changes):
    complete = dict.fromkeys(DescriptionRecord.__required_keys__, "x")
    return json.dumps(complete | changes)


def test_description_checks_accept_a_minimal_record():
    assert description_problems(record() + "\n\n" + record(name="y")) == []


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("{not json", "line 1"),
        ("[1]", "not an object"),
        ('{"name": "a", "name": "b"}', "duplicate keys"),
        (record(colour="red"), "unknown fields"),
        ('{"name": "a"}', "missing fields"),
        (record(description=" "), "description must be"),
        (record() + "\n" + record(), "second record"),
    ],
)
def test_description_checks_catch_corruption(text, message):
    assert any(message in problem for problem in description_problems(text))


def layout(clusters=None, coords=None):
    return json.dumps(
        {
            "clusters": clusters or {"0": {"theme": "T", "icons": ["a"]}},
            "coords": {"a": [0.0, 1.0]} if coords is None else coords,
        }
    )


def test_cluster_checks_accept_a_minimal_layout():
    assert cluster_problems(layout()) == []


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ('{"clusters": {}, "clusters": {}}', "duplicate keys"),
        (layout({"zero": {"theme": "T", "icons": ["a"]}}), "not an integer"),
        (layout({"0": {"theme": "", "icons": ["a"]}}), "no theme"),
        (
            layout({"0": {"theme": "T", "icons": ["a"]}, "-1": {"icons": ["a"]}}),
            "more than once",
        ),
        (layout(coords={"a": [0.0, float("nan")]}), "finite"),
        (layout(coords={"a": [0.0, float("inf")]}), "finite"),
        (layout(coords={"a": [0.0]}), "finite"),
        (layout(coords={}), "disagree"),
    ],
)
def test_cluster_checks_catch_corruption(text, message):
    assert any(message in problem for problem in cluster_problems(text))
