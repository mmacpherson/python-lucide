"""Tests for cluster naming and the shipped cluster data."""

import json
import os
import pathlib

import numpy as np
import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel

from lucide_data.build_clusters import (
    MAX_THEME_LENGTH,
    NOISE,
    PlacementError,
    _sanitize_theme,
    discover_clusters,
    fit_matrix_path,
    load_clusters,
    name_clusters,
    place_icons,
    placeholder_clusters,
    placement_vote,
    save_clusters,
    theme_changes,
)

CLUSTERS_JSON = (
    pathlib.Path(__file__).parent.parent
    / "src"
    / "lucide"
    / "data"
    / "lucide-icon-clusters.json"
)


class TestSanitizeTheme:
    def test_accepts_short_name(self):
        assert _sanitize_theme("Gaming Dice") == "Gaming Dice"

    def test_strips_wrapping_quotes(self):
        assert _sanitize_theme('"Call Event Indicators"') == "Call Event Indicators"

    def test_rejects_multiline_reasoning(self):
        leaked = (
            'THINK\nThe user wants a short theme name...\nLet\'s go with "Gaming Dice".'
        )
        assert _sanitize_theme(leaked) is None

    def test_rejects_overlong_response(self):
        assert _sanitize_theme("x" * (MAX_THEME_LENGTH + 1)) is None

    def test_rejects_empty(self):
        assert _sanitize_theme('""') is None


def _cluster_data() -> dict:
    return {
        "clusters": {
            "-1": {"icons": ["stray-icon"], "theme": None},
            "3": {"icons": ["dice-1", "dice-2", "dices"], "theme": None},
        }
    }


class TestNameClusters:
    def test_populates_themes(self):
        named = name_clusters(_cluster_data(), model=TestModel())

        assert named["clusters"]["-1"]["theme"] == "Unclustered"
        theme = named["clusters"]["3"]["theme"]
        assert theme
        assert "\n" not in theme
        assert len(theme) <= MAX_THEME_LENGTH

    def test_leaked_reasoning_triggers_retry(self):
        calls = 0

        def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal calls
            calls += 1
            theme = "THINK\nThe user wants..." if calls == 1 else "Gaming Dice"
            tool_name = info.output_tools[0].name
            return ModelResponse(parts=[ToolCallPart(tool_name, {"theme": theme})])

        named = name_clusters(_cluster_data(), model=FunctionModel(respond))

        assert calls == 2
        assert named["clusters"]["3"]["theme"] == "Gaming Dice"

    def test_falls_back_after_exhausted_retries(self):
        def always_leak(
            _messages: list[ModelMessage], info: AgentInfo
        ) -> ModelResponse:
            tool_name = info.output_tools[0].name
            return ModelResponse(
                parts=[ToolCallPart(tool_name, {"theme": "THINK\nreasoning..."})]
            )

        named = name_clusters(_cluster_data(), model=FunctionModel(always_leak))

        assert named["clusters"]["3"]["theme"] == "Cluster 3"

    def test_plain_text_response_is_rejected_not_stored(self):
        # A model answering in prose instead of calling the output tool must
        # not end up as a theme
        def prose(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart("Here are my thoughts on a name...")])

        named = name_clusters(_cluster_data(), model=FunctionModel(prose))

        assert named["clusters"]["3"]["theme"] == "Cluster 3"


class TestShippedClusterData:
    def test_all_themes_are_plausible_names(self):
        data = json.loads(CLUSTERS_JSON.read_text())
        offenders = {
            lid: cluster["theme"]
            for lid, cluster in data["clusters"].items()
            if "\n" in cluster["theme"] or len(cluster["theme"]) > MAX_THEME_LENGTH
        }
        assert not offenders, f"Clusters with leaked/invalid themes: {offenders}"


def _groups(n_groups=3, per_group=30, dim=8, seed=0, noise=0.03):
    """Well-separated synthetic embeddings: one tight group per axis."""
    rng = np.random.default_rng(seed)
    names, rows = [], []
    for g in range(n_groups):
        center = np.zeros(dim)
        center[g] = 1.0
        for i in range(per_group):
            names.append(f"g{g}-{i:02d}")
            rows.append(center + rng.normal(0.0, noise, size=dim))
    return names, np.array(rows, dtype=np.float32)


def _near(group, n, seed=1, dim=8):
    rng = np.random.default_rng(seed)
    center = np.zeros(dim)
    center[group] = 1.0
    return [center + rng.normal(0.0, 0.03, size=dim) for _ in range(n)]


def _cluster_of(data, name):
    return next(cid for cid, c in data["clusters"].items() if name in c["icons"])


@pytest.fixture
def fitted(tmp_path):
    names, matrix = _groups()
    data = discover_clusters(names, matrix, {n: n for n in names})
    for cid, cluster in data["clusters"].items():
        cluster["theme"] = "Unclustered" if cid == "-1" else f"Theme {cid}"
    path = tmp_path / "lucide-icon-clusters.json"
    save_clusters(data, path)
    return path, names, matrix


class TestDiscoverClusters:
    def test_finds_the_groups_in_memory(self):
        names, matrix = _groups()
        result = discover_clusters(names, matrix, {n: n for n in names})

        assert set(result["coords"]) == set(names)
        assert result["fit"]["icons"] == names
        assert result["placed"] == []
        real = {k: set(v["icons"]) for k, v in result["clusters"].items() if k != "-1"}
        assert len(real) == 3
        for g in range(3):
            assert {f"g{g}-{i:02d}" for i in range(30)} in real.values()

    def test_save_and_load_round_trip_the_fit(self, fitted):
        path, _names, matrix = fitted
        assert fit_matrix_path(path).exists()
        data = load_clusters(path)
        assert data["fit_matrix"].dtype == np.float16
        assert np.array_equal(data["fit_matrix"], matrix.astype(np.float16))
        assert "descriptions" not in json.loads(path.read_text())


class TestPlaceIcons:
    def test_new_icons_join_their_neighbours_cluster(self, fitted):
        path, names, matrix = fitted
        data = load_clusters(path)
        before = {cid: list(c["icons"]) for cid, c in data["clusters"].items()}
        new_names = ["new-a", "new-b"]
        all_names = names + new_names
        all_matrix = np.vstack([matrix, *_near(1, 1), *_near(2, 1, seed=2)])

        placed = place_icons(data, all_names, all_matrix)

        assert placed == new_names
        assert data["placed"] == new_names
        assert _cluster_of(data, "new-a") == _cluster_of(data, "g1-00")
        assert _cluster_of(data, "new-b") == _cluster_of(data, "g2-00")
        assert set(data["coords"]) == set(all_names)
        # Nothing else moved or changed cluster
        for cid, icons in before.items():
            assert set(icons) <= set(data["clusters"][cid]["icons"])

    def test_removed_icons_drop_out(self, fitted):
        path, names, matrix = fitted
        data = load_clusters(path)
        keep = [n for n in names if not n.startswith("g0-")]
        rows = [names.index(n) for n in keep]

        assert place_icons(data, keep, matrix[rows]) == []
        members = {n for c in data["clusters"].values() for n in c["icons"]}
        assert members == set(keep) == set(data["coords"])

    def test_nothing_new_needs_no_fit(self, fitted):
        path, names, matrix = fitted
        data = load_clusters(path)
        del data["fit"], data["fit_matrix"]
        assert place_icons(data, names, matrix) == []

    def test_new_icons_without_a_stored_fit_are_refused(self, fitted):
        path, names, matrix = fitted
        data = load_clusters(path)
        del data["fit"], data["fit_matrix"]
        with pytest.raises(PlacementError, match="no stored fit"):
            place_icons(data, [*names, "new"], np.vstack([matrix, *_near(0, 1)]))

    def test_no_op_leaves_the_clusters_file_untouched(self, fitted):
        path, names, matrix = fitted
        os.utime(path, ns=(0, 0))
        data = load_clusters(path)
        assert place_icons(data, names, matrix) == []
        save_clusters(data, path)
        assert path.stat().st_mtime_ns == 0

        keep = names[1:]
        place_icons(data, keep, matrix[1:])
        save_clusters(data, path)
        assert path.stat().st_mtime_ns != 0
        assert names[0] not in json.loads(path.read_text())["coords"]

    def test_layout_that_no_longer_refits_is_refused(self, fitted):
        path, names, matrix = fitted
        data = load_clusters(path)
        data["coords"]["g0-00"] = [99.0, 99.0]
        with pytest.raises(PlacementError, match="moved icons"):
            place_icons(data, [*names, "new"], np.vstack([matrix, *_near(0, 1)]))


class TestPlacementVote:
    def test_majority_wins(self):
        assert placement_vote(["3"] * 6 + ["4"] * 4) == "3"

    def test_half_share_without_a_tie_wins(self):
        assert placement_vote(["3"] * 5 + ["4"] * 3 + ["5"] * 2) == "3"

    def test_tie_goes_to_noise(self):
        assert placement_vote(["3"] * 5 + ["4"] * 5) == NOISE
        assert placement_vote(["4"] * 5 + ["3"] * 5) == NOISE

    def test_too_small_a_share_goes_to_noise(self):
        assert placement_vote(["3"] * 4 + ["4"] * 3 + ["5"] * 3) == NOISE


class TestReclusterSummaries:
    def test_placeholders(self):
        data = {
            "clusters": {
                "-1": {"icons": [], "theme": "Unclustered"},
                "0": {"icons": ["a"], "theme": "Cluster 0"},
                "1": {"icons": ["b"], "theme": "Real Name"},
            }
        }
        assert placeholder_clusters(data) == ["0"]

    def test_theme_changes_match_by_overlap(self):
        old = {
            "clusters": {
                "0": {"icons": ["a", "b", "c"], "theme": "Old A"},
                "1": {"icons": ["x", "y"], "theme": "Old X"},
            }
        }
        new = {
            "clusters": {
                "5": {"icons": ["a", "b", "d"], "theme": "New A"},
                "6": {"icons": ["q"], "theme": "Brand New"},
                "-1": {"icons": ["x"], "theme": "Unclustered"},
            }
        }
        assert theme_changes(old, new) == [
            {
                "cluster": 5,
                "size": 3,
                "theme": "New A",
                "previous_theme": "Old A",
                "overlap": 0.5,
            },
            {
                "cluster": 6,
                "size": 1,
                "theme": "Brand New",
                "previous_theme": None,
                "overlap": 0.0,
            },
        ]
