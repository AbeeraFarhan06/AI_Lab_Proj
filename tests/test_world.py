"""Regression checks for the incomplete loop and the instructor's real city."""

import json

import numpy as np
import pytest

from oel_instance import make_instance
from src.branding import load_members, team_stamp
from src.world import (
    ROOT, benchmark_cost_maps, check_cost_maps, cost_map_loop, cost_map_numpy,
    load_instance, main,
)

COSTS = np.array([2, 6, 7, 9], dtype=float)
MAPPERS = (cost_map_numpy, cost_map_loop)


@pytest.mark.parametrize("mapper", MAPPERS)
def test_all_terrain_codes_and_obstacles(mapper):
    grid = np.array([[0, -1, 1], [2, 3, -1]])
    original = grid.copy()
    expected = np.array([[2, np.inf, 6], [7, 9, np.inf]])
    assert np.array_equal(mapper(grid, COSTS), expected)
    assert np.array_equal(grid, original)
    assert np.array_equal(COSTS, [2, 6, 7, 9])


@pytest.mark.parametrize("mapper", MAPPERS)
def test_all_blocked_grid_is_fully_filled(mapper):
    grid = np.full((2, 3), -1, dtype=int)
    assert np.array_equal(mapper(grid, COSTS), np.full((2, 3), np.inf))


@pytest.mark.parametrize("mapper", MAPPERS)
@pytest.mark.parametrize("grid", [
    np.array([[4]]), np.array([[-2]]), np.array([[0.5]]),
    np.array([0, 1]), np.empty((0, 2), dtype=int), np.array([[True]]),
])
def test_invalid_grid_is_rejected(mapper, grid):
    with pytest.raises(ValueError, match="Grid"):
        mapper(grid, COSTS)


@pytest.mark.parametrize("mapper", MAPPERS)
@pytest.mark.parametrize("costs", [[2, 6, 7], [2, -6, 7, 9], [2, 6, 7, np.inf], [0, 6, 7, 9]])
def test_invalid_costs_are_rejected(mapper, costs):
    with pytest.raises(ValueError, match="Terrain costs"):
        mapper(np.array([[0]]), costs)


def test_supplied_cost_table_is_used():
    grid = np.array([[0, 1, 2, 3]])
    for mapper in MAPPERS:
        assert np.array_equal(mapper(grid, [1, 3, 5, 8]), [[1, 3, 5, 8]])


def test_real_grid_matches_expected_costs_and_team_generated_instance():
    instance, grid, costs = load_instance()
    assert instance["instance_id"] == "ba0a4959"
    assert grid.shape == (28, 28)
    assert len(instance["delivery_stops"]) == 5
    vectorized, loop = cost_map_numpy(grid, costs), cost_map_loop(grid, costs)
    check_cost_maps(grid, vectorized, loop)
    assert np.all(np.isinf(vectorized[grid == -1]))
    for code, cost in enumerate(COSTS):
        assert np.all(vectorized[grid == code] == cost)
    regenerated, regenerated_grid = make_instance([cms_id for _, cms_id in load_members()])
    assert json.loads(json.dumps(regenerated)) == instance
    assert np.array_equal(regenerated_grid, grid)


def write_small_instance(tmp_path, **changes):
    instance = {
        "instance_id": "1234abcd", "grid_size": 2,
        "terrain_cost": dict(zip(("road", "grass", "mud", "ford"), [2, 6, 7, 9])),
        "start": [0, 0], "delivery_stops": [[1, 1]],
    }
    instance.update(changes)
    config_path = tmp_path / "instance.json"
    config_path.write_text(json.dumps(instance), encoding="utf-8")
    np.save(tmp_path / "grid_1234abcd.npy", np.array([[0, -1], [2, 3]]))
    return config_path


@pytest.mark.parametrize(("changes", "message"), [
    ({"start": [0, 1]}, "blocked"),
    ({"delivery_stops": [[0, 1]]}, "blocked"),
    ({"delivery_stops": [[2, 0]]}, "outside"),
    ({"delivery_stops": [[1, 1], [1, 1]]}, "distinct"),
    ({"delivery_stops": []}, "nonempty"),
    ({"start": [0.5, 0]}, "integers"),
    ({"grid_size": 3}, "shape"),
    ({"terrain_cost": {"road": 2}}, "terrain_cost"),
])
def test_invalid_instance_is_rejected(tmp_path, changes, message):
    with pytest.raises(ValueError, match=message):
        load_instance(write_small_instance(tmp_path, **changes))


def test_grid_is_loaded_relative_to_config_not_working_directory(tmp_path, monkeypatch):
    config_path = write_small_instance(tmp_path)
    monkeypatch.chdir(ROOT / "src")
    _, grid, costs = load_instance(config_path)
    assert np.array_equal(grid, [[0, -1], [2, 3]])
    assert np.array_equal(costs, COSTS)


def test_missing_grid_has_explicit_file_error(tmp_path):
    config_path = write_small_instance(tmp_path)
    (tmp_path / "grid_1234abcd.npy").unlink()
    with pytest.raises(FileNotFoundError, match="grid_1234abcd.npy"):
        load_instance(config_path)


def test_mismatch_reports_coordinates_and_costs():
    grid = np.array([[0, 1]])
    with pytest.raises(AssertionError, match=r"1 cells.*\(0, 1, 1, 6.0, 7.0\)"):
        check_cost_maps(grid, np.array([[2, 6]]), np.array([[2, 7]]))


def test_benchmark_measures_independent_batches():
    result = benchmark_cost_maps(np.array([[0, -1], [2, 3]]), COSTS, repeats=2, rounds=3)
    assert len(result["numpy_seconds_per_call"]) == 3
    assert len(result["loop_seconds_per_call"]) == 3
    assert result["numpy_median_seconds"] > 0
    assert result["loop_median_seconds"] > 0
    assert result["speedup"] == pytest.approx(result["loop_median_seconds"] / result["numpy_median_seconds"])


def test_main_prints_one_summary_and_saves_stamped_measurements(tmp_path, capsys):
    output = tmp_path / "world_benchmark.json"
    main(["--repeats", "2", "--rounds", "2", "--output", str(output)])
    console = capsys.readouterr().out
    report = json.loads(output.read_text(encoding="utf-8"))
    assert team_stamp() in console
    assert report["team_stamp"] == team_stamp()
    assert console.count("Measured speedup:") == 1
    assert "Cost maps match at all 784 cells." in console
    assert report["terrain_counts"]["obstacles"] == 141
    assert report["cost_maps_equal"] is True


def test_team_stamp_contains_all_user_supplied_names():
    assert team_stamp() == (
        "Abeera Farhan (458060) | Maryam Fatima (486678) | Syeda Hania Batool (462945)"
    )
