"""Load and validate the city, then compare vectorized and loop cost maps.

Both mappings take O(rows * columns) time and output space. NumPy performs
the mapping in compiled operations rather than Python's nested loops.
Deterministic movement and optional resource rules live in src.delivery.
Fog observation, stochastic execution, and route search are separate phases.
"""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from src.branding import team_stamp

ROOT = Path(__file__).resolve().parent.parent
TERRAIN_NAMES = ("road", "grass", "mud", "ford")


def validate_grid(grid):
    """Reject invalid codes before they can become array indices."""
    if not isinstance(grid, np.ndarray) or grid.ndim != 2 or grid.size == 0:
        raise ValueError("Grid must be a nonempty two-dimensional NumPy array.")
    if not np.issubdtype(grid.dtype, np.integer):
        raise ValueError("Grid terrain codes must be integers.")
    if np.any((grid < -1) | (grid > 3)):
        raise ValueError("Grid terrain codes must be one of -1, 0, 1, 2, 3.")


def validate_terrain_costs(terrain_costs):
    """Return four finite positive costs in road/grass/mud/ford order."""
    costs = np.asarray(terrain_costs, dtype=float)
    if costs.shape != (4,) or not np.all(np.isfinite(costs)) or np.any(costs <= 0):
        raise ValueError("Terrain costs must contain four finite positive numbers.")
    return costs


def cost_map_numpy(grid, terrain_costs):
    """Map cells to entry costs; blocked cells have infinite cost."""
    validate_grid(grid)
    costs = validate_terrain_costs(terrain_costs)
    blocked = grid == -1
    # Mask -1 before indexing: it would otherwise select the last terrain cost.
    indices = np.where(blocked, 0, grid)
    result = costs[indices]
    result[blocked] = np.inf
    return result


def cost_map_loop(grid, terrain_costs):
    """Fill every cell before returning the completed array."""
    validate_grid(grid)
    costs = validate_terrain_costs(terrain_costs)
    rows, cols = grid.shape
    result = np.empty((rows, cols), dtype=float)
    for row in range(rows):
        for col in range(cols):
            terrain = int(grid[row, col])
            if terrain == -1:
                result[row, col] = np.inf
            else:
                result[row, col] = costs[terrain]
    return result


def load_instance(config_path=ROOT / "instance.json"):
    """Return (configuration, grid, costs), with no import-time file reads.

    The .npy file is located beside the JSON file, not in the working directory.
    """
    config_path = Path(config_path)
    with config_path.open(encoding="utf-8-sig") as source:
        instance = json.load(source)
    required = {"instance_id", "grid_size", "terrain_cost", "start", "delivery_stops"}
    if not isinstance(instance, dict) or not required.issubset(instance):
        raise ValueError(f"Instance must contain: {', '.join(sorted(required))}.")
    instance_id = instance["instance_id"]
    if (not isinstance(instance_id, str) or len(instance_id) != 8
            or any(char not in "0123456789abcdef" for char in instance_id)):
        raise ValueError("instance_id must be eight lowercase hexadecimal characters.")
    size = instance["grid_size"]
    if type(size) is not int or size <= 0:
        raise ValueError("grid_size must be a positive integer.")
    terrain_table = instance["terrain_cost"]
    if not isinstance(terrain_table, dict) or not all(name in terrain_table for name in TERRAIN_NAMES):
        raise ValueError("terrain_cost must define road, grass, mud, and ford.")
    costs = validate_terrain_costs([terrain_table[name] for name in TERRAIN_NAMES])
    grid_path = config_path.parent / f"grid_{instance_id}.npy"
    grid = np.load(grid_path, allow_pickle=False)
    validate_grid(grid)
    if grid.shape != (size, size):
        raise ValueError(f"Grid shape {grid.shape} does not match grid_size {size}.")

    stops = instance["delivery_stops"]
    if not isinstance(stops, list) or not stops:
        raise ValueError("delivery_stops must be a nonempty list of coordinates.")
    positions = [("start", instance["start"])]
    positions.extend((f"P{number}", position) for number, position in enumerate(stops, 1))
    for label, position in positions:
        if (not isinstance(position, list) or len(position) != 2
                or any(type(value) is not int for value in position)):
            raise ValueError(f"{label} must be a [row, column] pair of integers.")
        row, col = position
        if not (0 <= row < size and 0 <= col < size):
            raise ValueError(f"{label} is outside the grid: {position}.")
        if grid[row, col] == -1:
            raise ValueError(f"{label} is on a blocked cell: {position}.")
    if len({tuple(stop) for stop in stops}) != len(stops):
        raise ValueError("Delivery stops must be distinct.")
    return instance, grid, costs


def check_cost_maps(grid, numpy_map, loop_map):
    """Retain the equality check and report the first ten mismatched cells."""
    if numpy_map.shape != grid.shape or loop_map.shape != grid.shape:
        raise AssertionError("Both cost maps must have the same shape as the grid.")
    if not np.array_equal(numpy_map, loop_map):
        mismatches = np.argwhere(numpy_map != loop_map)
        samples = [
            (int(row), int(col), int(grid[row, col]),
             float(numpy_map[row, col]), float(loop_map[row, col]))
            for row, col in mismatches[:10]
        ]
        raise AssertionError(
            f"Cost maps differ at {len(mismatches)} cells. "
            f"First 10 (row, col, terrain, numpy, loop): {samples}"
        )


def benchmark_cost_maps(grid, terrain_costs, repeats=1000, rounds=5):
    """Warm up, time independent batches, and compare median seconds per call.

    Both versions include the same input-validation work in their measurements.
    """
    if type(repeats) is not int or type(rounds) is not int or repeats < 1 or rounds < 1:
        raise ValueError("Benchmark repeats and rounds must be positive integers.")
    check_cost_maps(grid, cost_map_numpy(grid, terrain_costs), cost_map_loop(grid, terrain_costs))
    functions = {"numpy": cost_map_numpy, "loop": cost_map_loop}
    for function in functions.values():
        for _ in range(3):
            function(grid, terrain_costs)
    samples = {name: [] for name in functions}
    for round_index in range(rounds):
        # Alternate which version runs first to reduce ordering effects.
        order = ("numpy", "loop") if round_index % 2 == 0 else ("loop", "numpy")
        for name in order:
            function = functions[name]
            start_time = perf_counter()
            for _ in range(repeats):
                function(grid, terrain_costs)
            samples[name].append((perf_counter() - start_time) / repeats)
    numpy_median = median(samples["numpy"])
    loop_median = median(samples["loop"])
    return {
        "repeats_per_round": repeats,
        "rounds": rounds,
        "validation_included": True,
        "numpy_seconds_per_call": samples["numpy"],
        "loop_seconds_per_call": samples["loop"],
        "numpy_median_seconds": numpy_median,
        "loop_median_seconds": loop_median,
        "speedup": loop_median / numpy_median,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "instance.json")
    parser.add_argument("--repeats", type=int, default=1000)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--output", type=Path, default=ROOT / "results/logs/world_benchmark.json")
    args = parser.parse_args(argv)

    identity = team_stamp()
    print(identity)
    instance, grid, costs = load_instance(args.config)
    numpy_map = cost_map_numpy(grid, costs)
    loop_map = cost_map_loop(grid, costs)
    check_cost_maps(grid, numpy_map, loop_map)
    counts = {name: int(np.count_nonzero(grid == code)) for code, name in enumerate(TERRAIN_NAMES)}
    counts["obstacles"] = int(np.count_nonzero(grid == -1))

    print("AUTONOMOUS DELIVERY AGENT - PART A: COST MAP")
    print("Instance ID:", instance["instance_id"])
    print("Grid size:", grid.shape)
    print("Start position (row, column):", instance["start"])
    for number, stop in enumerate(instance["delivery_stops"], 1):
        print(f"P{number}:", stop)
    print("Terrain counts:", counts)
    print(f"Actual obstacle percentage: {100 * counts['obstacles'] / grid.size:.2f}%")
    print(f"Cost maps match at all {grid.size} cells.")
    print("Cost-map preview (first 5 rows/columns; inf = blocked):")
    print(numpy_map[:5, :5])
    finite_costs = numpy_map[np.isfinite(numpy_map)]
    print(f"Traversable entry costs: {finite_costs.min():g} to {finite_costs.max():g}")

    benchmark = benchmark_cost_maps(grid, costs, args.repeats, args.rounds)
    print(f"Benchmark: {args.rounds} rounds x {args.repeats} calls, including validation")
    print(f"NumPy median: {benchmark['numpy_median_seconds'] * 1e6:.3f} microseconds/call")
    print(f"Loop median: {benchmark['loop_median_seconds'] * 1e6:.3f} microseconds/call")
    print(f"Measured speedup: {benchmark['speedup']:.2f}x")
    report = {
        "team_stamp": identity,
        "instance_id": instance["instance_id"],
        "grid_shape": list(grid.shape),
        "terrain_counts": counts,
        "cost_maps_equal": True,
        "numpy_version": np.__version__,
        "benchmark": benchmark,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Saved benchmark:", args.output)
    print("World cost-map checks completed successfully.")


if __name__ == "__main__":
    main()
