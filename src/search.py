"""Six original graph-search algorithms with shared results and resource limits.

Expanded means a node whose successors were enumerated; generated includes all
returned transitions (even duplicates). FIFO counters break equal heap priorities.
tracemalloc reports incremental Python allocation peaks, not total process RSS.
"""
from collections import deque
from dataclasses import asdict, dataclass, field
import heapq
from itertools import count
from math import isfinite
from time import perf_counter
import tracemalloc

from src.heuristics import make_heuristic
from src.state import Action, DeliveryState

ALGORITHMS = ("bfs", "ucs", "dls", "ids", "greedy", "astar", "weighted_astar")
HEURISTIC_ALGORITHMS = ("greedy", "astar", "weighted_astar")


@dataclass(frozen=True)
class SearchLimits:
    max_expansions: int = 100000
    max_seconds: float = 10.0
    memory_limit_bytes: int | None = 64 * 1024 * 1024
    max_depth: int = 100

    def __post_init__(self):
        if type(self.max_expansions) is not int or self.max_expansions < 1:
            raise ValueError("max_expansions must be positive.")
        if not isfinite(self.max_seconds) or self.max_seconds <= 0:
            raise ValueError("max_seconds must be positive and finite.")
        if self.memory_limit_bytes is not None and (type(self.memory_limit_bytes) is not int or self.memory_limit_bytes < 1):
            raise ValueError("memory_limit_bytes must be positive or None.")
        if type(self.max_depth) is not int or self.max_depth < 0:
            raise ValueError("max_depth must be nonnegative.")


@dataclass
class SearchResult:
    status: str
    algorithm: str
    heuristic: str
    states: list[DeliveryState] = field(default_factory=list)
    actions: list[Action] = field(default_factory=list)
    total_cost: float | None = None
    toll_used: int = 0
    nodes_expanded: int = 0
    nodes_generated: int = 0
    path_cycles_skipped: int = 0
    runtime_seconds: float = 0.0
    peak_memory_bytes: int = 0
    memory_measured: bool = True
    iterations: list[dict] = field(default_factory=list)

    @property
    def solution_depth(self):
        return len(self.actions) if self.status == "success" else None

    def to_dict(self, include_route=True):
        from src.delivery import state_record
        result = asdict(self)
        result["solution_depth"] = self.solution_depth
        result["states"] = [state_record(state) for state in self.states] if include_route else []
        result["actions"] = [{"direction": action.direction.value, "careful": action.careful}
                             for action in self.actions] if include_route else []
        return result


@dataclass(slots=True)
class _Node:
    state: DeliveryState
    parent: object = None
    transition: object = None
    cost: float = 0.0
    depth: int = 0


class _LimitReached(Exception):
    pass


class _Tracker:
    def __init__(self, limits, measure_memory):
        self.limits = limits
        self.started = perf_counter()
        self.expanded = self.generated = 0
        self.measure = measure_memory or limits.memory_limit_bytes is not None
        self.owns_trace = self.measure and not tracemalloc.is_tracing()
        if self.owns_trace:
            tracemalloc.start()
        self.baseline = tracemalloc.get_traced_memory()[0] if self.measure else 0
        if self.measure:
            tracemalloc.reset_peak()

    def peak(self):
        return max(0, tracemalloc.get_traced_memory()[1] - self.baseline) if self.measure else 0

    def check(self, *, expanding=False):
        if perf_counter() - self.started >= self.limits.max_seconds:
            raise _LimitReached("timeout")
        if self.limits.memory_limit_bytes is not None and self.peak() > self.limits.memory_limit_bytes:
            raise _LimitReached("memory_limit")
        if expanding and self.expanded >= self.limits.max_expansions:
            raise _LimitReached("expansion_limit")


def _graph_search(problem, initial, algorithm, heuristic, tracker, weight, max_cost, entry_penalty):
    serial = count()
    root = _Node(initial)
    best = {initial: 0.0}
    fifo = deque([root])
    heap = []
    if algorithm != "bfs":
        heapq.heappush(heap, (0.0, next(serial), root))
    tracker.generated += 1
    cost_pruned = False
    while fifo if algorithm == "bfs" else heap:
        tracker.check()
        node = fifo.popleft() if algorithm == "bfs" else heapq.heappop(heap)[2]
        if algorithm != "bfs" and node.cost > best[node.state]:
            continue
        if problem.is_goal(node.state):
            return "success", node
        tracker.check(expanding=True)
        transitions = problem.successors(node.state)
        tracker.expanded += 1
        tracker.generated += len(transitions)
        for transition in transitions:
            state = transition.next_state
            if problem.is_failure(state):
                continue
            new_cost = node.cost + transition.movement_cost
            if entry_penalty is not None:
                new_cost += entry_penalty(state)
            if max_cost is not None and new_cost > max_cost:
                cost_pruned = True
                continue
            # BFS ordinarily keeps the first (minimum-depth) visit. Under a
            # cost constraint a cheaper later arrival must also be explored.
            if algorithm == "bfs" and max_cost is None:
                if state in best:
                    continue
            elif new_cost >= best.get(state, float("inf")):
                continue
            best[state] = new_cost
            child = _Node(state, node, transition, new_cost, node.depth + 1)
            if algorithm == "bfs":
                fifo.append(child)
            else:
                h = 0.0 if algorithm == "ucs" else heuristic(state)
                priority = h if algorithm == "greedy" else new_cost + weight * h
                heapq.heappush(heap, (priority, next(serial), child))
    return ("cost_limit" if cost_pruned else "unreachable"), None


def _depth_search(problem, initial, depth_limit, tracker, max_cost):
    """Iterative stack implementation of DLS: only the current path is marked."""
    root = _Node(initial)
    stack = [[root, None]]
    on_path = {initial}
    tracker.generated += 1
    cutoff = cost_pruned = False
    while stack:
        tracker.check()
        node, iterator = stack[-1]
        if iterator is None:
            if problem.is_goal(node.state):
                return "success", node
            tracker.check(expanding=True)
            transitions = problem.successors(node.state)
            tracker.expanded += 1
            tracker.generated += len(transitions)
            iterator = iter(transitions)
            stack[-1][1] = iterator
        transition = next(iterator, None)
        if transition is None:
            on_path.remove(node.state)
            stack.pop()
            continue
        state = transition.next_state
        if state in on_path:
            tracker.path_cycles_skipped += 1
            continue
        if problem.is_failure(state):
            continue
        cost = node.cost + transition.movement_cost
        if max_cost is not None and cost > max_cost:
            cost_pruned = True
            continue
        if node.depth == depth_limit:
            cutoff = True
            on_path.remove(node.state)
            stack.pop()
            continue
        on_path.add(state)
        stack.append([_Node(state, node, transition, cost, node.depth + 1), None])
    return ("cutoff" if cutoff else "cost_limit" if cost_pruned else "unreachable"), None


def plan_route(problem, initial_state=None, algorithm="astar", heuristic="custom", *,
               limits=None, depth_limit=None, weight=1.7, max_cost=None, measure_memory=True,
               _prepared_heuristic=None, _entry_penalty=None):
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Unknown search algorithm: {algorithm}")
    if _entry_penalty is not None and (algorithm != "astar" or max_cost is not None):
        raise ValueError("Route exposure costs require A* without a movement-cost cap.")
    if not isfinite(weight) or weight <= 1:
        raise ValueError("Weighted A* weight must be finite and greater than one.")
    if max_cost is not None and (not isfinite(max_cost) or max_cost < 0):
        raise ValueError("max_cost must be finite and nonnegative.")
    limits = SearchLimits() if limits is None else limits
    depth_limit = limits.max_depth if depth_limit is None else depth_limit
    if type(depth_limit) is not int or depth_limit < 0:
        raise ValueError("depth_limit must be a nonnegative integer.")
    initial = problem.initial_state() if initial_state is None else initial_state
    problem.validate_state(initial)
    tracker = _Tracker(limits, measure_memory)
    tracker.path_cycles_skipped = 0
    uses_heuristic = algorithm in HEURISTIC_ALGORITHMS
    result = SearchResult("unreachable", algorithm, heuristic if uses_heuristic else "none", memory_measured=tracker.measure)
    goal = None
    try:
        h = (_prepared_heuristic if uses_heuristic and _prepared_heuristic is not None
             else make_heuristic(problem, heuristic if uses_heuristic else "zero"))
        if problem.is_failure(initial):
            result.status = "failed_state"
        elif algorithm in ("dls", "ids"):
            depths = [depth_limit] if algorithm == "dls" else range(depth_limit + 1)
            for depth in depths:
                before = tracker.expanded
                try:
                    status, goal = _depth_search(problem, initial, depth, tracker, max_cost)
                except _LimitReached as error:
                    result.iterations.append({"depth": depth, "expanded": tracker.expanded - before,
                                              "status": str(error)})
                    raise
                result.iterations.append({"depth": depth, "expanded": tracker.expanded - before, "status": status})
                result.status = status
                if status != "cutoff":
                    break
        else:
            multiplier = weight if algorithm == "weighted_astar" else 1.0
            result.status, goal = _graph_search(problem, initial, algorithm, h, tracker, multiplier,
                                                max_cost, _entry_penalty)
        if goal is not None:
            result.total_cost = goal.cost
            result.toll_used = initial.remaining_budget - goal.state.remaining_budget
            cursor = goal
            while cursor is not None:
                result.states.append(cursor.state)
                if cursor.transition is not None:
                    result.actions.append(cursor.transition.action)
                    if _entry_penalty is not None:
                        result.total_cost -= _entry_penalty(cursor.state)
                cursor = cursor.parent
            result.states.reverse()
            result.actions.reverse()
    except _LimitReached as error:
        result.status = str(error)
    finally:
        result.nodes_expanded = tracker.expanded
        result.nodes_generated = tracker.generated
        result.path_cycles_skipped = tracker.path_cycles_skipped
        result.runtime_seconds = perf_counter() - tracker.started
        result.peak_memory_bytes = tracker.peak()
        if tracker.owns_trace:
            tracemalloc.stop()
    return result
