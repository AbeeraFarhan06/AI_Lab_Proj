"""A* detours based on a visible interceptor and the current belief map."""

from src.heuristics import distance
from src.search import SearchLimits, plan_route


def threat_cost(position, opponent):
    gap = distance(position, opponent)
    return (35, 14, 3)[gap] if gap <= 2 else 0


def propose_detour(problem, state, original, opponent, estimate, limits, *, heuristic="custom"):
    """Return a replacement only when its first four steps reduce exposure."""
    exposure = sum(threat_cost(s.position, opponent) for s in original[:4])
    if not exposure:
        return None
    bounded = SearchLimits(min(limits.max_expansions, 3500), limits.max_seconds, None, limits.max_depth)
    result = plan_route(problem, state, heuristic=heuristic, limits=bounded, measure_memory=False,
                        _prepared_heuristic=estimate,
                        _entry_penalty=lambda successor: threat_cost(successor.position, opponent))
    if result.status != "success" or not result.actions:
        return None
    alternative = sum(threat_cost(s.position, opponent) for s in result.states[1:5])
    return result if alternative < exposure else None
