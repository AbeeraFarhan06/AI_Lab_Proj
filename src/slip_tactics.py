"""Score tactical moves by their possible execution outcomes on the belief map."""

from dataclasses import dataclass
from functools import lru_cache
from math import isfinite

from src.heuristics import distance
from src.rival import interceptor_move
from src.state import Action, Direction

POLICIES = {
    "one_turn": (1, False),
    "two_turn": (2, False),
    "detour": (1, True),
    "combined": (2, True),
    "escape": (2, "stalled"),
}


def forecast_only_policy(policy, algorithm):
    """Route detours are A*-only; give other planners the forecast policy with the same horizon."""
    if policy in POLICIES and POLICIES[policy][1] and algorithm != "astar":
        return "two_turn" if POLICIES[policy][0] == 2 else "one_turn"
    return policy


@dataclass(frozen=True, slots=True)
class TacticalChoice:
    action: Action | None
    predicted_capture_probability: float


def slip_outcomes(action, probability):
    """Enumerate the same direction distribution used by the simulator."""
    if action is None:
        return [(None, 1.0)]
    return [(Action(direction, action.careful),
             1 - probability if direction == action.direction else probability / 3)
            for direction in Direction]


def choose_slip_aware_action(game, state, recommended, probability, estimate, *, horizon=1):
    """Retain deterministic game search, then assess the risk of executing a move.

    The interceptor's next waypoint move is predicted on the known/optimistic
    board. Its current and predicted cells matter at different points in the
    turn. Remaining travel cost, recent visits and separation guide detours.
    A two-turn forecast chooses a continuation separately after each possible
    first outcome. The returned capture probability still covers this turn.
    """
    if horizon not in (1, 2):
        raise ValueError("The tactical horizon must be one or two turns.")
    problem = game.problem
    delivery = state.delivery
    rival_now = state.rival_position
    rival_moves = (state.round_index + 1) % game.move_period == 0
    rival_next = interceptor_move(problem, rival_now, game.target) if rival_moves else rival_now
    recent_visits = game.recent_visits
    candidates = game.moves(state)
    best_choice = TacticalChoice(recommended, 0.0)
    best_score = -float("inf")
    # A capture costs the entire remaining mission. A separate pilot compared
    # two penalties while keeping movement and rival rules fixed.
    capture_cost = 260.0

    @lru_cache(maxsize=None)
    def outcome(robot, executed, opponent, reply):
        step = None if executed is None else problem.transition(robot, executed)
        successor = robot if step is None else step.next_state
        position = successor.position
        goal = problem.is_goal(successor)
        failed = problem.is_failure(successor)
        captured = position == opponent or (not goal and not failed and position == reply)
        if captured or failed:
            return successor, -capture_cost, captured, True
        if goal:
            return successor, 100.0, False, True
        before, after = estimate(robot), estimate(successor)
        progress = before - after if isfinite(before) and isfinite(after) else 0.0
        separation = min(3, distance(position, reply))
        value = (progress + 4 * separation - 3 * recent_visits.get(position, 0)
                 - (5 if step is None else 0.35 * step.movement_cost + step.toll_paid))
        return successor, value, False, False

    following_reply = rival_next
    if horizon == 2 and (state.round_index + 2) % game.move_period == 0:
        following_reply = interceptor_move(problem, rival_next, game.target)

    @lru_cache(maxsize=None)
    def continuation(robot):
        # Rechoose the second action separately for each observed first outcome.
        # The forecast holds the waypoint fixed; the real simulator can replan.
        actions = [step.action for step in problem.successors(robot)] + [None]
        return max(sum(chance * outcome(robot, executed, rival_next, following_reply)[1]
                       for executed, chance in slip_outcomes(action, probability) if chance)
                   for action in actions)

    for action in candidates:
        score = capture_probability = 0.0
        for executed, chance in slip_outcomes(action, probability):
            if chance == 0:
                continue
            successor, value, captured, terminal = outcome(delivery, executed, rival_now, rival_next)
            capture_probability += chance if captured else 0.0
            if horizon == 2 and not terminal:
                value += 0.7 * continuation(successor)
            score += chance * value
        # Preserve the deterministic choice when the execution scores tie.
        if score > best_score + 1e-9 or (abs(score - best_score) <= 1e-9 and action == recommended):
            best_score = score
            best_choice = TacticalChoice(action, capture_probability)
    return best_choice
