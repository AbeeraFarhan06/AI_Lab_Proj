from copy import deepcopy
from dataclasses import dataclass
import random

import numpy as np
import pytest

from src.config import load_rules
from src.delivery import DeliveryProblem
from src.game_search import choose_competitive_action
from src.rival import GameState, ReducedGame, interceptor_move
from src.simulator import simulate_episode, simulate_step
from src.slip_tactics import choose_slip_aware_action, slip_outcomes
from src.search import SearchLimits, plan_route
from src.threat_route import propose_detour, threat_cost
from src.state import Action, Direction
from src.twists import FragileRules


@dataclass
class TreeState:
    node: str
    max_turn: bool = True


class TinyTree:
    children = {"root": ["A", "B"], "A": ["A1", "A2"], "B": ["B1", "B2"]}

    def __init__(self, values):
        self.values = dict(zip(["A1", "A2", "B1", "B2"], values))

    def is_terminal(self, state):
        return state.node in self.values

    def evaluate(self, state):
        return self.values[state.node]

    def moves(self, state):
        return self.children[state.node]

    def apply(self, state, move):
        return TreeState(move, not state.max_turn)

    def order_moves(self, state, moves):
        return moves


@pytest.mark.parametrize(("values", "pruning"), [([3, 5, 2, 9], True), ([1, 2, 3, 4], False)])
def test_hand_solved_minimax_tree_with_and_without_pruning(values, pruning):
    game = TinyTree(values)
    plain = choose_competitive_action(game, TreeState("root"), "minimax", 2)
    pruned = choose_competitive_action(game, TreeState("root"), "alphabeta", 2)
    assert plain.value == pruned.value == max(min(values[:2]), min(values[2:]))
    assert plain.action == pruned.action
    assert plain.nodes_visited == 7
    assert (pruned.nodes_visited < plain.nodes_visited) == pruning
    assert pruned.nodes_visited == pruned.nodes_expanded + pruned.leaves_evaluated


@pytest.mark.parametrize("depth", [2, 3])
def test_reduced_game_alpha_beta_preserves_value(depth):
    problem = DeliveryProblem(np.zeros((4, 4), dtype=int), np.array([2, 6, 7, 9]),
                              (1, 1), ((0, 3), (3, 0)))
    game = ReducedGame(problem, (1, 1), (0, 3), radius=2)
    state = GameState(problem.initial_state(), (2, 2))
    minimax = choose_competitive_action(game, state, "minimax", depth, ordered=False)
    for ordered in (False, True):
        alpha = choose_competitive_action(game, state, "alphabeta", depth, ordered)
        assert alpha.value == minimax.value
        assert alpha.action in game.moves(state)
        assert alpha.nodes_visited <= minimax.nodes_visited


def test_interceptor_heads_to_future_waypoint():
    problem = DeliveryProblem(np.zeros((5, 5), dtype=int), np.array([2, 6, 7, 9]), (4, 0), ((0, 4),))
    assert interceptor_move(problem, (2, 2), (0, 4)) in ((1, 2), (2, 3))


def test_slips_are_repeatable_and_probability_extremes_work():
    problem = DeliveryProblem(np.zeros((3, 3), dtype=int), np.array([2, 6, 7, 9]), (1, 1), ((2, 2),))
    initial, right = problem.initial_state(), Action(Direction.RIGHT)
    certain = simulate_step(problem, initial, right, random.Random(7), 1)
    assert certain.slipped and certain.actual_action.direction != Direction.RIGHT
    assert certain == simulate_step(problem, initial, right, random.Random(7), 1)
    normal = simulate_step(problem, initial, right, random.Random(7), 0)
    assert not normal.slipped and normal.state.position == (1, 2)
    assert normal.movement_cost == 2


def test_blocked_slip_does_not_charge_entry_or_change_state():
    class UpSlip:
        def random(self):
            return 0

        def choice(self, options):
            return Direction.UP

    problem = DeliveryProblem(np.zeros((2, 2), dtype=int), np.array([2, 6, 7, 9]), (0, 0), ((1, 1),))
    initial = problem.initial_state()
    result = simulate_step(problem, initial, Action(Direction.RIGHT), UpSlip(), 1)
    assert result.slipped and result.blocked and result.state == initial
    assert result.movement_cost == result.toll_paid == 0


def test_every_slip_triggers_replanning_and_no_slip_run_finishes():
    problem = DeliveryProblem(np.zeros((3, 4), dtype=int), np.array([2, 6, 7, 9]), (0, 0), ((0, 3), (2, 3)))
    rules = deepcopy(load_rules())
    rules["rival"]["enabled"] = False
    rules["slip"]["probability"] = 1
    result = simulate_episode(problem, rules, 21, max_steps=12)
    assert result["slips"] > 0 and result["replans_caused_by_slip"] == result["slips"]
    repeat = simulate_episode(problem, rules, 21, max_steps=12)
    assert result["trace"] == repeat["trace"]
    rules["slip"]["probability"] = 0
    result = simulate_episode(problem, rules, 21, max_steps=12)
    assert result["status"] == "win" and result["slips"] == 0


def test_interceptor_move_period_is_respected_in_game():
    problem = DeliveryProblem(np.zeros((3, 3), dtype=int), np.array([2, 6, 7, 9]),
                              (1, 1), ((0, 2),))
    game = ReducedGame(problem, (1, 1), (0, 2), move_period=2)
    initial = GameState(problem.initial_state(), (2, 1))
    rival_wait = game.apply(initial, None)
    assert game.moves(rival_wait) == [None]
    after_wait = game.apply(rival_wait, None)
    assert after_wait.round_index == 1 and after_wait.max_turn
    rival_move = game.apply(after_wait, None)
    assert Direction.RIGHT in game.moves(rival_move)
    assert game.apply(rival_move, Direction.RIGHT).rival_position == (2, 2)


def test_precaution_protects_last_health_during_a_redirected_step():
    grid = np.array([[0, 2, 0], [0, 0, 0], [0, 0, 0]])
    fragile = FragileRules(1, 1, frozenset({2}), 1, 3)
    problem = DeliveryProblem(grid, np.array([2, 6, 7, 9]), (1, 1), ((1, 2),),
                              fragile_rules=fragile)
    rules = load_rules()
    rules["slip"]["probability"] = 1
    rules["rival"]["enabled"] = False
    protected = simulate_episode(problem, rules, 1, max_steps=1)
    assert protected["trace"][0]["actual"] == {"direction": Direction.UP, "careful": True}
    assert protected["final_state"]["fragile_health"] == 1
    assert protected["movement_cost"] == 10
    assert protected["precautionary_careful_moves"] == 1
    assert protected["replans_caused_by_slip"] == 1
    rules["simulation"]["protect_last_health"] = False
    unprotected = simulate_episode(problem, rules, 1, max_steps=1)
    assert unprotected["reason"] == "fragile_parcel_broken"


def test_slip_outcomes_match_the_simulator_and_preserve_protection():
    proposed = Action(Direction.LEFT, careful=True)
    outcomes = dict(slip_outcomes(proposed, 0.22))
    assert sum(outcomes.values()) == pytest.approx(1)
    assert outcomes[proposed] == pytest.approx(0.78)
    for direction in (Direction.UP, Direction.DOWN, Direction.RIGHT):
        assert outcomes[Action(direction, careful=True)] == pytest.approx(0.22 / 3)
    assert slip_outcomes(None, 0.22) == [(None, 1.0)]


def test_tactics_can_wait_to_avoid_slipping_into_a_visible_interceptor():
    problem = DeliveryProblem(np.zeros((3, 3), dtype=int), np.array([2, 6, 7, 9]),
                              (1, 1), ((2, 0),))
    game = ReducedGame(problem, (1, 1), (0, 0), move_period=2)
    state = GameState(problem.initial_state(), (1, 2))
    risk_aware = choose_slip_aware_action(game, state, Action(Direction.LEFT), 0.22, lambda _: 0)
    assert risk_aware.action is None and risk_aware.predicted_capture_probability == 0


def test_tactics_leave_a_cell_where_the_interceptor_will_arrive_this_round():
    problem = DeliveryProblem(np.zeros((3, 3), dtype=int), np.array([2, 6, 7, 9]),
                              (1, 1), ((2, 0),))
    game = ReducedGame(problem, (1, 1), (1, 1), move_period=1)
    state = GameState(problem.initial_state(), (1, 2))
    risk_aware = choose_slip_aware_action(game, state, None, 0.22, lambda _: 0)
    assert risk_aware.action.direction != Direction.RIGHT
    assert risk_aware.predicted_capture_probability == pytest.approx(0.22 / 3)


def test_two_turn_forecast_can_retreat_before_the_rival_starts_moving():
    problem = DeliveryProblem(np.zeros((5, 5), dtype=int), np.array([2, 6, 7, 9]),
                              (2, 2), ((2, 0),))
    game = ReducedGame(problem, (2, 2), (2, 2), move_period=2, recent_visits={(2, 2): 1})
    initial = GameState(problem.initial_state(), (2, 3))

    def estimate(state):
        return 2 * (abs(state.position[0] - 2) + state.position[1])

    immediate = choose_slip_aware_action(game, initial, None, 0.22, estimate)
    forecast = choose_slip_aware_action(game, initial, None, 0.22, estimate, horizon=2)
    assert immediate.action is None
    assert forecast.action == Action(Direction.LEFT)
    assert forecast.predicted_capture_probability == pytest.approx(0.22 / 3)


def test_threat_detour_reduces_exposure_without_inflating_travel_cost():
    problem = DeliveryProblem(np.zeros((3, 5), dtype=int), np.array([2, 6, 7, 9]),
                              (1, 0), ((1, 4),))
    initial = problem.initial_state()
    original = plan_route(problem, heuristic="zero")
    opponent = (1, 2)
    detour = propose_detour(problem, initial, original.states[1:], opponent,
                            lambda _: 0, SearchLimits(), heuristic="zero")
    assert detour is not None
    assert len(detour.actions) > len(original.actions)
    assert detour.total_cost == 2 * len(detour.actions)
    assert sum(threat_cost(s.position, opponent) for s in detour.states[1:5]) < sum(
        threat_cost(s.position, opponent) for s in original.states[1:5])
    assert problem.is_goal(detour.states[-1])
