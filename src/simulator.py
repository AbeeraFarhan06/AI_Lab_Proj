"""Seeded execution under fog, slipping and a waypoint interceptor.

Only this module reads true terrain during execution. Search and local game
decisions receive optimistic observation-based problems. Every slip invalidates
the route and invokes replanning, including a quick terminal-state check.
"""
from collections import Counter, deque
from dataclasses import asdict, dataclass
import random
from time import perf_counter

import numpy as np

from src.delivery import state_record
from src.game_search import choose_competitive_action
from src.heuristics import distance, make_heuristic
from src.observation import observe, planning_problem
from src.rival import GameState, ReducedGame, interceptor_move
from src.search import SearchLimits, plan_route
from src.slip_tactics import choose_slip_aware_action
from src.state import DELTAS, Action, Direction
from src.threat_route import propose_detour


@dataclass(frozen=True)
class StepResult:
    intended_action: Action | None
    actual_action: Action | None
    state: object
    slipped: bool
    blocked: bool
    movement_cost: float
    toll_paid: int


def simulate_step(problem, state, action, rng, slip_probability=0.22, blocked_attempt_cost=0):
    if not np.isfinite(slip_probability) or not 0 <= slip_probability <= 1:
        raise ValueError("Slip probability must be in [0, 1].")
    if not np.isfinite(blocked_attempt_cost) or blocked_attempt_cost < 0:
        raise ValueError("Blocked-attempt cost must be nonnegative.")
    problem.validate_state(state)
    if action is None:
        return StepResult(None, None, state, False, False, 0.0, 0)
    slipped = rng.random() < slip_probability
    actual = action
    if slipped:
        actual = Action(rng.choice([d for d in Direction if d != action.direction]), action.careful)
    transition = problem.transition(state, actual)
    if transition is None:
        return StepResult(action, actual, state, slipped, True, float(blocked_attempt_cost), 0)
    return StepResult(action, actual, transition.next_state, slipped, False,
                      transition.movement_cost, transition.toll_paid)


def simulate_episode(problem, rules, seed, *, algorithm="astar", heuristic="custom",
                     game_method="alphabeta", weights=None, max_steps=None,
                     rival_position=None, keep_trace=True,
                     traffic_wait_probability=0.0, initial_delay_steps=0,
                     traffic_wait_map=None, rival_head_start_moves=0):
    started = perf_counter()
    if not np.isfinite(traffic_wait_probability) or not 0 <= traffic_wait_probability <= 1:
        raise ValueError("traffic_wait_probability must be between 0 and 1.")
    if type(initial_delay_steps) is not int or initial_delay_steps < 0:
        raise ValueError("initial_delay_steps must be a nonnegative integer.")
    # Separate streams make paired p=0/p>0 scenarios share initial rival spawn.
    movement_rng, spawn_rng = random.Random(seed), random.Random(seed ^ 0xA17E)
    state = problem.initial_state()
    fog = rules["fog"]
    radius = fog["radius"] if fog["enabled"] else sum(problem.grid.shape)
    knowledge = observe(problem.grid, state.position, radius=radius, geometry=fog["geometry"])
    rival_enabled = rules["rival"]["enabled"]
    move_period = rules["rival"].get("move_period", 1)
    if rival_enabled and rival_position is None:
        choices = [tuple(map(int, cell)) for cell in np.argwhere(problem.grid >= 0)
                   if distance(tuple(cell), state.position) >= rules["rival"]["spawn_min_distance"]]
        if not choices:
            choices = [tuple(map(int, cell)) for cell in np.argwhere(problem.grid >= 0)
                       if tuple(cell) != state.position]
        if not choices:
            raise ValueError("No free interceptor spawn cell.")
        rival_position = spawn_rng.choice(choices)
    if rival_enabled:
        problem._check_position(rival_position)
    initial_rival_position = rival_position
    maximum = rules["simulation"]["max_steps"] if max_steps is None else max_steps
    if type(maximum) is not int or maximum < 1:
        raise ValueError("max_steps must be positive.")
    limits = SearchLimits(rules["simulation"]["planning_max_expansions"],
                          rules["simulation"]["planning_max_seconds"], None, 80)
    metrics = {"slips": 0, "replans_caused_by_slip": 0, "replans_caused_by_discovery": 0,
               "replans_caused_by_tactics": 0, "planning_calls": 0, "blocked_moves": 0,
               "precautionary_careful_moves": 0, "slip_tactical_overrides": 0, "threat_detours": 0,
               "movement_cost": 0.0, "toll_used": 0, "steps": 0, "game_nodes": 0,
               "traffic_wait_steps": 0, "initial_delay_steps": initial_delay_steps,
               "elapsed_steps": initial_delay_steps}
    traces, planning_statuses = [], []
    cached_actions, cached_states = [], []
    recent_positions = deque([state.position], maxlen=12)
    known_snapshot, cached_belief, cached_heuristic = None, None, None
    next_detour_turn = 0

    def belief():
        nonlocal known_snapshot, cached_belief, cached_heuristic
        if known_snapshot is None or not np.array_equal(known_snapshot, knowledge.known_grid):
            cached_belief = planning_problem(knowledge, problem.terrain_costs, problem.start,
                                             problem.delivery_stops, problem.toll_rules, problem.fragile_rules,
                                             problem.first_stop, problem.avoid_terrain,
                                             problem.cell_multiplier)
            known_snapshot, cached_heuristic = knowledge.known_grid, None
        return cached_belief

    def replan(reason):
        nonlocal cached_actions, cached_states, cached_heuristic
        metrics["planning_calls"] += 1
        if reason != "initial":
            metrics[f"replans_caused_by_{reason}"] += 1
        provisional = belief()
        if problem.is_goal(state):
            cached_actions, cached_states = [], []
            planning_statuses.append("success")
            return "success"
        if problem.is_failure(state):
            cached_actions, cached_states = [], []
            planning_statuses.append("failed_state")
            return "failed_state"
        if cached_heuristic is None and algorithm in ("astar", "greedy", "weighted_astar"):
            cached_heuristic = make_heuristic(provisional, heuristic)
        result = plan_route(provisional, state, algorithm, heuristic, limits=limits, measure_memory=False,
                            _prepared_heuristic=cached_heuristic)
        planning_statuses.append(result.status)
        cached_actions, cached_states = list(result.actions), list(result.states[1:])
        return result.status

    status, reason = "draw", "step_limit"
    current_plan_status = replan("initial")
    if rival_enabled and type(rival_head_start_moves) is int and rival_head_start_moves > 0:
        # Disruption "rival_swarm": the rival gets extra moves toward the
        # vehicle's route before the vehicle starts.
        for _ in range(rival_head_start_moves):
            ahead = [s.position for s in cached_states] or [state.position]
            rival_position = interceptor_move(
                problem, rival_position, ahead[min(rules["rival"]["lookahead"] - 1, len(ahead) - 1)])
        metrics["rival_head_start_moves"] = rival_head_start_moves
    for step_number in range(maximum):
        if rival_enabled and state.position == rival_position:
            status, reason = "loss", "intercepted"
            break
        if problem.is_failure(state):
            status, reason = "loss", "fragile_parcel_broken"
            break
        if problem.is_goal(state):
            status, reason = "win", "all_delivered"
            break
        if current_plan_status != "success" or not cached_actions:
            status, reason = "draw", f"planning_{current_plan_status}"
            break
        rival_near = rival_enabled and max(abs(rival_position[i] - state.position[i]) for i in (0, 1)) <= rules["rival"]["local_radius"]
        rival_visible = rival_near and knowledge.visible[rival_position]
        detour_mode = rules["simulation"].get("threat_detours", False)
        detour_enabled = detour_mode is True or (
            detour_mode == "stalled" and len(recent_positions) >= 6
            and len(set(list(recent_positions)[-6:])) <= 3
        )
        if rival_visible and algorithm == "astar" and detour_enabled and step_number >= next_detour_turn:
            next_detour_turn = step_number + 3
            provisional = belief()
            if cached_heuristic is None:
                cached_heuristic = make_heuristic(provisional, heuristic)
            detour = propose_detour(provisional, state, cached_states, rival_position,
                                    cached_heuristic, limits, heuristic=heuristic)
            if detour is not None:
                cached_actions, cached_states = list(detour.actions), list(detour.states[1:])
                metrics["threat_detours"] += 1
        intended = cached_actions[0]
        route_positions = [s.position for s in cached_states]
        target = route_positions[min(rules["rival"]["lookahead"] - 1, len(route_positions) - 1)]
        tactical = False
        predicted_capture_probability = None
        if rival_visible:
            local = ReducedGame(belief(), state.position, target, rules["rival"]["local_radius"], weights,
                                recent_visits=Counter(recent_positions), move_period=move_period,
                                progress_bias=rules["rival"].get("progress_bias", True))
            game_state = GameState(state, rival_position, round_index=step_number)
            decision = choose_competitive_action(local, game_state, game_method,
                                                 rules["rival"]["depth"], ordered=True)
            metrics["game_nodes"] += decision.nodes_visited
            intended = decision.action
            probability = rules["slip"]["probability"]
            if rules["simulation"].get("slip_aware_tactics", False) and probability > 0:
                if cached_heuristic is None:
                    cached_heuristic = make_heuristic(local.problem, heuristic)
                assessed = choose_slip_aware_action(
                    local, game_state, intended, probability, cached_heuristic,
                    horizon=rules["simulation"].get("tactical_horizon", 1),
                )
                metrics["slip_tactical_overrides"] += int(assessed.action != intended)
                intended, predicted_capture_probability = assessed.action, assessed.predicted_capture_probability
            tactical = intended != cached_actions[0]
        fragile = problem.fragile_rules
        if (rules["simulation"].get("protect_last_health", True)
                and intended is not None and not intended.careful and rules["slip"]["probability"] > 0
                and fragile is not None and fragile.stop_id not in state.delivered_stops
                and state.fragile_health <= fragile.damage_per_entry):
            # Radius >= 1 reveals adjacent cells. Protect the last health point
            # if any redirected direction could enter observed rough terrain.
            for direction, (dr, dc) in DELTAS.items():
                row, col = state.position[0] + dr, state.position[1] + dc
                if (direction != intended.direction and 0 <= row < problem.grid.shape[0]
                        and 0 <= col < problem.grid.shape[1]
                        and knowledge.known_grid[row, col] in fragile.rough_terrain_codes):
                    intended = Action(intended.direction, True)
                    metrics["precautionary_careful_moves"] += 1
                    break
        executed = simulate_step(problem, state, intended, movement_rng,
                                 rules["slip"]["probability"], rules["slip"]["blocked_attempt_cost"])
        wait_probability = traffic_wait_probability
        if traffic_wait_map is not None:
            # Local traffic (e.g. a public event in one area) on the cell entered.
            wait_probability = max(wait_probability,
                                   float(traffic_wait_map[executed.state.position]))
        traffic_waited = wait_probability > 0 and movement_rng.random() < wait_probability
        state = executed.state
        recent_positions.append(state.position)
        metrics["steps"] = step_number + 1
        metrics["traffic_wait_steps"] += int(traffic_waited)
        metrics["elapsed_steps"] = (
            initial_delay_steps + metrics["steps"] + metrics["traffic_wait_steps"]
        )
        metrics["movement_cost"] += executed.movement_cost
        metrics["toll_used"] += executed.toll_paid
        metrics["slips"] += int(executed.slipped)
        metrics["blocked_moves"] += int(executed.blocked)
        captured_on_agent_move = rival_enabled and state.position == rival_position
        if (rival_enabled and (step_number + 1) % move_period == 0
                and not captured_on_agent_move and not problem.is_goal(state) and not problem.is_failure(state)):
            rival_position = interceptor_move(problem, rival_position, target)
        previous_knowledge = knowledge
        knowledge = observe(problem.grid, state.position, knowledge, radius, fog["geometry"])
        if cached_actions:
            cached_actions.pop(0)
            cached_states.pop(0)
        # Only newly observed route cells can invalidate a provisional route.
        discovered = any(previous_knowledge.known_grid[p] != knowledge.known_grid[p]
                         for p in [s.position for s in cached_states])
        replan_reason = None
        if executed.slipped:
            replan_reason = "slip"
        elif executed.blocked or discovered:
            replan_reason = "discovery"
        elif tactical:
            replan_reason = "tactics"
        if replan_reason:
            current_plan_status = replan(replan_reason)
        if keep_trace:
            traces.append({"step": step_number + 1, "elapsed_steps": metrics["elapsed_steps"],
                           "state": state_record(state),
                           "intended": None if intended is None else asdict(intended),
                           "actual": None if executed.actual_action is None else asdict(executed.actual_action),
                           "slipped": executed.slipped, "blocked": executed.blocked,
                           "movement_cost": executed.movement_cost, "rival_position": rival_position,
                           "replan_reason": replan_reason, "predicted_capture_probability": predicted_capture_probability,
                           "known_cells": int(np.count_nonzero(knowledge.known_grid != -2))})
        if captured_on_agent_move or (rival_enabled and state.position == rival_position):
            status, reason = "loss", "intercepted"
            break
        if problem.is_failure(state):
            status, reason = "loss", "fragile_parcel_broken"
            break
        if problem.is_goal(state):
            status, reason = "win", "all_delivered"
            break
    return {"seed": seed, "status": status, "reason": reason, **metrics,
            "initial_rival_position": initial_rival_position,
            "delivered_stops": sorted(state.delivered_stops), "final_state": state_record(state),
            "planning_statuses": planning_statuses, "trace": traces,
            "runtime_seconds": perf_counter() - started}
