"""Original deterministic Minimax and Alpha-Beta, sharing one game interface."""
from dataclasses import dataclass
from time import perf_counter


@dataclass
class GameDecision:
    action: object
    value: float
    nodes_visited: int
    nodes_expanded: int
    leaves_evaluated: int
    pruned_branches: int
    runtime_seconds: float


def choose_competitive_action(game, state, method="alphabeta", depth=3, ordered=True):
    if method not in ("minimax", "alphabeta") or type(depth) is not int or depth < 0:
        raise ValueError("Choose minimax or alphabeta and a nonnegative depth.")
    started = perf_counter()
    counts = {"visited": 0, "expanded": 0, "leaves": 0, "pruned": 0}

    def visit(node, remaining, alpha, beta):
        counts["visited"] += 1
        if remaining == 0 or game.is_terminal(node):
            counts["leaves"] += 1
            return game.evaluate(node), None
        moves = list(game.moves(node))
        if ordered:
            moves = game.order_moves(node, moves)
        if not moves:
            counts["leaves"] += 1
            return game.evaluate(node), None
        counts["expanded"] += 1
        value = -float("inf") if node.max_turn else float("inf")
        chosen = moves[0]
        for index, move in enumerate(moves):
            score, _ = visit(game.apply(node, move), remaining - 1, alpha, beta)
            if (node.max_turn and score > value) or (not node.max_turn and score < value):
                value, chosen = score, move
            if method == "alphabeta":
                if node.max_turn:
                    alpha = max(alpha, value)
                else:
                    beta = min(beta, value)
                if alpha >= beta:
                    counts["pruned"] += len(moves) - index - 1
                    break
        return value, chosen

    value, action = visit(state, depth, -float("inf"), float("inf"))
    return GameDecision(action, float(value), counts["visited"], counts["expanded"],
                        counts["leaves"], counts["pruned"], perf_counter() - started)
