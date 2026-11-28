"""Held-out game evaluation with balanced seats and Wilson intervals."""

import math
import time
import numpy as np
import torch
from .game import Game
from .policy import RLAgent
from .training import make_opponent


def wilson(wins, games):
    z = 1.96
    p = wins / games
    denom = 1 + z * z / games
    center = (p + z * z / (2 * games)) / denom
    half = z * math.sqrt(p * (1 - p) / games + z * z / (4 * games * games)) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def evaluate(model=None, subject="rl", opponents=("random", "logical", "info"), games=30,
             players=3, seed=100000, particles=96, sweeps=48, max_turns=150, progress=None):
    if games < 1:
        raise ValueError("games must be positive")
    torch.set_num_threads(1)
    reports = []
    for opponent in opponents:
        start = time.monotonic()
        wins = draws = wrong = 0
        turns, winning_turns, entropies = [], [], []
        seats = [0] * players
        for i in range(games):
            game_seed = seed + i * 1009
            seat = i % players
            game = Game(players, game_seed, max_turns, starting_player=(i // players) % players)
            agents = [make_opponent(opponent, game_seed + p + 1, particles, sweeps, model) for p in range(players)]
            agents[seat] = (RLAgent(model, seed=game_seed + 100, particles=particles, sweeps=sweeps)
                            if subject == "rl" else make_opponent(subject, game_seed + 100, particles, sweeps))
            while not game.done:
                p = game.current
                event = game.step(agents[p].act(game.view(p)), accuse_after=agents[p].after_suggestion)
                if p == seat and event.kind == "accuse" and not event.correct:
                    wrong += 1
            wins += int(game.winner == seat)
            seats[seat] += int(game.winner == seat)
            draws += int(game.winner is None)
            turns.append(game.turn)
            if game.winner == seat:
                winning_turns.append(game.turn)
            if agents[seat].belief is not None:
                entropies.append(agents[seat].belief.entropy())
            if progress:
                progress(opponent, i + 1, games)
        reports.append(dict(subject=subject, opponent=opponent, games=games, wins=wins,
                            win_rate=wins / games, win_rate_95ci=wilson(wins, games), draws=draws,
                            wrong_accusations=wrong, wins_by_seat=seats,
                            mean_turns=float(np.mean(turns)),
                            mean_winning_turns=float(np.mean(winning_turns)) if winning_turns else None,
                            mean_last_observed_belief_entropy=float(np.mean(entropies)) if entropies else None,
                            seconds=round(time.monotonic() - start, 2)))
    return dict(seed=seed, players=players, particles=particles, sweeps=sweeps,
                max_turns=max_turns, reports=reports)
