"""Paired, inference-only policy ablation; leaves legacy evaluation unchanged.

Run a small pilot with: python -m cluedo_rl.paired_evaluation --output NEW.json
The untrained network retains ActorCritic's information-gain prior. It is not
a random policy. Reports keep exact/MCMC and room scenarios in separate cells.
"""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import torch

from .cards import CATEGORIES
from .evaluation import wilson
from .game import Game
from .policy import ActorCritic, RLAgent, load_checkpoint
from .training import make_opponent


VARIANTS = ("ppo", "untrained", "info")
SCENARIOS = ("all", "fixed3", "rotating3")


@dataclass(frozen=True)
class EvalConfig:
    players: tuple[int, ...] = (3, 4, 6)
    games: int = 1
    opponents: tuple[str, ...] = ("info",)
    scenarios: tuple[str, ...] = ("all", "rotating3")
    seed: int = 910000
    baseline_seed: int = 71
    particles: int = 24
    sweeps: int = 8
    max_turns: int = 60

    def __post_init__(self):
        for field, minimum in (("games", 1), ("seed", 0), ("baseline_seed", 0),
                               ("particles", 8), ("sweeps", 1), ("max_turns", 1)):
            value = getattr(self, field)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{field} must be an integer >= {minimum}")
        for field, allowed in (("players", (3, 4, 5, 6)),
                               ("opponents", ("random", "logical", "info")),
                               ("scenarios", SCENARIOS)):
            values = tuple(getattr(self, field))
            if not values or len(set(values)) != len(values) or any(v not in allowed for v in values):
                raise ValueError(f"{field} must contain distinct values from {allowed}")
            if field == "players" and any(type(v) is not int for v in values):
                raise ValueError("players must contain integers")
            object.__setattr__(self, field, values)


@dataclass(frozen=True)
class Case:
    players: int
    opponent: str
    scenario: str
    index: int
    seed: int
    seat: int
    starting_player: int

    @property
    def case_id(self):
        return f"p{self.players}/{self.opponent}/{self.scenario}/{self.index}"


def make_cases(config):
    return [Case(players, opponent, scenario, i, config.seed + players * 100000 + i * 1009,
                 i % players, (i // players) % players)
            for players in config.players for opponent in config.opponents
            for scenario in config.scenarios for i in range(config.games)]


def rooms_for(case, turn, seat):
    if case.scenario == "all":
        return CATEGORIES[2]
    if case.scenario == "fixed3":
        return (12, 13, 14)
    if case.scenario != "rotating3":
        raise ValueError(f"Unknown room scenario: {case.scenario}")
    offset = (case.seed + turn // case.players + 3 * seat) % 9
    return tuple(sorted(12 + (offset + k) % 9 for k in range(3)))


def seeded_reveal(seed):
    """Repeat-preferred uniform reveals keyed to public turn/actor/responder.

    No shared mutable reveal stream: querying or taking a different earlier
    action cannot shift random draws for a later identical context.
    """
    def reveal(view, actor, cards, eligible, previous):
        repeated = tuple(c for c in eligible if c in previous)
        rng = np.random.default_rng(np.random.SeedSequence([seed, view.turn, actor, view.seat, 5391702]))
        return int(rng.choice(repeated or eligible))
    return reveal


def untrained_reference(model, seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        reference = ActorCritic(model.hidden)
    return reference.eval()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def run_case(case, variant, model, config):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant}")
    if variant != "info" and model is None:
        raise ValueError("A model is required for network variants")
    start = time.perf_counter()
    game = Game(case.players, case.seed, config.max_turns, starting_player=case.starting_player)
    initial_deal = digest(dict(envelope=game.envelope, hands=game.hands))
    agents = [make_opponent(case.opponent, case.seed + p + 1, config.particles, config.sweeps)
              for p in range(case.players)]
    kwargs = dict(seed=case.seed + 100, particles=config.particles, sweeps=config.sweeps)
    agents[case.seat] = (make_opponent("info", **kwargs) if variant == "info"
                         else RLAgent(model, deterministic=True, **kwargs))
    reveal = seeded_reveal(case.seed)
    decisions = []
    while not game.done:
        actor = game.current
        agent = agents[actor]
        view = game.view(actor)
        rooms = rooms_for(case, game.turn, actor)
        before = time.perf_counter()
        action = agent.act(view, allowed_rooms=rooms)
        decision_seconds = time.perf_counter() - before
        # Reading entropy never calls update/prepare, resamples or certifies.
        entropy_before = agent.belief.entropy() if actor == case.seat else None
        callback_seconds = 0.0

        def after_suggestion(updated_view):
            nonlocal callback_seconds
            callback_start = time.perf_counter()
            try:
                return agent.after_suggestion(updated_view)
            finally:
                callback_seconds += time.perf_counter() - callback_start

        game.step(action, reveal=reveal, accuse_after=after_suggestion)
        if actor == case.seat:
            entropy_after = agent.belief.entropy()
            decisions.append(dict(turn=view.turn, kind=action.kind, cards=action.cards,
                                  allowed_rooms=rooms, decision_seconds=decision_seconds,
                                  callback_seconds=callback_seconds,
                                  entropy_before_nats=entropy_before, entropy_after_nats=entropy_after,
                                  information_delta_nats=(entropy_before - entropy_after)
                                  if action.kind == "suggest" else None))
    wrong = sum(e.kind == "accuse" and e.correct is False and e.actor == case.seat for e in game._events)
    subject = agents[case.seat]
    return dict(case_id=case.case_id, players=case.players, opponent=case.opponent,
                scenario=case.scenario, index=case.index, game_seed=case.seed,
                subject_seed=case.seed + 100, opponent_seeds=[case.seed + p + 1 for p in range(case.players)],
                seat=case.seat, starting_player=case.starting_player, variant=variant,
                initial_deal_sha256=initial_deal,
                event_trace_sha256=digest([asdict(e) for e in game._events]),
                belief_mode="exact" if case.players == 3 else "mcmc",
                winner=game.winner, win=game.winner == case.seat, draw=game.winner is None,
                time_limit_reached=game.winner is None and game.turn >= config.max_turns,
                wrong_accusations=wrong, total_turns=game.turn,
                subject_decisions=len(decisions),
                subject_turns_to_win=len(decisions) if game.winner == case.seat else None,
                last_observed_entropy_nats=subject.belief.entropy() if subject.belief is not None else None,
                decisions=decisions, seconds=time.perf_counter() - start)


def mean(values):
    values = list(values)
    return float(np.mean(values)) if values else None


def summarize(records):
    cells = defaultdict(list)
    for record in records:
        cells[(record["players"], record["opponent"], record["scenario"], record["variant"])].append(record)
    summaries = []
    for (players, opponent, scenario, variant), rows in sorted(cells.items()):
        wins = sum(r["win"] for r in rows)
        questions = [d for r in rows for d in r["decisions"] if d["kind"] == "suggest"]
        decisions = [d for r in rows for d in r["decisions"]]
        latencies = [d["decision_seconds"] + d["callback_seconds"] for d in decisions]
        seats = [sum(r["seat"] == seat for r in rows) for seat in range(players)]
        starts = [sum(r["starting_player"] == seat for r in rows) for seat in range(players)]
        summaries.append(dict(players=players, opponent=opponent, scenario=scenario, variant=variant,
                              belief_mode=rows[0]["belief_mode"], games=len(rows), wins=wins,
                              win_rate=wins / len(rows), win_rate_95ci=wilson(wins, len(rows)),
                              draws=sum(r["draw"] for r in rows),
                              time_limits=sum(r["time_limit_reached"] for r in rows),
                              wrong_accusations=sum(r["wrong_accusations"] for r in rows),
                              mean_total_turns=mean(r["total_turns"] for r in rows),
                              mean_subject_decisions=mean(r["subject_decisions"] for r in rows),
                              mean_subject_turns_to_win=mean(r["subject_turns_to_win"] for r in rows if r["win"]),
                              questions=len(questions),
                              mean_question_information_delta_nats=mean(d["information_delta_nats"] for d in questions),
                              mean_decision_seconds=mean(latencies),
                              p95_decision_seconds=float(np.percentile(latencies, 95)) if latencies else None,
                              seat_counts=seats, starting_player_counts=starts,
                              seats_balanced=len(set(seats)) == 1,
                              starters_balanced=len(set(starts)) == 1,
                              seconds=sum(r["seconds"] for r in rows)))
    paired = []
    for (players, opponent, scenario, variant), rows in sorted(cells.items()):
        if variant != "ppo":
            continue
        trained = {r["case_id"]: r for r in rows}
        for baseline in ("untrained", "info"):
            other = {r["case_id"]: r for r in cells.get((players, opponent, scenario, baseline), [])}
            pairs = [(trained[key], other[key]) for key in sorted(trained.keys() & other.keys())]
            if not pairs:
                continue
            paired.append(dict(players=players, opponent=opponent, scenario=scenario,
                               baseline=baseline, pairs=len(pairs),
                               ppo_only_wins=sum(a["win"] and not b["win"] for a, b in pairs),
                               baseline_only_wins=sum(b["win"] and not a["win"] for a, b in pairs),
                               both_win=sum(a["win"] and b["win"] for a, b in pairs),
                               neither_win=sum(not a["win"] and not b["win"] for a, b in pairs),
                               win_rate_difference=mean(int(a["win"]) - int(b["win"]) for a, b in pairs),
                               both_win_mean_subject_turn_difference=mean(
                                   a["subject_turns_to_win"] - b["subject_turns_to_win"]
                                   for a, b in pairs if a["win"] and b["win"])))
    return summaries, paired


def provenance(checkpoint):
    root = Path(__file__).resolve().parent.parent
    def git(*args):
        result = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=False)
        return result.stdout.strip() if result.returncode == 0 else None
    return dict(created_at_utc=datetime.now(timezone.utc).isoformat(),
                python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                platform=platform.platform(), torch_threads=torch.get_num_threads(), device="cpu",
                git_head=git("rev-parse", "HEAD"), git_branch=git("branch", "--show-current"),
                git_status=git("status", "--short"),
                source_sha256={str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sorted((root / "cluedo_rl").rglob("*.py"))},
                checkpoint=str(checkpoint) if checkpoint else None,
                checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() if checkpoint else None)


def run_suite(model, config, checkpoint=None, progress=None):
    torch.set_num_threads(1)
    reference = untrained_reference(model, config.baseline_seed)
    cases = make_cases(config)
    records = []
    for index, case in enumerate(cases):
        # Rotate execution order to reduce systematic warm-up timing bias.
        order = VARIANTS[index % len(VARIANTS):] + VARIANTS[:index % len(VARIANTS)]
        for variant in order:
            selected = reference if variant == "untrained" else model
            records.append(run_case(case, variant, selected, config))
            if progress:
                progress(len(records), len(cases) * len(VARIANTS), records[-1])
    summaries, paired = summarize(records)
    return dict(format="cluedo-paired-evaluation-v1", config=asdict(config), variants=VARIANTS,
                provenance=provenance(checkpoint),
                protocol=dict(policy="deterministic network argmax; existing info agent randomizes near ties",
                              baseline="fresh ActorCritic with zero policy residual and intact 32*IG prior",
                              reveals="repeat-preferred uniform, keyed by seed/turn/actor/responder",
                              rooms="same public global-turn/seat plan for every player and variant",
                              information="before minus after own-question posterior entropy in nats; signed",
                              latency="act plus after_suggestion CPU wall time, including belief work",
                              caveat="Pilot estimates; MCMC entropy may increase. Winning-turn means are conditional on wins."),
                records=records, summaries=summaries, paired_comparisons=paired)


def write_result(path, result):
    path = Path(path)
    serialized = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as output:
        output.write(serialized)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="models/cluedo_ppo.pt")
    parser.add_argument("--output", required=True, help="New JSON file; existing files are never overwritten")
    parser.add_argument("--players", type=int, nargs="+", default=[3, 4, 6])
    parser.add_argument("--games", type=int, default=1, help="Paired cases per player/opponent/room cell")
    parser.add_argument("--opponents", nargs="+", choices=("random", "logical", "info"), default=["info"])
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=["all", "rotating3"])
    parser.add_argument("--seed", type=int, default=910000)
    parser.add_argument("--baseline-seed", type=int, default=71)
    parser.add_argument("--particles", type=int, default=24)
    parser.add_argument("--sweeps", type=int, default=8)
    parser.add_argument("--max-turns", type=int, default=60)
    args = parser.parse_args()
    try:
        config = EvalConfig(**{k: v for k, v in vars(args).items() if k not in ("checkpoint", "output")})
    except ValueError as exc:
        parser.error(str(exc))
    if Path(args.output).exists():
        parser.error("Output already exists; choose a new path to preserve previous results")
    model, _ = load_checkpoint(args.checkpoint)
    def progress(done, total, row):
        print(f"[{done}/{total}] {row['case_id']} {row['variant']}: "
              f"win={row['win']} turns={row['total_turns']} seconds={row['seconds']:.2f}", flush=True)
    result = run_suite(model, config, checkpoint=args.checkpoint, progress=progress)
    write_result(args.output, result)
    print(f"Saved {len(result['records'])} games to {args.output}")


if __name__ == "__main__":
    main()
