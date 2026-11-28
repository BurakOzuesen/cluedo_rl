from dataclasses import replace
from copy import deepcopy
import json

import numpy as np
import pytest
import torch

from cluedo_rl.game import Game
from cluedo_rl.policy import ActorCritic, RLAgent
from cluedo_rl.training import make_opponent
from cluedo_rl.paired_evaluation import (
    EvalConfig, make_cases, rooms_for, seeded_reveal, run_case,
    run_suite, summarize, write_result, untrained_reference, digest,
)


def tiny_config(**kwargs):
    return EvalConfig(players=(4,), games=1, scenarios=("rotating3",),
                      particles=8, sweeps=1, max_turns=4, **kwargs)


def test_schedule_is_reproducible_and_balances_seats_and_starters():
    config = EvalConfig(players=(3,), games=9, scenarios=("all", "rotating3"))
    cases = make_cases(config)
    assert cases == make_cases(config)
    for scenario in config.scenarios:
        selected = [c for c in cases if c.scenario == scenario]
        assert {(c.seat, c.starting_player) for c in selected} == {
            (s, p) for s in range(3) for p in range(3)}
    assert [c.seed for c in cases[:9]] == [c.seed for c in cases[9:]]


@pytest.mark.parametrize("kwargs", [
    dict(players=(2,)), dict(players=(3, 3)), dict(games=0), dict(games=True),
    dict(particles=7), dict(sweeps=0), dict(max_turns=0), dict(seed=-1),
    dict(scenarios=("bogus",)), dict(opponents=("self",)), dict(players=()),
])
def test_invalid_configuration_fails_before_playing(kwargs):
    with pytest.raises(ValueError):
        EvalConfig(**kwargs)


def test_room_plan_is_nonempty_fixed_and_shared_across_variants():
    case = make_cases(tiny_config())[0]
    plan = [rooms_for(case, turn, seat) for turn in range(12) for seat in range(4)]
    assert all(len(r) == 3 and set(r) <= set(range(12, 21)) for r in plan)
    assert rooms_for(case, 0, 0) != rooms_for(case, 4, 0)
    assert rooms_for(replace(case, scenario="fixed3"), 30, 2) == (12, 13, 14)
    assert rooms_for(replace(case, scenario="all"), 0, 0) == tuple(range(12, 21))


def test_reveal_is_repeat_preferred_and_independent_of_call_order():
    game = Game(4, seed=19)
    reveal = seeded_reveal(991)
    view = game.view(1)
    expected = reveal(view, 0, (0, 6, 12), (0, 6), frozenset())
    reveal(replace(view, turn=20), 2, (0, 6, 12), (0, 6), frozenset())
    assert reveal(view, 0, (0, 6, 12), (0, 6), frozenset()) == expected
    assert reveal(view, 0, (0, 6, 12), (0, 6), frozenset({6})) == 6


def test_untrained_reference_keeps_architecture_and_rng_without_touching_weights():
    model = ActorCritic(16)
    with torch.no_grad():
        model.feature_residual.weight.fill_(0.2)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    rng = torch.get_rng_state().clone()
    baseline = untrained_reference(model, 99)
    assert baseline.hidden == model.hidden and not baseline.training
    assert torch.equal(torch.get_rng_state(), rng)
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert not baseline.feature_residual.weight.any()
    global_features = torch.zeros(1, 183)
    candidates = torch.zeros(1, 325, 13)
    candidates[0, :, 0] = torch.linspace(0, 1, 325)
    candidates[0, -1, 12] = 1
    mask = torch.ones(1, 325, dtype=torch.bool)
    logits, _ = baseline(global_features, candidates, mask)
    expected = 32 * candidates[:, :, 0] + 12 * candidates[:, :, 12]
    assert torch.allclose(logits.logits, expected - torch.logsumexp(expected, -1, keepdim=True))


def strip_timing(record):
    record = deepcopy(record)
    record.pop("seconds")
    for decision in record["decisions"]:
        decision.pop("decision_seconds")
        decision.pop("callback_seconds")
    return record


def test_case_replays_and_metrics_do_not_add_belief_updates():
    torch.set_num_threads(1)
    config = tiny_config()
    case = make_cases(config)[0]
    model = ActorCritic(16).eval()
    first = run_case(case, "ppo", model, config)
    second = run_case(case, "ppo", model, config)
    assert strip_timing(first) == strip_timing(second)
    assert first["subject_decisions"] == len(first["decisions"])
    assert first["belief_mode"] == "mcmc"
    assert first["total_turns"] <= config.max_turns
    # A plain game loop with no entropy probes must produce the same history.
    game = Game(case.players, case.seed, config.max_turns, starting_player=case.starting_player)
    agents = [make_opponent(case.opponent, case.seed + p + 1, config.particles, config.sweeps)
              for p in range(case.players)]
    agents[case.seat] = RLAgent(model, seed=case.seed + 100,
                              particles=config.particles, sweeps=config.sweeps)
    while not game.done:
        actor = game.current
        agent = agents[actor]
        action = agent.act(game.view(actor), allowed_rooms=rooms_for(case, game.turn, actor))
        game.step(action, reveal=seeded_reveal(case.seed), accuse_after=agent.after_suggestion)
    from dataclasses import asdict
    assert digest([asdict(e) for e in game._events]) == first["event_trace_sha256"]
    for decision in first["decisions"]:
        if decision["kind"] == "suggest":
            assert decision["cards"][2] in decision["allowed_rooms"]
            assert decision["information_delta_nats"] == pytest.approx(
                decision["entropy_before_nats"] - decision["entropy_after_nats"])


def test_paired_suite_has_identical_initial_conditions_and_does_not_mutate_model():
    model = ActorCritic(16).eval()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    result = run_suite(model, tiny_config())
    assert len(result["records"]) == 3
    assert len({r["initial_deal_sha256"] for r in result["records"]}) == 1
    assert len({r["case_id"] for r in result["records"]}) == 1
    ppo, untrained = [next(r for r in result["records"] if r["variant"] == name)
                      for name in ("ppo", "untrained")]
    assert ppo["event_trace_sha256"] == untrained["event_trace_sha256"]
    assert len(result["paired_comparisons"]) == 2
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert all(s["games"] == 1 and s["seats_balanced"] is False for s in result["summaries"])


def test_summaries_do_not_pool_player_counts_or_room_scenarios():
    config = tiny_config()
    case = make_cases(config)[0]
    row = run_case(case, "info", None, config)
    modified = {**row, "players": 3, "belief_mode": "exact", "case_id": "other"}
    summaries, pairs = summarize([row, modified])
    assert {s["players"] for s in summaries} == {3, 4}
    assert pairs == []


def test_result_writer_is_json_and_never_overwrites_existing_files(tmp_path):
    path = tmp_path / "new" / "pilot.json"
    write_result(path, {"value": 3})
    assert json.loads(path.read_text(encoding="utf-8")) == {"value": 3}
    with pytest.raises(FileExistsError):
        write_result(path, {"value": 4})
    assert json.loads(path.read_text(encoding="utf-8")) == {"value": 3}
