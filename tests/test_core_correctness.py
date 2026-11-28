"""Phase 01 regression tests: queries, transactions, ownership and checkpoints."""
from argparse import Namespace
from copy import deepcopy
from dataclasses import replace
import pickle

import numpy as np
import pytest
import torch

from cluedo_rl.belief import Belief
from cluedo_rl.cards import TRIPLES
from cluedo_rl.dashboard import Companion, Dashboard
from cluedo_rl.game import Action, Event, Game
from cluedo_rl.policy import ActorCritic, load_checkpoint, save_checkpoint


def snapshot(obj):
    return pickle.dumps(obj, protocol=5)


@pytest.mark.parametrize("factory", [tuple, list, iter])
def test_action_canonicalizes_once(factory):
    assert Action("suggest", factory([0, 6, 12])).cards == (0, 6, 12)


@pytest.mark.parametrize("cards", [
    [0.0, 6, 12], [False, 6, 12], [np.bool_(False), 6, 12],
    [0, 6.9, 12], ["0", 6, 12], [-1, 6, 12], [6, 0, 12],
    [0, 6, 21], [0, 6], [0, 6, 12, 13], None,
])
def test_action_rejects_invalid_ids(cards):
    with pytest.raises(ValueError):
        Action("suggest", cards)


def answered_action(game):
    return next(Action("suggest", tuple(t)) for t in TRIPLES
                if any(c in game.hands[(game.current + 1) % game.n_players] for c in t))


@pytest.mark.parametrize("failure", ["invalid", "exception", "reveal"])
def test_game_step_failure_is_atomic_and_retry_reproducible(failure):
    game = Game(seed=19, starting_player=0)
    action = answered_action(game)
    control = deepcopy(game)
    before = snapshot(game.__dict__)
    rng = game.rng

    def broken(view):
        assert view.events[-1].kind == "suggest"
        if failure == "exception":
            raise RuntimeError("callback failed")
        return (0, 6, 99)

    def broken_reveal(*args):
        raise RuntimeError("reveal failed")

    with pytest.raises((ValueError, RuntimeError)):
        game.step(action, reveal=broken_reveal if failure == "reveal" else None,
                  accuse_after=broken)
    assert snapshot(game.__dict__) == before
    assert game.rng is rng
    assert game.step(action) == control.step(action)
    assert snapshot(game.__dict__) == snapshot(control.__dict__)


@pytest.mark.parametrize("result", ["none", "correct", "wrong"])
def test_successful_callback_commits_one_turn(result):
    game = Game(seed=19, starting_player=0)
    cards = None if result == "none" else game.envelope
    if result == "wrong":
        cards = next(tuple(t) for t in TRIPLES if tuple(t) != game.envelope)
    event = game.step(answered_action(game), accuse_after=lambda view: cards)
    assert game.turn == 1
    assert len(game._events) == (1 if result == "none" else 2)
    assert all(e.turn == 0 for e in game._events)
    assert event is game._events[-1]
    assert game.done == (result == "correct")
    assert game.active[0] == (result != "wrong")


@pytest.mark.parametrize("players", [3, 4])
@pytest.mark.parametrize("invalid", ["observer", "game", "hand", "sizes", "history", "rewind"])
def test_belief_rejects_foreign_or_changed_view_without_mutation(players, invalid):
    game = Game(players, seed=19, starting_player=0)
    belief = Belief(game.view(0), particles=8, seed=9, sweeps=1)
    game.step(answered_action(game))
    belief.update(game.view(0))
    view = game.view(0)
    if invalid == "observer":
        bad = game.view(1)
    elif invalid == "game":
        # Even an identical deal/seed belongs to a different game.
        other = Game(players, seed=19, starting_player=0)
        other.step(answered_action(other))
        bad = other.view(0)
    elif invalid == "hand":
        bad = replace(view, hand=tuple(c for c in range(21) if c not in view.hand)[:len(view.hand)])
    elif invalid == "sizes":
        bad = replace(view, hand_sizes=tuple(reversed(view.hand_sizes[:-1])) + (99,))
    elif invalid == "history":
        bad = replace(view, events=(replace(view.events[0], actor=2),))
    else:
        bad = replace(view, events=())
    before = snapshot(belief)
    with pytest.raises(ValueError):
        belief.update(bad)
    assert snapshot(belief) == before


@pytest.mark.parametrize("players", [3, 4])
def test_identical_view_does_not_resample_or_change_rng(players):
    game = Game(players, seed=19)
    belief = Belief(game.view(0), particles=8, seed=9, sweeps=1)
    before = snapshot(belief)
    belief.update(game.view(0))
    assert snapshot(belief) == before


@pytest.mark.parametrize("players", [3, 4])
def test_dashboard_queries_do_not_touch_playing_agents(players):
    app = Dashboard("models/cluedo_ppo.pt", particles=8)
    app.new_sim(dict(players=players, seed=33))
    app.agents[0].prepare(app.sim.view(0))
    before = [snapshot((a.belief, a.rng)) for a in app.agents]
    rng = torch.get_rng_state().clone()
    for viewer in [0, 1, players - 1, 0]:
        app.mutate("/api/sim/viewer", dict(viewer=viewer))
        app.state("sim")
    assert [snapshot((a.belief, a.rng)) for a in app.agents] == before
    assert torch.equal(torch.get_rng_state(), rng)


@pytest.mark.parametrize("players", [3, 4])
def test_cli_dashboard_trajectory_equivalence_with_queries(players, monkeypatch, capsys):
    from cluedo_rl import cli
    captured = []

    def capture_game(*args, **kwargs):
        game = Game(*args, **kwargs)
        captured.append(game)
        return game

    monkeypatch.setattr(cli, "Game", capture_game)
    cli.play(Namespace(checkpoint="models/cluedo_ppo.pt", human=None, players=players,
                       seed=33, particles=8, sweeps=96, max_turns=8,
                       viewer=0, hints=False, log=None))
    capsys.readouterr()
    expected = captured[0]
    app = Dashboard("models/cluedo_ppo.pt", particles=8)
    app.new_sim(dict(players=players, seed=33))
    app.sim.max_turns = 8
    while not app.sim.done:
        for viewer in [players - 1, 0, 1, 0]:
            app.mutate("/api/sim/viewer", dict(viewer=viewer))
            app.state("sim")
        app.mutate("/api/sim/step", {})
    assert app.sim._events == expected._events
    assert app.sim._revealed == expected._revealed
    assert app.sim.rng.bit_generator.state == expected.rng.bit_generator.state
    assert (app.sim.turn, app.sim.current, app.sim.active, app.sim.winner) == (
        expected.turn, expected.current, expected.active, expected.winner)


def test_starter_checkpoint_has_explanatory_architecture_error():
    with pytest.raises(ValueError, match="(?i)architecture.*starter|starter.*architecture"):
        load_checkpoint("runs/starter/latest.pt")


def test_current_checkpoint_still_loads():
    model, payload = load_checkpoint("models/cluedo_ppo.pt")
    assert isinstance(model, ActorCritic) and not model.training
    assert "feature_residual.weight" in payload["state_dict"]


def test_checkpoint_architecture_version_is_saved_and_validated(tmp_path):
    path = tmp_path / "model.pt"
    save_checkpoint(path, ActorCritic(16))
    payload = torch.load(path, weights_only=True)
    assert payload.get("architecture_version") is not None
    payload["architecture_version"] = 999
    torch.save(payload, path)
    with pytest.raises(ValueError, match="(?i)architecture"):
        load_checkpoint(path)


def test_checkpoint_bad_shape_has_explanatory_error(tmp_path):
    path = tmp_path / "model.pt"
    save_checkpoint(path, ActorCritic(16))
    payload = torch.load(path, weights_only=True)
    payload["state_dict"]["feature_residual.weight"] = torch.zeros(1, 12)
    torch.save(payload, path)
    with pytest.raises(ValueError, match="(?i)architecture|shape"):
        load_checkpoint(path)


def test_companion_sessions_have_independent_belief_ownership():
    game = Game(seed=19)
    config = dict(players=3, seat=0, hand=list(game.hands[0]))
    first = Companion(config, particles=8)
    second = Companion(config, particles=8)
    with pytest.raises(ValueError, match="game"):
        first.belief.update(second.view)


@pytest.mark.parametrize("players", [3, 4])
def test_belief_rejects_changed_prefix_even_when_history_grows(players):
    game = Game(players, seed=19, starting_player=0)
    game.step(answered_action(game))
    belief = Belief(game.view(0), particles=8, seed=9, sweeps=1)
    game.step(answered_action(game))
    view = game.view(0)
    bad = replace(view, events=(replace(view.events[0], actor=2),) + view.events[1:])
    before = snapshot(belief)
    with pytest.raises(ValueError, match="History"):
        belief.update(bad)
    assert snapshot(belief) == before
    belief.update(view)
    updated = snapshot(belief)
    belief.update(view)
    assert snapshot(belief) == updated


@pytest.mark.parametrize("players", [3, 4])
def test_contradictory_append_does_not_corrupt_belief(players):
    game = Game(players, seed=19, starting_player=0)
    view = game.view(0)
    belief = Belief(view, particles=8, seed=9, sweeps=1)
    cards = next(tuple(t) for t in TRIPLES if any(c in view.hand for c in t))
    bad = replace(view, events=(Event(0, 1, "accuse", cards, correct=True),))
    before = snapshot(belief)
    with pytest.raises(ValueError):
        belief.update(bad)
    assert snapshot(belief) == before
    game.step(answered_action(game))
    belief.update(game.view(0))
    assert belief.knowledge.valid(belief.worlds).all()


def test_callback_failure_restores_existing_history_and_all_game_fields():
    game = Game(seed=19, starting_player=0)
    game.step(answered_action(game))
    before = snapshot(game.__dict__)

    def broken(view):
        game.active[0] = False
        game.current = 2
        game.turn = 99
        game.done = True
        game.winner = 2
        game.rng.random(7)
        raise RuntimeError("callback failed")

    with pytest.raises(RuntimeError):
        game.step(answered_action(game), accuse_after=broken)
    assert snapshot(game.__dict__) == before


@pytest.mark.parametrize("players", [3, 4])
def test_hidden_deal_changes_do_not_change_observation_or_action(players):
    from cluedo_rl.agents import observe
    from cluedo_rl.policy import RLAgent
    game = Game(players, seed=19, starting_player=0)
    other = deepcopy(game)
    # Swap an envelope card with an unseen opponent card of the same category.
    replacement = game.hands[1][0]
    category = 0 if replacement < 6 else 1 if replacement < 12 else 2
    envelope = list(other.envelope)
    old = envelope[category]
    envelope[category] = replacement
    other.envelope = tuple(envelope)
    hands = list(other.hands)
    hands[1] = tuple(sorted(old if c == replacement else c for c in hands[1]))
    other.hands = tuple(hands)
    assert other.envelope != game.envelope
    assert other.view(0) == game.view(0)
    model = load_checkpoint("models/cluedo_ppo.pt")[0]
    agents = [RLAgent(model, particles=8, sweeps=1, seed=9) for _ in range(2)]
    observations = [observe(g.view(0), a.prepare(g.view(0))) for a, g in zip(agents, (game, other))]
    assert np.array_equal(observations[0].global_features, observations[1].global_features)
    assert np.array_equal(observations[0].candidates, observations[1].candidates)
    assert np.array_equal(observations[0].mask, observations[1].mask)
    assert agents[0].act(game.view(0)) == agents[1].act(other.view(0))


def test_numpy_integer_action_and_checkpoint_loading_preserve_rng():
    assert Action("accuse", np.array([0, 6, 12], dtype=np.int16)).cards == (0, 6, 12)
    before = torch.get_rng_state().clone()
    load_checkpoint("models/cluedo_ppo.pt")
    assert torch.equal(before, torch.get_rng_state())
