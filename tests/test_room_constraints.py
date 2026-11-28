import numpy as np
import pytest
import torch

from cluedo_rl.agents import BeliefAgent, LogicalAgent, RandomAgent, NoLegalAction, legal_rooms, observe
from cluedo_rl.cards import CATEGORIES, TRIPLES
from cluedo_rl.dashboard import Dashboard
from cluedo_rl.game import Game, Action
from cluedo_rl.policy import RLAgent, load_checkpoint


@pytest.fixture(scope="module")
def model():
    torch.set_num_threads(1)
    return load_checkpoint("models/cluedo_ppo.pt")[0]


def test_policy_reoptimizes_the_full_question_over_accessible_rooms(model):
    game = Game(seed=7, starting_player=0)
    agent = RLAgent(model, seed=9, particles=32)
    view = game.view(0)
    unrestricted = agent.act(view)
    # Exclude the formerly preferred room and leave two alternatives.
    rooms = tuple(r for r in CATEGORIES[2] if r != unrestricted.cards[2])[:2]
    belief = agent.prepare(view)
    old_distribution = belief.distribution()
    obs = observe(view, belief, allowed_rooms=rooms)
    with torch.no_grad():
        dist, _ = model(torch.from_numpy(obs.global_features[None]),
                        torch.from_numpy(obs.candidates[None]), torch.from_numpy(obs.mask[None]))
    probabilities = dist.probs[0].numpy()
    assert np.all(probabilities[:324][~np.isin(TRIPLES[:, 2], rooms)] == 0)
    action = agent.act(view, allowed_rooms=rooms)
    assert action.cards == obs.action(int(np.argmax(probabilities))).cards
    assert action.cards[2] in rooms and action.cards[2] != unrestricted.cards[2]
    assert np.array_equal(belief.distribution(), old_distribution)


@pytest.mark.parametrize("kind", ["rl", "info", "logical", "random"])
def test_all_agents_respect_allow_and_block_lists_and_empty_choices(model, kind):
    game = Game(seed=7)
    cls = {"info": BeliefAgent, "logical": LogicalAgent, "random": RandomAgent}
    agent = RLAgent(model, particles=24) if kind == "rl" else cls[kind](particles=24)
    v = game.view(0)
    action = agent.act(v, allowed_rooms=[12, 13, 14], blocked_rooms=[12, 14])
    assert action.kind == "suggest" and action.cards[2] == 13
    with pytest.raises(NoLegalAction):
        agent.act(v, allowed_rooms=[], blocked_rooms=[])
    # A proven envelope can still be accused when no question room is reachable.
    game.current = 0
    game.step(Action("suggest", game.envelope))
    action = agent.act(game.view(0), allowed_rooms=[])
    assert action.kind == "accuse" and action.cards == game.envelope


def test_room_ids_are_validated_and_blocking_overrides_allowing():
    assert legal_rooms([12, 13, 14], [14, 20]) == (12, 13)
    assert legal_rooms(None, [12]) == tuple(range(13, 21))
    for bad in ([0], [21], [True], [12.0]):
        with pytest.raises(ValueError):
            legal_rooms(bad)


def test_simulated_actions_use_each_players_actual_constraints():
    app = Dashboard("models/cluedo_ppo.pt", particles=24)
    app.new_sim(dict(players=3, seed=77))
    for seat in range(3):
        app.mutate("/api/sim/viewer", {"viewer": seat})
        result = app.mutate("/api/sim/rooms", {"rooms": [12 + seat], "mode": "allow"})
        p = result["prediction"]
        assert p["rooms"] == [12 + seat]
        assert p["legal_question_count"] == 36
        assert p["recommended_room"] == 12 + seat
        assert all(r["policy_probability"] == 0 for r in p["room_choices"] if r["room"] != 12 + seat)
    for _ in range(6):
        app.mutate("/api/sim/step", {})
        for e in app.sim.view(0).events[-2:]:
            if e.kind == "suggest":
                assert e.cards[2] == 12 + e.actor
        if app.sim.done:
            break
    app.new_sim({})
    app.viewer = app.sim.current
    app.mutate("/api/sim/rooms", {"rooms": []})
    before = app.sim.turn
    with pytest.raises(ValueError, match="oda yok"):
        app.mutate("/api/sim/step", {})
    assert app.sim.turn == before


def test_block_rule_roundtrip_room_preferences_and_unreachable_truth():
    game = Game(seed=11, starting_player=0)
    app = Dashboard("models/cluedo_ppo.pt", particles=24)
    config = dict(players=3, seat=0, hand=list(game.hands[0]), hand_sizes=[6, 6, 6])
    app.mutate("/api/assistant/new", config)
    blocked = [game.envelope[2]]
    result = app.mutate("/api/assistant/rooms", {"rooms": blocked, "mode": "block"})
    p = result["prediction"]
    assert game.envelope[2] not in p["rooms"]
    assert p["envelope_marginals"][game.envelope[2]] > 0
    assert np.isclose(sum(r["policy_probability"] for r in p["room_choices"]), 1)
    before = app.companion.export()
    with pytest.raises(ValueError):
        app.mutate("/api/assistant/rooms", {"rooms": [], "mode": "invalid"})
    assert app.companion.export() == before
    result = app.mutate("/api/assistant/import", before)
    assert result["room_rule"] == {"mode": "block", "selected": blocked}
    # Reachability does not rule a room out of the envelope or restrict observations.
    result = app.mutate("/api/assistant/event", dict(actor=0, kind="suggest", cards=list(game.envelope), responder=None))
    assert result["prediction"]["safe"]
    assert result["prediction"]["actions"][0]["kind"] == "accuse"
    app.mutate("/api/assistant/undo", {})
    assert app.companion.room_rule == {"mode": "block", "selected": blocked}
    legacy = {k: v for k, v in before.items() if k != "room_rule"}
    result = app.mutate("/api/assistant/import", legacy)
    assert result["prediction"]["rooms"] == before["rooms"]
