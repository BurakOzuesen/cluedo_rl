from dataclasses import asdict
import json
import threading
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import numpy as np
import pytest

from cluedo_rl.belief import InconsistentKnowledge
from cluedo_rl.cards import TRIPLES
from cluedo_rl.dashboard import Companion, Dashboard
from cluedo_rl.game import Game, Action
from cluedo_rl.web_server import make_server


def setup_for(game, seat=0):
    return dict(players=game.n_players, seat=seat, hand=list(game.hands[seat]),
                hand_sizes=list(map(len, game.hands)), names=[f"P{i}" for i in range(game.n_players)])


def test_external_adapter_matches_real_private_history_and_restores():
    game = Game(seed=33, starting_player=0)
    companion = Companion(setup_for(game), particles=24)
    for idx in (12, 140, 222, 45, 310, 198):
        game.step(Action("suggest", tuple(map(int, TRIPLES[idx]))))
        event = asdict(game.view(0).events[-1])
        companion = companion.edited(event)
    from cluedo_rl.belief import Belief
    expected = Belief(game.view(0), particles=24, seed=55)
    assert np.array_equal(companion.belief.distribution(), expected.distribution())
    exported = json.loads(json.dumps(companion.export()))
    restored = Companion(exported["config"], exported["events"], particles=24)
    assert restored.export() == companion.export()
    assert np.array_equal(restored.belief.distribution(), companion.belief.distribution())
    undo = companion.edited(undo=True)
    assert len(undo.view.events) == 5 and len(companion.view.events) == 6


def test_private_cards_and_contradictory_edit_cannot_corrupt_session():
    game = Game(seed=19, starting_player=0)
    c = Companion(setup_for(game), particles=24)
    cards = next(tuple(map(int, t)) for t in TRIPLES if any(card in game.hands[0] for card in t))
    with pytest.raises(ValueError, match="gizli"):
        c.edited(dict(actor=1, kind="suggest", cards=list(cards), responder=2, shown=cards[0]))
    # Player 0 cannot pass a question containing one of their cards.
    with pytest.raises(InconsistentKnowledge):
        c.edited(dict(actor=1, kind="suggest", cards=list(cards), responder=None, shown=None))
    assert not c.view.events
    with pytest.raises(ValueError):
        Companion({**setup_for(game), "hand": list(game.hands[0])[:-1]}, particles=24)
    with pytest.raises(ValueError):
        c.edited(dict(actor=0, kind="suggest", cards=[0, 6, 12], responder=0))


def test_correct_accusation_is_public_proof_and_wrong_accuser_still_refutes():
    game = Game(seed=17)
    c = Companion(setup_for(game), particles=24)
    wrong = next(list(map(int, t)) for t in TRIPLES if tuple(t) != game.envelope)
    c = c.edited(dict(actor=1, kind="accuse", cards=wrong, correct=False))
    assert not c.view.active[1]
    with pytest.raises(ValueError, match="Elenen"):
        c.edited(dict(actor=1, kind="suggest", cards=list(game.envelope)))
    cards = next(list(map(int, t)) for t in TRIPLES if any(card in game.hands[1] for card in t))
    c = c.edited(dict(actor=0, kind="suggest", cards=cards, responder=1))
    c = c.edited(dict(actor=2, kind="accuse", cards=list(game.envelope), correct=True))
    assert c.view.done and c.view.winner == 2
    assert c.belief.best() == (game.envelope, 1.0)


def test_room_restrictions_mask_policy_but_not_hypotheses_and_empty_rooms():
    app = Dashboard("models/cluedo_ppo.pt", particles=24)
    game = Game(seed=21)
    app.mutate("/api/assistant/new", setup_for(game))
    before = app.state("assistant")["prediction"]["hypotheses"]
    result = app.mutate("/api/assistant/rooms", {"rooms": [15]})
    p = result["prediction"]
    assert p["actions"] and all(a["cards"][2] == 15 for a in p["actions"])
    assert p["hypotheses"] == before
    assert sum(a["policy_probability"] for a in p["actions"]) <= 1.000001
    empty = app.mutate("/api/assistant/rooms", {"rooms": []})
    assert not empty["prediction"]["actions"]
    exported = app.companion.export()
    with pytest.raises(InconsistentKnowledge):
        # An impossible private reveal contradicts the full known hand.
        own = game.hands[0][0]
        cards = next(list(map(int, t)) for t in TRIPLES if own in t)
        app.mutate("/api/assistant/event", dict(actor=1, kind="suggest", cards=cards, responder=None))
    assert app.companion.export() == exported


def test_local_http_roundtrip_static_files_origin_guard_and_no_hidden_truth():
    server = make_server(port=0, particles=24)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    base = f"http://127.0.0.1:{server.server_port}"
    def get(path):
        with urlopen(base + path) as response:
            return response.read()
    def post(path, payload, origin=None):
        headers = {"Content-Type": "application/json"}
        if origin:
            headers["Origin"] = origin
        return urlopen(Request(base + path, json.dumps(payload).encode(), headers))
    try:
        with pytest.raises(OSError):
            make_server(port=server.server_port, particles=24)
        assert b"Cluedo Lab" in get("/")
        assert b"renderPredictions" in get("/app.js")
        assert b"workspace-grid" in get("/style.css")
        state = json.loads(get("/api/state"))
        assert "revealed_envelope" not in state
        assert "hands" not in state["view"] and "envelope" not in state["view"]
        with post("/api/sim/step", {}) as response:
            assert json.load(response)["view"]["turn"] == 1
        with pytest.raises(HTTPError) as blocked:
            post("/api/sim/step", {}, "https://example.com")
        assert blocked.value.code == 403
        with pytest.raises(HTTPError) as invalid:
            post("/api/assistant/new", {"players": 2})
        assert invalid.value.code == 400
        assert json.loads(get("/api/state?mode=assistant"))["initialized"] is False
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=2)
