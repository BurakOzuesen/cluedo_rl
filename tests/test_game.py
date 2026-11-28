from dataclasses import FrozenInstanceError
import numpy as np
import pytest
from cluedo_rl.game import Game, Action
from cluedo_rl.cards import CATEGORIES, TRIPLES


@pytest.mark.parametrize("players", [3, 4, 5, 6])
def test_complete_deal_and_seed(players):
    a = Game(players, seed=81)
    b = Game(players, seed=81)
    cards = list(a.envelope) + [c for hand in a.hands for c in hand]
    assert sorted(cards) == list(range(21))
    assert a.envelope == b.envelope and a.hands == b.hands
    assert all(c in cat for c, cat in zip(a.envelope, CATEGORIES))
    assert max(map(len, a.hands)) - min(map(len, a.hands)) <= 1


def test_private_show_and_ordered_refutation():
    g = Game(4, seed=19, starting_player=0)
    cards = next(tuple(map(int, t)) for t in TRIPLES if any(c in g.hands[2] for c in t)
                 and not any(c in g.hands[1] for c in t))
    event = g.step(Action("suggest", cards))
    assert event.passed == (1,) and event.responder == 2
    assert event.shown in cards and event.shown in g.hands[2]
    assert g.view(0).events[-1].shown == event.shown
    assert g.view(2).events[-1].shown == event.shown
    assert g.view(1).events[-1].shown is None
    assert g.view(3).events[-1].shown is None
    assert not hasattr(g.view(1), "envelope") and not hasattr(g.view(1), "hands")
    with pytest.raises(FrozenInstanceError):
        g.view(0).seat = 9


def test_no_response_and_own_cards_in_suggestion():
    g = Game(seed=4, starting_player=0)
    e = g.step(Action("suggest", g.envelope))
    assert e.passed == (1, 2) and e.responder is None and e.shown is None
    t = next(tuple(map(int, t)) for t in TRIPLES if any(c in g.hands[g.current] for c in t))
    g.step(Action("suggest", t))


def test_eliminated_players_still_refute_and_are_skipped():
    g = Game(seed=9, starting_player=0)
    wrong = next(tuple(map(int, t)) for t in TRIPLES if tuple(t) != g.envelope)
    g.step(Action("accuse", wrong))
    assert not g.active[0] and g.current == 1 and not g.done
    # Player 0 is next after player 2; choose cards that player 2 cannot refute.
    cards = next(tuple(map(int, t)) for t in TRIPLES if any(c in g.hands[0] for c in t)
                 and not any(c in g.hands[2] for c in t))
    e = g.step(Action("suggest", cards))
    assert e.responder == 0
    assert g.current == 2
    g.step(Action("suggest", g.envelope))
    assert g.current == 1


def test_win_invalid_reveal_and_turn_limit():
    g = Game(seed=2, starting_player=0)
    with pytest.raises(ValueError):
        Action("suggest", (0, 1, 12))
    cards = next(tuple(map(int, t)) for t in TRIPLES if any(c in g.hands[1] for c in t))
    with pytest.raises(ValueError):
        g.step(Action("suggest", cards), reveal=lambda *args: -1)
    assert g.turn == 0 and not g.view(0).events
    g.step(Action("accuse", g.envelope))
    assert g.done and g.winner == 0
    with pytest.raises(RuntimeError):
        g.step(Action("accuse", g.envelope))
    g = Game(seed=4, max_turns=1)
    g.step(Action("suggest", g.envelope))
    assert g.done and g.winner is None


def test_optional_accusation_after_private_answer_same_turn():
    g = Game(seed=2, starting_player=0)
    def accuse(view):
        assert view.current == 0 and len(view.events) == 1
        assert view.events[0].kind == "suggest"
        return g.envelope
    event = g.step(Action("suggest", g.envelope), accuse_after=accuse)
    assert event.kind == "accuse" and event.correct
    assert g.turn == 1 and g.winner == 0
    assert [e.turn for e in g.view(0).events] == [0, 0]
