from dataclasses import replace
import numpy as np
import pytest
from cluedo_rl.belief import Knowledge, Belief, InconsistentKnowledge, SearchLimit
from cluedo_rl.game import Game, Action, Event
from cluedo_rl.cards import TRIPLES, CATEGORIES
from cluedo_rl.agents import observe, GLOBAL_DIM, CANDIDATE_DIM


def truth_world(game):
    world = np.zeros(21, dtype=np.int8)
    for p, hand in enumerate(game.hands):
        world[list(hand)] = p + 1
    return world


def test_public_passes_and_hidden_disjunction():
    g = Game(4, seed=19, starting_player=0)
    cards = next(tuple(map(int, t)) for t in TRIPLES if any(c in g.hands[2] for c in t)
                 and not any(c in g.hands[1] for c in t))
    e = g.step(Action("suggest", cards))
    k = Knowledge(g.view(3))
    assert all(not k.domains[c] & (1 << 2) for c in cards)
    assert any(set(clause) == {(c, 1 << 3) for c in cards} for clause in k.clauses)
    assert k.valid(truth_world(g))[0]
    own = Knowledge(g.view(0))
    assert own.domains[e.shown] == 1 << 3


def test_disjunction_unit_propagation():
    g = Game(seed=7)
    k = Knowledge(g.view(0))
    # A synthetic logically consistent clause with two known impossible alternatives.
    unknown = next(c for c in g.hands[1])
    a, b = g.hands[0][:2]
    k.clauses.append(((a, 4), (b, 4), (unknown, 4)))
    k.domains = k.propagate(k.domains)
    assert k.domains[unknown] == 4


@pytest.mark.parametrize("players", [3, 4, 5, 6])
def test_particles_constraints_and_truth_survive_history(players):
    g = Game(players, seed=32)
    beliefs = [Belief(g.view(p), particles=24, sweeps=8, seed=p) for p in range(players)]
    rng = np.random.default_rng(16)
    for _ in range(12):
        g.step(Action("suggest", tuple(map(int, TRIPLES[rng.integers(324)]))))
        for p, b in enumerate(beliefs):
            b.update(g.view(p))
            assert b.knowledge.valid(b.worlds).all()
            assert b.knowledge.valid(truth_world(g))[0]
            assert np.isclose(b.distribution().sum(), 1)


def test_certainty_requires_proof_not_particle_agreement():
    g = Game(n_players=4, seed=5, starting_player=0)
    b = Belief(g.view(0), particles=8, seed=1, sweeps=4)
    b.worlds[:] = b.worlds[0]
    assert b.best()[1] == 1.0
    assert b.safe_accusation() is None
    # An unanswered question made entirely from unheld cards proves the envelope.
    g.step(Action("suggest", g.envelope))
    b.update(g.view(0))
    assert b.safe_accusation() == g.envelope


def test_three_player_exact_posterior_and_complete_enumeration():
    g = Game(seed=5, starting_player=0)
    b = Belief(g.view(0), particles=16, seed=3, sweeps=4)
    own = set(g.hands[0])
    triples = [tuple(t) for t in TRIPLES if not any(c in own for c in t)]
    assert len(b.exact_worlds) == len(triples) * 924
    assert b.knowledge.valid(b.exact_worlds).all()
    p = b.distribution()
    assert np.allclose(p[p > 0], 1 / len(triples))
    b.worlds[:] = b.worlds[0]
    assert b.best()[1] < 1 and b.safe_accusation() is None
    g.step(Action("suggest", g.envelope))
    b.update(g.view(0))
    assert b.best() == (g.envelope, 1.0)
    assert b.safe_accusation() == g.envelope


def test_failed_accusation_excluded_and_idempotent_update():
    g = Game(seed=6, starting_player=0)
    wrong = next(tuple(map(int, t)) for t in TRIPLES if tuple(t) != g.envelope
                 and not any(c in g.hands[1] for c in t))
    g.step(Action("accuse", wrong))
    k = Knowledge(g.view(1))
    assert k.solve(forced=[(c, 0) for c in wrong]) is None
    n = len(k.clauses)
    k.update(g.view(1))
    assert len(k.clauses) == n


def test_observation_is_finite_and_no_hidden_information():
    g = Game(seed=10)
    v = g.view(0)
    b1, b2 = [Belief(v, particles=24, seed=3, sweeps=8) for _ in range(2)]
    o1, o2 = observe(v, b1), observe(v, b2)
    assert o1.global_features.shape == (GLOBAL_DIM,)
    assert o1.candidates.shape == (325, CANDIDATE_DIM)
    assert np.isfinite(o1.global_features).all() and np.isfinite(o1.candidates).all()
    assert np.array_equal(o1.candidates, o2.candidates)
    assert not o1.mask[-1]
    with pytest.raises(ValueError):
        o1.action(324)


def test_bounded_search_cannot_claim_a_proof_and_contradictions_fail():
    g = Game(n_players=4, seed=23)
    k = Knowledge(g.view(0))
    with pytest.raises(SearchLimit):
        k.solve(max_nodes=0)
    broken = k.domains.copy()
    broken[0] = 0
    with pytest.raises(InconsistentKnowledge):
        k.propagate(broken)


def test_exact_history_update_matches_fresh_reconstruction():
    g = Game(seed=8)
    b = Belief(g.view(1), particles=16, seed=5, sweeps=4)
    for idx in (17, 63, 210, 23, 120):
        g.step(Action("suggest", tuple(map(int, TRIPLES[idx]))))
        b.update(g.view(1))
    reconstructed = Belief(g.view(1), particles=16, seed=19, sweeps=4)
    assert np.array_equal(b.distribution(), reconstructed.distribution())
    assert np.array_equal(b.knowledge.domains, reconstructed.knowledge.domains)
    assert len(b.exact_worlds) == len(reconstructed.exact_worlds)
