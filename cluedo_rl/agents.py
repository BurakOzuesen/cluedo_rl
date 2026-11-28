"""Belief features and information-gain / random opponents."""

from dataclasses import dataclass
import numpy as np
from .belief import Belief
from .cards import TRIPLES, ACCUSE, N_ACTIONS, CATEGORIES
from .game import Action

GLOBAL_DIM = 183
CANDIDATE_DIM = 13


class NoLegalAction(ValueError):
    """No accessible room and no proven accusation are available."""


def legal_rooms(allowed_rooms=None, blocked_rooms=()):
    """Room card IDs (12..20); physical reachability never changes beliefs."""
    def checked(values):
        values = tuple(values)
        if any(isinstance(c, (bool, np.bool_)) or not isinstance(c, (int, np.integer))
               or int(c) not in CATEGORIES[2] for c in values):
            raise ValueError("Room constraints require room card IDs 12..20")
        return {int(c) for c in values}
    allowed = set(CATEGORIES[2]) if allowed_rooms is None else checked(allowed_rooms)
    return tuple(sorted(allowed - checked(blocked_rooms)))


def entropy_counts(counts):
    counts = counts[counts > 0]
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum())


@dataclass
class Observation:
    global_features: np.ndarray
    candidates: np.ndarray
    mask: np.ndarray
    accusation: tuple[int, int, int]

    def action(self, index):
        if not 0 <= index < N_ACTIONS or not self.mask[index]:
            raise ValueError("Illegal policy action")
        cards = self.accusation if index == ACCUSE else tuple(int(c) for c in TRIPLES[index])
        return Action("accuse" if index == ACCUSE else "suggest", cards)


def observe(view, belief, allow_risk=False, allowed_rooms=None, blocked_rooms=()):
    rooms = legal_rooms(allowed_rooms, blocked_rooms)
    belief.update(view)
    worlds = belief.worlds
    n = len(worlds)
    env_ids = belief.envelope_ids()
    _, env_inverse = np.unique(env_ids, return_inverse=True)
    h_env = entropy_counts(np.bincount(env_inverse))
    own = view.seat + 1
    order = [(view.seat + offset) % view.n_players + 1 for offset in range(1, view.n_players)]
    ownership = worlds[:, TRIPLES].transpose(1, 0, 2)  # action, particle, card
    responder = np.zeros((324, n), dtype=np.int8)
    passed = np.zeros((324, n), dtype=np.float32)
    for player in order:
        has = np.any(ownership == player, axis=2)
        waiting = responder == 0
        passed += waiting & ~has
        responder[waiting & has] = player
    known = np.zeros((view.n_players + 1, 21), dtype=bool)
    repeats = np.zeros(324, dtype=np.float32)
    for e in view.events:
        if e.kind == "suggest" and e.actor == view.seat:
            from .cards import triple_id
            repeats[triple_id(e.cards)] += 1
            if e.shown is not None:
                known[e.responder + 1, e.shown] = True
    eligible = (ownership == responder[:, :, None]) & (responder[:, :, None] != 0)
    repeated = eligible & known[responder[:, :, None], TRIPLES[:, None, :]]
    has_repeat = repeated.any(axis=2)
    eligible = np.where(has_repeat[:, :, None], repeated, eligible)
    count = np.maximum(eligible.sum(axis=2), 1)
    candidates = np.zeros((N_ACTIONS, CANDIDATE_DIM), dtype=np.float32)
    n_outcomes = (view.n_players + 1) * 21 + 1
    for action in range(324):
        outcomes = responder[action, :, None] * 21 + TRIPLES[action][None, :] + 1
        weights = eligible[action] / count[action, :, None]
        # A non-refutation is one outcome with unit weight, not three outcomes.
        none = responder[action] == 0
        outcomes[none, 0] = 0
        weights[none, 0] = 1
        joint_ids = env_inverse[:, None] * n_outcomes + outcomes
        joint = np.bincount(joint_ids.ravel(), weights=weights.ravel())
        out = np.bincount(outcomes.ravel(), weights=weights.ravel(), minlength=n_outcomes)
        ig = max(0.0, h_env + entropy_counts(out) - entropy_counts(joint))
        cards = TRIPLES[action]
        candidates[action] = (
            ig / np.log(324), float(none.mean()), passed[action].mean() / (view.n_players - 1),
            np.mean([c in view.hand for c in cards]), 1 / (1 + repeats[action]),
            *(np.mean(worlds[:, c] == 0) for c in cards),
            np.mean(env_ids == action), has_repeat[action].mean(),
            np.mean([int(belief.knowledge.domains[c]).bit_count() / 7 for c in cards]),
            1.0, 0.0,
        )
    marginals = np.zeros((21, 7), dtype=np.float32)
    marginals[:, 0] = (worlds == 0).mean(axis=0)
    for offset in range(view.n_players):
        owner = (view.seat + offset) % view.n_players + 1
        marginals[:, offset + 1] = (worlds == owner).mean(axis=0)
    possible_env = (belief.knowledge.domains & 1).astype(np.float32)
    active = np.zeros(6, np.float32)
    sizes = np.zeros(6, np.float32)
    for offset in range(view.n_players):
        p = (view.seat + offset) % view.n_players
        active[offset] = view.active[p]
        sizes[offset] = view.hand_sizes[p] / 6
    best, confidence = belief.best()
    safe = belief.safe_accusation()
    mask = np.ones(N_ACTIONS, dtype=bool)
    mask[ACCUSE] = safe is not None or allow_risk
    if safe is not None:
        mask[:] = False
        mask[ACCUSE] = True
    mask[:324] &= np.isin(TRIPLES[:, 2], rooms)
    candidates[ACCUSE, 8] = confidence
    candidates[ACCUSE, 12] = 1
    global_features = np.concatenate((marginals.ravel(), possible_env, active, sizes,
                                      [view.turn / view.max_turns, h_env / np.log(324), confidence])).astype(np.float32)
    assert global_features.shape == (GLOBAL_DIM,)
    return Observation(global_features, candidates, mask, safe or best)


class BeliefAgent:
    def __init__(self, seed=None, particles=96, sweeps=48):
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.particles, self.sweeps = particles, sweeps
        self.belief = None

    def prepare(self, view):
        if self.belief is None:
            self.belief = Belief(view, self.particles, self.seed, self.sweeps)
        else:
            self.belief.update(view)
        return self.belief

    def act(self, view, allowed_rooms=None, blocked_rooms=()):
        rooms = legal_rooms(allowed_rooms, blocked_rooms)
        belief = self.prepare(view)
        safe = belief.safe_accusation()
        if safe:
            return Action("accuse", safe)
        obs = observe(view, belief, allowed_rooms=rooms)
        if not obs.mask.any():
            raise NoLegalAction("No accessible room: cannot ask a question this turn")
        scores = np.where(obs.mask[:324], obs.candidates[:324, 0], -np.inf)
        best = np.flatnonzero(scores >= scores.max() - 1e-7)
        return obs.action(int(self.rng.choice(best)))

    def after_suggestion(self, view):
        return self.prepare(view).safe_accusation()


class RandomAgent(BeliefAgent):
    """Random questioning, but logically safe accusations for a fair opponent."""
    def act(self, view, allowed_rooms=None, blocked_rooms=()):
        rooms = legal_rooms(allowed_rooms, blocked_rooms)
        belief = self.prepare(view)
        safe = belief.safe_accusation()
        if safe:
            return Action("accuse", safe)
        choices = np.flatnonzero(np.isin(TRIPLES[:, 2], rooms))
        if not len(choices):
            raise NoLegalAction("No accessible room: cannot ask a question this turn")
        return Action("suggest", tuple(int(c) for c in TRIPLES[self.rng.choice(choices)]))


class LogicalAgent(BeliefAgent):
    """Questions made from cards not yet ruled out of the envelope."""
    def act(self, view, allowed_rooms=None, blocked_rooms=()):
        rooms = legal_rooms(allowed_rooms, blocked_rooms)
        belief = self.prepare(view)
        safe = belief.safe_accusation()
        if safe:
            return Action("accuse", safe)
        possible = np.all((belief.knowledge.domains[TRIPLES] & 1) != 0, axis=1)
        accessible = np.isin(TRIPLES[:, 2], rooms)
        choices = np.flatnonzero(possible & accessible)
        if not len(choices):
            # A known non-envelope room can still reveal useful suspect/weapon cards.
            choices = np.flatnonzero(accessible)
        if not len(choices):
            raise NoLegalAction("No accessible room: cannot ask a question this turn")
        idx = int(self.rng.choice(choices))
        return Action("suggest", tuple(int(c) for c in TRIPLES[idx]))
