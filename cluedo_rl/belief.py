"""Private logical knowledge, exact three-player deals and constrained MCMC.

Owner 0 is the envelope; player p has owner p+1. Clauses record public
refutations without pretending the observer saw the privately shown card.
Samples are an approximate posterior, not a proof of certainty. Accusations
can be independently certified by bounded exhaustive constraint search.
"""

from itertools import combinations
from copy import deepcopy
import numpy as np
from .cards import CATEGORIES, TRIPLES, triple_id
from .game import View


class InconsistentKnowledge(ValueError):
    pass


class SearchLimit(RuntimeError):
    pass


class Knowledge:
    def __init__(self, view: View):
        self.seat = view.seat
        self.n_players = view.n_players
        self.game_id = view.game_id
        self.hand = tuple(sorted(view.hand))
        self.history = ()
        self.sizes = (3,) + view.hand_sizes
        self.domains = np.full(21, (1 << (view.n_players + 1)) - 1, dtype=np.int32)
        own = 1 << (view.seat + 1)
        for c in range(21):
            self.domains[c] = own if c in view.hand else self.domains[c] & ~own
        self.clauses: list[tuple[tuple[int, int], ...]] = []
        self.seen = 0
        self.version = 0
        self.update(view)

    def update(self, view: View):
        self.validate_view(view)
        before = deepcopy(self.__dict__)
        try:
            self._update(view)
        except BaseException:
            self.__dict__.clear()
            self.__dict__.update(before)
            raise

    def validate_view(self, view: View):
        if view.seat != self.seat or view.n_players != self.n_players:
            raise ValueError("Knowledge belongs to another observer")
        if view.game_id != self.game_id:
            raise ValueError("Knowledge belongs to another game")
        if tuple(sorted(view.hand)) != self.hand or (3,) + tuple(view.hand_sizes) != self.sizes:
            raise ValueError("Knowledge belongs to another hand or deal")
        if len(view.events) < self.seen or tuple(view.events[:self.seen]) != self.history:
            raise ValueError("History must extend the previously observed history")

    def _update(self, view):
        for e in view.events[self.seen:]:
            if e.kind == "suggest":
                for p in e.passed:
                    for c in e.cards:
                        self.domains[c] &= ~(1 << (p + 1))
                if e.responder is not None:
                    bit = 1 << (e.responder + 1)
                    if e.shown is not None:
                        self.domains[e.shown] &= bit
                    else:
                        self.clauses.append(tuple((c, bit) for c in e.cards))
            elif e.correct is False:
                # At least one accused card is outside the envelope.
                mask = ((1 << (self.n_players + 1)) - 1) & ~1
                self.clauses.append(tuple((c, mask) for c in e.cards))
            elif e.correct is True:
                for c in e.cards:
                    self.domains[c] &= 1
        changed = len(view.events) != self.seen
        self.seen = len(view.events)
        self.domains = self.propagate(self.domains)
        self.version += int(changed)
        self.history = tuple(view.events)

    def propagate(self, domains):
        d = domains.copy()
        groups = [(tuple(range(21)), 1 << owner, size) for owner, size in enumerate(self.sizes)]
        groups += [(cat, 1, 1) for cat in CATEGORIES]
        while True:
            before = d.copy()
            if np.any(d == 0):
                raise InconsistentKnowledge("A card has no legal owner")
            for cards, bit, count in groups:
                possible = [c for c in cards if d[c] & bit]
                fixed = [c for c in possible if d[c] == bit]
                if len(fixed) > count or len(possible) < count:
                    raise InconsistentKnowledge("Card counts cannot be satisfied")
                if len(fixed) == count:
                    for c in possible:
                        if d[c] != bit:
                            d[c] &= ~bit
                elif len(possible) == count:
                    for c in possible:
                        d[c] = bit
            for clause in self.clauses:
                if any(d[c] and (d[c] & ~mask) == 0 for c, mask in clause):
                    continue
                possible = [(c, mask) for c, mask in clause if d[c] & mask]
                if not possible:
                    raise InconsistentKnowledge("A public response cannot be explained")
                if len(possible) == 1:
                    c, mask = possible[0]
                    d[c] &= mask
            if np.array_equal(before, d):
                return d

    def solve(self, rng=None, forced=None, max_nodes=10000):
        """Find a deal, return None if impossible, raise SearchLimit if undecided."""
        nodes = 0
        domains = self.domains.copy()
        if forced:
            for c, owner in forced:
                domains[c] &= 1 << owner

        def visit(d):
            nonlocal nodes
            nodes += 1
            if nodes > max_nodes:
                raise SearchLimit("Constraint search exhausted its node budget")
            try:
                d = self.propagate(d)
            except InconsistentKnowledge:
                return None
            options = [(int(mask).bit_count(), c) for c, mask in enumerate(d) if mask & (mask - 1)]
            if not options:
                return np.asarray([int(mask).bit_length() - 1 for mask in d], dtype=np.int8)
            minimum = min(x[0] for x in options)
            choices = [c for size, c in options if size == minimum]
            c = choices[0] if rng is None else int(rng.choice(choices))
            owners = [p for p in range(self.n_players + 1) if d[c] & (1 << p)]
            if rng is not None:
                rng.shuffle(owners)
            for p in owners:
                child = d.copy()
                child[c] = 1 << p
                result = visit(child)
                if result is not None:
                    return result
            return None

        return visit(domains)

    def valid(self, worlds):
        worlds = np.atleast_2d(worlds)
        valid = np.all((self.domains[None, :] & (1 << worlds)) != 0, axis=1)
        for owner, count in enumerate(self.sizes):
            valid &= (worlds == owner).sum(axis=1) == count
        for cat in CATEGORIES:
            valid &= (worlds[:, cat] == 0).sum(axis=1) == 1
        for clause in self.clauses:
            valid &= np.any(np.stack([(mask & (1 << worlds[:, c])) != 0 for c, mask in clause]), axis=0)
        return valid

    def certify(self, cards, max_nodes=3000):
        """True only when every alternative envelope card is proven impossible."""
        triple_id(cards)
        if self.solve(forced=[(c, 0) for c in cards], max_nodes=max_nodes) is None:
            return False
        for category, selected in zip(CATEGORIES, cards):
            for c in category:
                if c != selected and self.domains[c] & 1:
                    try:
                        if self.solve(forced=[(c, 0)], max_nodes=max_nodes) is not None:
                            return False
                    except SearchLimit:
                        return False
        return True


class Belief:
    def __init__(self, view, particles=96, seed=None, sweeps=48):
        if particles < 8 or sweeps < 1:
            raise ValueError("Need at least 8 particles and one MCMC sweep")
        self.knowledge = Knowledge(view)
        self.rng = np.random.default_rng(seed)
        self.n = particles
        self.sweeps = sweeps
        self.worlds = None
        self.exact_worlds = self._enumerate_three_player_deals(view) if view.n_players == 3 else None
        self.last_events = -1
        self.certified = None
        self.update(view)

    @staticmethod
    def _enumerate_three_player_deals(view):
        """All equally likely deals given a six-card hand: at most 115,500."""
        own = set(view.hand)
        opponents = [p + 1 for p in range(3) if p != view.seat]
        choose = np.asarray(list(combinations(range(12), 6)), dtype=np.int16)
        rows = np.arange(len(choose))[:, None]
        chunks = []
        for envelope in TRIPLES:
            if any(int(c) in own for c in envelope):
                continue
            remaining = np.asarray([c for c in range(21) if c not in own and c not in envelope])
            chunk = np.full((len(choose), 21), opponents[1], dtype=np.int8)
            chunk[:, list(own)] = view.seat + 1
            chunk[:, envelope] = 0
            chunk[rows, remaining[choose]] = opponents[0]
            chunks.append(chunk)
        return np.concatenate(chunks)

    def update(self, view):
        # Validate identity and the entire known prefix before the fast path.
        self.knowledge.validate_view(view)
        if self.last_events == len(view.events):
            return
        before = self.__dict__.copy()
        before["knowledge"] = deepcopy(self.knowledge)
        rng_state = deepcopy(self.rng.bit_generator.state)
        try:
            self._update(view)
        except BaseException:
            self.rng.bit_generator.state = rng_state
            self.__dict__.clear()
            self.__dict__.update(before)
            raise

    def _update(self, view):
        self.knowledge.update(view)
        if self.exact_worlds is not None:
            self.exact_worlds = self.exact_worlds[self.knowledge.valid(self.exact_worlds)]
            if not len(self.exact_worlds):
                raise InconsistentKnowledge("No deal explains this history")
            self.worlds = self.exact_worlds[self.rng.integers(len(self.exact_worlds), size=self.n)].copy()
            self.exact_distribution = np.bincount(self._envelope_ids(self.exact_worlds), minlength=324) / len(self.exact_worlds)
            self.last_events = len(view.events)
            self.certified = None
            return
        survivors = None if self.worlds is None else self.worlds[self.knowledge.valid(self.worlds)]
        fresh = survivors is None or len(survivors) == 0
        if fresh:
            world = self.knowledge.solve(self.rng, max_nodes=100000)
            if world is None:
                raise InconsistentKnowledge("No deal explains this history")
            self.worlds = np.repeat(world[None, :], self.n, axis=0)
        else:
            self.worlds = survivors[self.rng.integers(len(survivors), size=self.n)].copy()
        # Symmetric card swaps preserve hand sizes. All other constraints are checked.
        # Occasional 3-cycles connect regions that pair swaps alone may not reach.
        for step in range(max(240, self.sweeps) if fresh else self.sweeps):
            proposal = self.worlds.copy()
            a = self.rng.integers(21, size=self.n)
            b = self.rng.integers(21, size=self.n)
            rows = np.arange(self.n)
            proposal[rows, a], proposal[rows, b] = self.worlds[rows, b], self.worlds[rows, a]
            if step % 4 == 0:
                c = self.rng.integers(21, size=self.n)
                # Composition of two random transpositions has a symmetric inverse distribution.
                temp = proposal[rows, b].copy()
                proposal[rows, b] = proposal[rows, c]
                proposal[rows, c] = temp
            if step % 31 == 30:
                # A uniform whole-deal permutation makes every legal deal reachable,
                # even when local moves cannot cross a tightly constrained region.
                permutation = self.rng.random((self.n, 21)).argsort(axis=1)
                proposal = np.take_along_axis(self.worlds, permutation, axis=1)
            valid = self.knowledge.valid(proposal)
            self.worlds[valid] = proposal[valid]
        self.last_events = len(view.events)
        self.certified = None

    def envelope_ids(self):
        return self._envelope_ids(self.worlds)

    @staticmethod
    def _envelope_ids(worlds):
        cards = [np.argmax(worlds[:, cat] == 0, axis=1) for cat in CATEGORIES]
        return cards[0] * 54 + cards[1] * 9 + cards[2]

    def distribution(self):
        if self.exact_worlds is not None:
            return self.exact_distribution.copy()
        return np.bincount(self.envelope_ids(), minlength=324) / self.n

    def entropy(self):
        p = self.distribution()
        p = p[p > 0]
        return float(-(p * np.log(p)).sum())

    def best(self):
        p = self.distribution()
        idx = int(np.argmax(p))
        return tuple(int(c) for c in TRIPLES[idx]), float(p[idx])

    def hypotheses(self, count=5):
        """Ranked approximate envelope probabilities, for hints or a future UI."""
        p = self.distribution()
        indices = np.argsort(-p)[:max(0, count)]
        return [(tuple(int(c) for c in TRIPLES[i]), float(p[i])) for i in indices if p[i] > 0]

    def safe_accusation(self):
        if self.certified is not None:
            return self.certified or None
        cards, confidence = self.best()
        if self.exact_worlds is not None:
            self.certified = cards if confidence == 1.0 else False
            return self.certified or None
        if confidence >= 0.8:
            try:
                if self.knowledge.certify(cards):
                    self.certified = cards
                    return cards
            except SearchLimit:
                pass
        self.certified = False
        return None
