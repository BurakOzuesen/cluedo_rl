"""Rules engine. Views are immutable and contain no hidden state references.

Movement is deliberately abstracted: every room is available every turn.
Eliminated players keep their cards and must still refute suggestions.
"""

from dataclasses import dataclass, replace
from copy import deepcopy
from numbers import Integral
from typing import Callable
from uuid import uuid4
import numpy as np

from .cards import CATEGORIES, TRIPLES, triple_id


@dataclass(frozen=True)
class Action:
    kind: str
    cards: tuple[int, int, int]

    def __post_init__(self):
        if self.kind not in ("suggest", "accuse"):
            raise ValueError("Action must be suggest or accuse")
        try:
            cards = tuple(self.cards)
        except TypeError as exc:
            raise ValueError("Cards must contain three integer card IDs") from exc
        if len(cards) != 3 or any(isinstance(c, (bool, np.bool_)) or not isinstance(c, Integral)
                                  for c in cards):
            raise ValueError("Cards must contain three integer card IDs")
        cards = tuple(int(c) for c in cards)
        triple_id(cards)
        object.__setattr__(self, "cards", cards)


@dataclass(frozen=True)
class Event:
    turn: int
    actor: int
    kind: str
    cards: tuple[int, int, int]
    passed: tuple[int, ...] = ()
    responder: int | None = None
    shown: int | None = None
    correct: bool | None = None


@dataclass(frozen=True)
class View:
    seat: int
    n_players: int
    hand: tuple[int, ...]
    hand_sizes: tuple[int, ...]
    active: tuple[bool, ...]
    current: int
    turn: int
    max_turns: int
    events: tuple[Event, ...]
    done: bool
    winner: int | None
    # Opaque session identity, independent of the deal and gameplay RNG.
    # None preserves compatibility with manually constructed legacy Views.
    game_id: str | None = None


class Game:
    def __init__(self, n_players=3, seed=None, max_turns=150, starting_player=None):
        if not 3 <= n_players <= 6:
            raise ValueError("Cluedo supports 3 to 6 players")
        if max_turns < 1:
            raise ValueError("max_turns must be positive")
        self.rng = np.random.default_rng(seed)
        self.game_id = uuid4().hex
        self.n_players = n_players
        self.envelope = tuple(int(self.rng.choice(cat)) for cat in CATEGORIES)
        deck = [c for c in range(21) if c not in self.envelope]
        self.rng.shuffle(deck)
        self.hands = tuple(tuple(sorted(deck[p::n_players])) for p in range(n_players))
        self.active = [True] * n_players
        self.current = int(self.rng.integers(n_players)) if starting_player is None else starting_player
        if not 0 <= self.current < n_players:
            raise ValueError("Invalid starting player")
        self.max_turns = max_turns
        self.turn = 0
        self.done = False
        self.winner = None
        self._events: list[Event] = []
        self._revealed: dict[tuple[int, int], set[int]] = {}

    def view(self, seat: int) -> View:
        if not 0 <= seat < self.n_players:
            raise ValueError("Invalid seat")
        events = tuple(e if e.actor == seat or e.responder == seat else replace(e, shown=None)
                       for e in self._events)
        return View(seat, self.n_players, self.hands[seat], tuple(map(len, self.hands)),
                    tuple(self.active), self.current, self.turn, self.max_turns, events, self.done, self.winner,
                    self.game_id)

    def step(self, action: Action, reveal: Callable | None = None,
             accuse_after: Callable | None = None) -> Event:
        """Play a turn, optionally accuse after privately seeing a refutation.

        accuse_after receives only the actor's updated View and returns a
        suspect/weapon/room tuple or None. Both events belong to the same turn.
        Failures restore all game-owned state, including its RNG. External
        state owned by callbacks is the callback author's responsibility.
        """
        snapshot = deepcopy(self.__dict__)
        rng = self.rng
        try:
            return self._step(action, reveal, accuse_after)
        except BaseException:
            rng.bit_generator.state = snapshot["rng"].bit_generator.state
            snapshot["rng"] = rng
            self.__dict__.clear()
            self.__dict__.update(snapshot)
            raise

    def _step(self, action, reveal, accuse_after):
        if self.done:
            raise RuntimeError("Game is over")
        actor = self.current
        if action.kind == "accuse":
            correct = action.cards == self.envelope
            event = Event(self.turn, actor, "accuse", action.cards, correct=correct)
            if correct:
                self.winner, self.done = actor, True
            else:
                self.active[actor] = False
                self.done = not any(self.active)
        else:
            passed, responder, shown = [], None, None
            for offset in range(1, self.n_players):
                p = (actor + offset) % self.n_players
                eligible = tuple(c for c in action.cards if c in self.hands[p])
                if not eligible:
                    passed.append(p)
                    continue
                responder = p
                previous = self._revealed.setdefault((p, actor), set())
                if reveal is None:
                    # Reveal a previously exposed card when possible, to disclose less.
                    repeat = tuple(c for c in eligible if c in previous)
                    shown = int(self.rng.choice(repeat or eligible))
                else:
                    # Callback only receives the responder's legitimate information.
                    shown = int(reveal(self.view(p), actor, action.cards, eligible, frozenset(previous)))
                    if shown not in eligible:
                        raise ValueError("Refutation must show a matching card from the responder's hand")
                previous.add(shown)
                break
            event = Event(self.turn, actor, "suggest", action.cards, tuple(passed), responder, shown)
        self._events.append(event)
        if action.kind == "suggest" and accuse_after is not None:
            cards = accuse_after(self.view(actor))
            if cards is not None:
                accusation = Action("accuse", cards)
                correct = accusation.cards == self.envelope
                event = Event(self.turn, actor, "accuse", accusation.cards, correct=correct)
                self._events.append(event)
                if correct:
                    self.winner, self.done = actor, True
                else:
                    self.active[actor] = False
                    self.done = not any(self.active)
        self.turn += 1
        if self.turn >= self.max_turns:
            self.done = True
        if not self.done:
            self.current = next((actor + i) % self.n_players for i in range(1, self.n_players + 1)
                                if self.active[(actor + i) % self.n_players])
        return event
