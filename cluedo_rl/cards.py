"""Classic 6 suspect / 6 weapon / 9 room card set."""

from itertools import product
import numpy as np

SUSPECTS = ("Miss Scarlett", "Colonel Mustard", "Mrs White", "Mr Green", "Mrs Peacock", "Professor Plum")
WEAPONS = ("Candlestick", "Dagger", "Lead Pipe", "Revolver", "Rope", "Spanner")
ROOMS = ("Kitchen", "Ballroom", "Conservatory", "Dining Room", "Billiard Room", "Library", "Lounge", "Hall", "Study")
NAMES = SUSPECTS + WEAPONS + ROOMS
CATEGORIES = (tuple(range(6)), tuple(range(6, 12)), tuple(range(12, 21)))
TRIPLES = np.asarray(list(product(*CATEGORIES)), dtype=np.int16)
N_SUGGESTIONS = len(TRIPLES)
ACCUSE = N_SUGGESTIONS
N_ACTIONS = ACCUSE + 1


def triple_id(cards):
    s, w, r = (int(c) for c in cards)
    if s not in CATEGORIES[0] or w not in CATEGORIES[1] or r not in CATEGORIES[2]:
        raise ValueError("Expected one suspect, weapon, and room, in that order")
    return s * 54 + (w - 6) * 9 + r - 12


def describe(cards):
    return " / ".join(NAMES[int(c)] for c in cards)
