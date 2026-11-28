"""Local dashboard and a private-observation adapter for external games.

No Steam process access is required: a companion session contains only the
user's hand and manually recorded observations, never an invented full deal.
"""

from dataclasses import asdict, replace
from copy import copy, deepcopy
from pathlib import Path
from threading import RLock
from uuid import uuid4
import json
import math

import numpy as np
import torch

from .agents import observe, legal_rooms, NoLegalAction
from .belief import Belief, InconsistentKnowledge
from .cards import CATEGORIES, NAMES, TRIPLES, ACCUSE, triple_id
from .game import Game, Event, View
from .policy import RLAgent, load_checkpoint


def integer(value, label, low, high):
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"{label}: {low}–{high} arasında tam sayı gerekli.")
    return value


class Companion:
    """Validated, serializable external information set with transactional edits."""

    def __init__(self, config, events=(), particles=192):
        if not isinstance(config, dict):
            raise ValueError("Oyun ayarları bir JSON nesnesi olmalı.")
        n = integer(config.get("players", 3), "Oyuncu sayısı", 3, 6)
        seat = integer(config.get("seat", 0), "Senin koltuğun", 0, n - 1)
        sizes = config.get("hand_sizes", [len(range(p, 18, n)) for p in range(n)])
        if not isinstance(sizes, list) or len(sizes) != n:
            raise ValueError("Her oyuncu için bir el büyüklüğü girilmeli.")
        sizes = [integer(s, "El büyüklüğü", 1, 6) for s in sizes]
        if sum(sizes) != 18:
            raise ValueError("Klasik oyunda oyuncuların elindeki toplam kart sayısı 18 olmalı.")
        hand = config.get("hand", [])
        if not isinstance(hand, list):
            raise ValueError("El bir kart listesi olmalı.")
        hand = [integer(c, "Kart", 0, 20) for c in hand]
        if len(set(hand)) != len(hand) or len(hand) != sizes[seat]:
            raise ValueError(f"Kendi elin için {sizes[seat]} farklı kart seçmelisin.")
        names = config.get("names", [f"Oyuncu {p + 1}" for p in range(n)])
        if not isinstance(names, list) or len(names) != n or any(not isinstance(s, str) or not s.strip() or len(s) > 40 for s in names):
            raise ValueError("Her koltuk için 1–40 karakterlik bir oyuncu adı gerekli.")
        starting = integer(config.get("starting_player", seat), "Başlangıç oyuncusu", 0, n - 1)
        self.config = dict(players=n, seat=seat, hand=sorted(hand), hand_sizes=sizes,
                           names=[s.strip() for s in names], starting_player=starting)
        self.view = View(seat, n, tuple(sorted(hand)), tuple(sizes), (True,) * n,
                         starting, 0, 10000, (), False, None, game_id=uuid4().hex)
        self.particles = particles
        self.rooms = list(CATEGORIES[2])
        self.room_rule = dict(mode="allow", selected=self.rooms.copy())
        for data in events:
            self._append_validated(data)
        self.belief = Belief(self.view, particles=particles, seed=721, sweeps=96)

    def _append_validated(self, data):
        if not isinstance(data, dict):
            raise ValueError("Olay bir JSON nesnesi olmalı.")
        v = self.view
        if v.done:
            raise ValueError("Bu oyun bitti. Son olayı geri alabilir veya yeni oyun açabilirsin.")
        actor = integer(data.get("actor"), "Soran oyuncu", 0, v.n_players - 1)
        if not v.active[actor]:
            raise ValueError("Elenen oyuncu yeni soru soramaz veya suçlayamaz.")
        kind = data.get("kind", "suggest")
        if kind not in ("suggest", "accuse"):
            raise ValueError("Olay soru veya suçlama olmalı.")
        raw = data.get("cards")
        if not isinstance(raw, (list, tuple)) or len(raw) != 3:
            raise ValueError("Bir karakter, silah ve oda seçilmeli.")
        cards = tuple(integer(c, "Kart", 0, 20) for c in raw)
        triple_id(cards)
        active = list(v.active)
        winner, done = None, False
        if kind == "suggest":
            responder = data.get("responder")
            order = [(actor + offset) % v.n_players for offset in range(1, v.n_players)]
            if responder is not None:
                responder = integer(responder, "Cevaplayan", 0, v.n_players - 1)
                if responder == actor:
                    raise ValueError("Soran oyuncu kendi sorusunu çürütemez.")
                passed = tuple(order[:order.index(responder)])
            else:
                passed = tuple(order)
            shown = data.get("shown")
            if shown is not None:
                shown = integer(shown, "Gösterilen kart", 0, 20)
                if responder is None or shown not in cards:
                    raise ValueError("Gösterilen kart sorudaki kartlardan biri olmalı ve cevaplayan seçilmeli.")
                if actor != v.seat and responder != v.seat:
                    raise ValueError("Başkaları arasındaki gizli kartı kaydedemezsin; 'Bilinmiyor' seç.")
                if (responder == v.seat) != (shown in v.hand):
                    raise ValueError("Gösterilen kart, kendi elinle çelişiyor.")
            event = Event(len(v.events), actor, kind, cards, passed, responder, shown)
        else:
            correct = data.get("correct")
            if not isinstance(correct, bool):
                raise ValueError("Suçlamanın doğru veya yanlış olduğunu seçmelisin.")
            if correct:
                winner, done = actor, True
            else:
                active[actor] = False
                done = not any(active)
            event = Event(len(v.events), actor, kind, cards, correct=correct)
        current = next(((actor + i) % v.n_players for i in range(1, v.n_players + 1)
                        if active[(actor + i) % v.n_players]), actor)
        # Turn order is recorded explicitly: omitted turns do not invent passes.
        self.view = replace(v, events=v.events + (event,), turn=len(v.events) + 1,
                            active=tuple(active), current=current, done=done, winner=winner)

    def export(self):
        return dict(format="cluedo-companion-v1", config=self.config, rooms=self.rooms,
                    room_rule=self.room_rule,
                    events=[asdict(e) for e in self.view.events])

    def edited(self, event=None, undo=False):
        events = [asdict(e) for e in self.view.events]
        if undo:
            if not events:
                raise ValueError("Geri alınacak olay yok.")
            events.pop()
        elif event is not None:
            events.append(event)
        result = Companion(self.config, events, self.particles)
        result.rooms = self.rooms.copy()
        result.room_rule = dict(mode=self.room_rule["mode"], selected=self.room_rule["selected"].copy())
        return result


def prediction(view, belief, model, rooms):
    obs = observe(view, belief, allowed_rooms=rooms)
    actions = []
    probs = np.zeros(325, dtype=np.float32)
    if view.active[view.seat] and not view.done and obs.mask.any():
        with torch.no_grad():
            dist, _ = model(torch.from_numpy(obs.global_features[None]),
                            torch.from_numpy(obs.candidates[None]), torch.from_numpy(obs.mask[None]))
            probs = dist.probs[0].numpy()
        for i in np.argsort(-probs):
            if not obs.mask[i]:
                continue
            action = obs.action(int(i))
            actions.append(dict(index=int(i), kind=action.kind, cards=action.cards,
                                policy_probability=float(probs[i]),
                                information_bits=float(obs.candidates[i, 0] * math.log2(324))))
            if len(actions) == 8:
                break
    worlds = belief.exact_worlds if belief.exact_worlds is not None else belief.worlds
    ownership = [[float(np.mean(worlds[:, c] == owner)) for owner in range(view.n_players + 1)] for c in range(21)]
    # Full deal counting provides exact logical marginals in a three-player game.
    marginal = np.asarray(ownership)[:, 0].tolist()
    possible_owners = [[o for o in range(view.n_players + 1)
                       if (ownership[c][o] > 0 if belief.exact_worlds is not None
                           else belief.knowledge.domains[c] & (1 << o))] for c in range(21)]
    room_choices = []
    for room in CATEGORIES[2]:
        indices = np.flatnonzero((TRIPLES[:, 2] == room) & obs.mask[:324])
        best = int(indices[np.argmax(probs[indices])]) if len(indices) and probs[indices].sum() > 0 else None
        room_choices.append(dict(room=room, accessible=room in rooms,
                                 policy_probability=float(probs[np.flatnonzero(TRIPLES[:, 2] == room)].sum()),
                                 best_question=tuple(int(c) for c in TRIPLES[best]) if best is not None else None,
                                 best_question_probability=float(probs[best]) if best is not None else 0.0,
                                 information_bits=float(obs.candidates[best, 0] * math.log2(324)) if best is not None else 0.0))
    return dict(hypotheses=[dict(cards=c, probability=p) for c, p in belief.hypotheses(8)],
                actions=actions, entropy_bits=belief.entropy() / math.log(2),
                safe=belief.safe_accusation() is not None, ownership=ownership,
                envelope_marginals=marginal,
                possible_owners=possible_owners,
                exact=belief.exact_worlds is not None,
                feasible_deals=len(worlds), sampled_deals=len(belief.worlds),
                rooms=rooms, room_choices=room_choices,
                recommended_room=actions[0]["cards"][2] if actions and actions[0]["kind"] == "suggest" else None,
                legal_question_count=int(obs.mask[:324].sum()))


class Dashboard:
    def __init__(self, checkpoint, particles=192):
        torch.set_num_threads(1)
        self.model, self.metadata = load_checkpoint(checkpoint)
        self.checkpoint = Path(checkpoint).name
        self.particles = particles
        self.lock = RLock()
        self.companion = None
        self.sim = None
        self.cache = {}
        self.new_sim({})

    def new_sim(self, data):
        n = integer(data.get("players", 3), "Oyuncu sayısı", 3, 6)
        seed = integer(data.get("seed", 7), "Tohum", 0, 2**31 - 1)
        viewer = integer(data.get("viewer", 0), "İzleyici", 0, n - 1)
        self.sim = Game(n, seed=seed, max_turns=150)
        self.agents = [RLAgent(self.model, seed=seed + p, particles=self.particles, sweeps=96) for p in range(n)]
        self.viewer = viewer
        self.seed = seed
        self.sim_rooms = [list(CATEGORIES[2]) for _ in range(n)]
        self.sim_room_rules = [dict(mode="allow", selected=list(CATEGORIES[2])) for _ in range(n)]
        self.cache.clear()

    def config(self):
        return dict(cards=[dict(id=i, name=n, category=0 if i < 6 else 1 if i < 12 else 2) for i, n in enumerate(NAMES)],
                    checkpoint=self.checkpoint, trained_episodes=self.metadata["metadata"].get("episodes"))

    def state(self, mode):
        if mode == "assistant":
            if self.companion is None:
                return dict(mode=mode, initialized=False)
            c = self.companion
            view, belief, rooms, names = c.view, c.belief, c.rooms, c.config["names"]
            key = (mode, id(c), tuple(rooms))
        else:
            view = self.sim.view(self.viewer)
            rooms = self.sim_rooms[self.viewer]
            names = [f"Oyuncu {p + 1}" for p in range(view.n_players)]
            key = ("sim", self.sim.turn, self.viewer, tuple(rooms))
        if key not in self.cache:
            if mode != "assistant":
                # Preview the next preparation on a detached belief. Inference
                # shares only the read-only model, never a playing agent's RNG.
                preview = copy(self.agents[self.viewer])
                preview.belief = deepcopy(preview.belief)
                preview.rng = deepcopy(preview.rng)
                belief = preview.prepare(view)
            result = dict(mode=mode, initialized=True, view=asdict(view), names=names,
                          prediction=prediction(view, belief, self.model, rooms),
                          room_rule=self.companion.room_rule if mode == "assistant" else self.sim_room_rules[self.viewer])
            if mode == "assistant":
                result["session"] = self.companion.export()
            else:
                result["seed"] = self.seed
                # The truth is disclosed only after the game is over.
                if self.sim.done:
                    result["revealed_envelope"] = self.sim.envelope
            self.cache = {key: result}
        return self.cache[key]

    def mutate(self, route, data):
        if route == "/api/sim/new":
            self.new_sim(data)
        elif route == "/api/sim/step":
            if self.sim.done:
                raise ValueError("Oyun bitti; yeni simülasyon başlat.")
            agent = self.agents[self.sim.current]
            try:
                action = agent.act(self.sim.view(self.sim.current), allowed_rooms=self.sim_rooms[self.sim.current])
            except NoLegalAction:
                raise ValueError("Sıradaki oyuncunun gidebildiği oda yok. Bu oyuncunun bakış açısını seçip en az bir oda aç.") from None
            self.sim.step(action, accuse_after=agent.after_suggestion)
        elif route == "/api/sim/viewer":
            self.viewer = integer(data.get("viewer"), "İzleyici", 0, self.sim.n_players - 1)
        elif route == "/api/sim/rooms":
            rule, rooms = self.validate_room_rule(data)
            self.sim_room_rules[self.viewer], self.sim_rooms[self.viewer] = rule, rooms
        elif route == "/api/assistant/new":
            self.companion = Companion(data, particles=self.particles)
        elif route == "/api/assistant/import":
            if data.get("format") != "cluedo-companion-v1" or not isinstance(data.get("events"), list) or len(data["events"]) > 500:
                raise ValueError("Geçerli bir Cluedo yardımcı kayıt dosyası seç.")
            candidate = Companion(data["config"], data["events"], self.particles)
            room_rule = data.get("room_rule")
            if room_rule is not None:
                if not isinstance(room_rule, dict):
                    raise ValueError("Oda seçim kuralı bir nesne olmalı.")
                candidate.room_rule, candidate.rooms = self.validate_room_rule(
                    dict(mode=room_rule.get("mode"), rooms=room_rule.get("selected")))
            else:
                candidate.room_rule, candidate.rooms = self.validate_room_rule(dict(rooms=data.get("rooms", list(CATEGORIES[2]))))
            self.companion = candidate
        elif route.startswith("/api/assistant/"):
            if self.companion is None:
                raise ValueError("Önce gerçek oyun oturumu oluştur.")
            if route == "/api/assistant/event":
                self.companion = self.companion.edited(data)
            elif route == "/api/assistant/undo":
                self.companion = self.companion.edited(undo=True)
            elif route == "/api/assistant/rooms":
                rule, rooms = self.validate_room_rule(data)
                self.companion.room_rule, self.companion.rooms = rule, rooms
            else:
                raise ValueError("Bilinmeyen işlem.")
        else:
            raise ValueError("Bilinmeyen işlem.")
        self.cache.clear()
        return self.state("assistant" if "/assistant/" in route else "sim")

    @staticmethod
    def validate_rooms(rooms):
        if not isinstance(rooms, list):
            raise ValueError("Odalar bir liste olmalı.")
        return sorted(set(integer(r, "Oda", 12, 20) for r in rooms))

    @classmethod
    def validate_room_rule(cls, data):
        selected = cls.validate_rooms(data.get("rooms"))
        mode = data.get("mode", "allow")
        if mode not in ("allow", "block"):
            raise ValueError("Oda kuralı 'allow' veya 'block' olmalı.")
        rooms = legal_rooms(allowed_rooms=selected) if mode == "allow" else legal_rooms(blocked_rooms=selected)
        return dict(mode=mode, selected=selected), list(rooms)
