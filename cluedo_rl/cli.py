import argparse
from dataclasses import asdict
import json
from pathlib import Path
import torch

from .cards import NAMES, CATEGORIES, describe
from .game import Game, Action
from .policy import load_checkpoint, RLAgent
from .training import TrainConfig, train, make_opponent
from .evaluation import evaluate


def human_action(view):
    print("\nEliniz: " + ", ".join(NAMES[c] for c in view.hand))
    for label, cat in zip(("Karakter", "Silah", "Oda"), CATEGORIES):
        print(f"{label}: " + ", ".join(f"{i + 1}={NAMES[c]}" for i, c in enumerate(cat)))
    while True:
        try:
            parts = input("Soru: s karakter silah oda | Suclama: a karakter silah oda > ").split()
            if len(parts) != 4 or parts[0] not in ("s", "a"):
                raise ValueError
            indices = [int(x) - 1 for x in parts[1:]]
            if any(i < 0 or i >= len(cat) for i, cat in zip(indices, CATEGORIES)):
                raise ValueError
            cards = tuple(cat[i] for cat, i in zip(CATEGORIES, indices))
            return Action("suggest" if parts[0] == "s" else "accuse", cards)
        except (ValueError, IndexError):
            print("Ornek: s 1 2 3")


def play(args):
    torch.set_num_threads(1)
    model = load_checkpoint(args.checkpoint)[0] if args.checkpoint else None
    if args.human is not None and not 0 <= args.human < args.players:
        raise ValueError("human seat must be between 0 and players-1")
    if not 0 <= args.viewer < args.players:
        raise ValueError("Invalid viewer")
    game = Game(args.players, args.seed, args.max_turns)
    agents = [RLAgent(model, seed=args.seed + p, particles=args.particles, sweeps=args.sweeps)
              if model else make_opponent("info", args.seed + p, args.particles, args.sweeps)
              for p in range(args.players)]
    viewer = args.human if args.human is not None else args.viewer
    print(f"Izleyici oyuncu {viewer}. El: " + ", ".join(NAMES[c] for c in game.view(viewer).hand))

    def reveal(view, actor, cards, eligible, previous):
        if view.seat == args.human:
            print(f"Oyuncu {actor} sordu: {describe(cards)}")
            while True:
                print("Gosterilebilen kartlar: " + ", ".join(f"{i + 1}={NAMES[c]}" for i, c in enumerate(eligible)))
                try:
                    idx = int(input("Gosterilecek kart > ")) - 1
                    if 0 <= idx < len(eligible):
                        return eligible[idx]
                except ValueError:
                    pass
        repeated = tuple(c for c in eligible if c in previous)
        return int(game.rng.choice(repeated or eligible))

    while not game.done:
        p = game.current
        if args.hints and p == viewer:
            belief = agents[viewer].prepare(game.view(viewer))
            print("Yaklasik zarf tahminleri (ornekleme):")
            for cards, probability in belief.hypotheses():
                print(f"    %{100 * probability:.1f} | {describe(cards)}")
            print(f"    Kesin kanit: {belief.safe_accusation() is not None}")
        action = human_action(game.view(p)) if p == args.human else agents[p].act(game.view(p))
        def human_after(view):
            e = view.events[-1]
            print(f"Yanitlayan: {e.responder}; gosterilen: {NAMES[e.shown] if e.shown is not None else '-'}")
            answer = input("Ayni turda suclama icin a karakter silah oda; gecmek icin Enter > ").split()
            if not answer:
                return None
            try:
                if len(answer) != 4 or answer[0] != "a":
                    raise ValueError
                indices = [int(x) - 1 for x in answer[1:]]
                if any(i < 0 or i >= len(cat) for i, cat in zip(indices, CATEGORIES)):
                    raise ValueError
                return tuple(cat[i] for cat, i in zip(CATEGORIES, indices))
            except ValueError:
                print("Gecersiz suclama; tur bitiyor.")
                return None

        before = len(game.view(viewer).events)
        after = human_after if p == args.human else agents[p].after_suggestion
        game.step(action, reveal=reveal, accuse_after=after)
        for e in game.view(viewer).events[before:]:
            print(f"{e.turn + 1:03d} | Oyuncu {e.actor} | {e.kind}: {describe(e.cards)}")
            if e.kind == "suggest":
                print(f"    Gecenler: {e.passed}; yanitlayan: {e.responder}")
                if e.shown is not None:
                    print(f"    Size acik kart: {NAMES[e.shown]}")
            else:
                print(f"    Dogru: {e.correct}")
    print(f"Kazanan: {game.winner}; Zarf: {describe(game.envelope)}")
    if args.log:
        target = Path(args.log)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({"view": asdict(game.view(viewer)), "revealed_at_end": game.envelope},
                                     indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Cluedo: bilgi cikarimi + PPO")
    sub = parser.add_subparsers(dest="command", required=True)
    web = sub.add_parser("dashboard", help="Simulasyon izleyici ve Steam icin elle giris yardimcisi")
    web.add_argument("--checkpoint", default="models/cluedo_ppo.pt")
    web.add_argument("--port", type=int, default=8765)
    web.add_argument("--particles", type=int, default=192)
    web.add_argument("--no-open", action="store_true", help="Tarayiciyi otomatik acma")
    tr = sub.add_parser("train", help="PPO egitimi ve checkpoint")
    tr.add_argument("--episodes", type=int, default=200)
    tr.add_argument("--rollout-episodes", type=int, default=8)
    tr.add_argument("--output", default="runs/default")
    tr.add_argument("--resume")
    tr.add_argument("--learning-rate", type=float, default=3e-4)
    tr.add_argument("--epochs", type=int, default=4)
    tr.add_argument("--batch-size", type=int, default=128)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--particles", type=int, default=64)
    tr.add_argument("--sweeps", type=int, default=32)
    tr.add_argument("--players", type=int, default=3)
    tr.add_argument("--max-turns", type=int, default=120)
    ev = sub.add_parser("evaluate", help="Egitim disi tohumlarda basari olcumu")
    ev.add_argument("--checkpoint")
    ev.add_argument("--subject", choices=("rl", "info", "logical", "random"), default="rl")
    ev.add_argument("--opponents", nargs="+", choices=("random", "logical", "info"), default=["random", "logical", "info"])
    ev.add_argument("--games", type=int, default=30, help="Her rakip tipi icin oyun sayisi")
    ev.add_argument("--seed", type=int, default=100000)
    ev.add_argument("--output", default="runs/evaluation.json")
    pl = sub.add_parser("play", help="Oyunu izle veya insan olarak oyna")
    pl.add_argument("--checkpoint")
    pl.add_argument("--human", type=int, help="Insan oyuncunun 0 tabanli koltugu")
    pl.add_argument("--viewer", type=int, default=0)
    pl.add_argument("--seed", type=int, default=7)
    pl.add_argument("--log")
    pl.add_argument("--hints", action="store_true", help="Izleyicinin bilgisiyle en olasi zarflari goster")
    for p in (ev, pl):
        p.add_argument("--players", type=int, default=3)
        p.add_argument("--particles", type=int, default=96)
        p.add_argument("--sweeps", type=int, default=48)
        p.add_argument("--max-turns", type=int, default=150)
    args = parser.parse_args()
    if args.command == "dashboard":
        if not 1 <= args.port <= 65535 or args.particles < 8:
            parser.error("port: 1..65535; particles >= 8")
        from .web_server import serve
        serve(args.checkpoint, args.port, args.particles, not args.no_open)
        return
    if not 3 <= args.players <= 6 or args.max_turns < 1 or args.particles < 8 or args.sweeps < 1:
        parser.error("players: 3..6; max-turns >= 1; particles >= 8; sweeps >= 1")
    if args.command == "train":
        config_args = vars(args).copy()
        config_args.pop("command")
        train(TrainConfig(**config_args))
    elif args.command == "evaluate":
        if args.subject == "rl" and not args.checkpoint:
            parser.error("RL degerlendirmesi icin --checkpoint gerekli")
        model = load_checkpoint(args.checkpoint)[0] if args.checkpoint else None
        report = evaluate(model, args.subject, args.opponents, args.games, args.players, args.seed,
                          args.particles, args.sweeps, args.max_turns,
                          progress=lambda opponent, i, n: print(f"{opponent}: {i}/{n}", flush=True))
        report["checkpoint"] = args.checkpoint
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
    else:
        play(args)


if __name__ == "__main__":
    main()
