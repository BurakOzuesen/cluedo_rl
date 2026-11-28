"""Choose a trained checkpoint using validation games, before the test run."""

import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import torch

from cluedo_rl.policy import load_checkpoint, save_checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", nargs="+", required=True)
    parser.add_argument("--output", default="models/cluedo_ppo.pt")
    args = parser.parse_args()
    trials = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.validation]
    settings = ("seed", "players", "particles", "sweeps", "max_turns")
    if any(any(t[k] != trials[0][k] for k in settings) for t in trials):
        raise ValueError("Validation settings must match")
    if any([(r["opponent"], r["games"]) for r in t["reports"]] !=
           [(r["opponent"], r["games"]) for r in trials[0]["reports"]] for t in trials):
        raise ValueError("Validation opponents and game counts must match")
    rates = [sum(r["wins"] for r in t["reports"]) / sum(r["games"] for r in t["reports"]) for t in trials]
    # Later candidates win ties; supply the final exact-belief run last.
    index = max(range(len(trials)), key=lambda i: (rates[i], i))
    chosen = trials[index]
    source = chosen["checkpoint"]
    model, payload = load_checkpoint(source)
    selection = dict(criterion="validation win rate; later candidate breaks ties",
                     validation_seed=chosen["seed"], selected_report=args.validation[index],
                     candidates=[dict(report=p, checkpoint=t["checkpoint"], win_rate=rate)
                                 for p, t, rate in zip(args.validation, trials, rates)])
    metadata = dict(payload["metadata"], selection=selection)
    save_checkpoint(args.output, model, metadata)
    output = Path(args.output)
    card = dict(model=str(output), sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                source_checkpoint=source, trained_episodes=metadata["episodes"],
                train_config=metadata["config"], selection=selection,
                runtime=dict(python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__)),
                limitations=["Initial trained policy, no claim of optimality or superiority over information gain",
                             "Training and reported RL benchmark use three players",
                             "RL chooses questions; automatic accusations require a logical proof",
                             "Three-player probabilities uniformly count logically feasible deals, not opponent behavior likelihoods",
                             "4-6 player beliefs and all question information-gain scores are approximate",
                             "Shipped checkpoint contains weights; training-run latest.pt also contains optimizer state"])
    output.with_name("model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    log_path = Path(metadata["config"]["output"]) / "metrics.jsonl"
    if log_path.exists():
        lines = [line for line in log_path.read_text(encoding="utf-8").splitlines()
                 if json.loads(line)["episodes"] <= metadata["episodes"]]
        Path("reports").mkdir(exist_ok=True)
        Path("reports/training_metrics.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(dict(selected=source, trained_episodes=metadata["episodes"],
                          validation_win_rate=rates[index], output=str(output)), indent=2))


if __name__ == "__main__":
    main()
