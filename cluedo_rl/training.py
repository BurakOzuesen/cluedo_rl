"""On-policy PPO against a seeded opponent mixture, with optional self-play."""

import copy
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from .agents import BeliefAgent, RandomAgent, LogicalAgent, observe
from .belief import Belief
from .game import Game
from .policy import ActorCritic, RLAgent, save_checkpoint, load_checkpoint


@dataclass
class TrainConfig:
    episodes: int = 200
    rollout_episodes: int = 8
    players: int = 3
    max_turns: int = 120
    particles: int = 64
    sweeps: int = 32
    seed: int = 42
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    entropy_coef: float = 0.015
    epochs: int = 4
    batch_size: int = 128
    shaping: float = 0.2
    output: str = "runs/default"
    resume: str | None = None


def make_opponent(name, seed, particles, sweeps, model=None):
    kwargs = dict(seed=seed, particles=particles, sweeps=sweeps)
    if name == "random":
        return RandomAgent(**kwargs)
    if name == "logical":
        return LogicalAgent(**kwargs)
    if name == "info":
        return BeliefAgent(**kwargs)
    if name == "self" and model is not None:
        return RLAgent(model, deterministic=False, **kwargs)
    raise ValueError(f"Unknown opponent: {name}")


def collect_episode(model, config, episode, opponent_model):
    seed = config.seed + episode * 1009
    rng = np.random.default_rng(seed)
    seat = int(rng.integers(config.players))
    game = Game(config.players, seed, config.max_turns)
    pool = ("random", "logical", "info", "self")
    opponents = [make_opponent(str(rng.choice(pool)), seed + p + 1, config.particles,
                               config.sweeps, opponent_model) for p in range(config.players)]
    belief = Belief(game.view(seat), config.particles, seed + 100, config.sweeps)

    def advance():
        while not game.done and game.current != seat:
            opponent = opponents[game.current]
            game.step(opponent.act(game.view(game.current)), accuse_after=opponent.after_suggestion)

    advance()
    records = []
    while not game.done:
        obs = observe(game.view(seat), belief)
        action, log_prob, value = model.choose(obs)
        phi = -belief.entropy() / np.log(324)
        def after_suggestion(view):
            belief.update(view)
            return belief.safe_accusation()

        game.step(obs.action(action), accuse_after=after_suggestion)
        # Wrong accusations are unavailable in safe mode; keep this robust to future risk policies.
        if game.active[seat]:
            advance()
        terminal = game.done or not game.active[seat]
        reward = (1.0 if game.winner == seat else -1.0 if game.winner is not None
                  or not game.active[seat] else -0.25) if terminal else -0.005
        if terminal:
            next_phi = 0.0
        else:
            belief.update(game.view(seat))
            next_phi = -belief.entropy() / np.log(324)
        reward += config.shaping * (config.gamma * next_phi - phi)
        records.append(dict(obs=obs, action=action, log_prob=log_prob, value=value, reward=reward))
        if terminal:
            break
    advantage = 0.0
    for i in reversed(range(len(records))):
        next_value = records[i + 1]["value"] if i + 1 < len(records) else 0.0
        delta = records[i]["reward"] + config.gamma * next_value - records[i]["value"]
        advantage = delta + config.gamma * config.gae_lambda * advantage
        records[i]["advantage"] = advantage
        records[i]["return"] = advantage + records[i]["value"]
    return records, dict(win=int(game.winner == seat), draw=int(game.winner is None), turns=game.turn,
                         decisions=len(records))


def ppo_update(model, optimizer, records, config):
    if not records:
        return {}
    g = torch.from_numpy(np.stack([r["obs"].global_features for r in records]))
    c = torch.from_numpy(np.stack([r["obs"].candidates for r in records]))
    mask = torch.from_numpy(np.stack([r["obs"].mask for r in records]))
    actions = torch.tensor([r["action"] for r in records])
    old_log = torch.tensor([r["log_prob"] for r in records])
    advantages = torch.tensor([r["advantage"] for r in records], dtype=torch.float32)
    returns = torch.tensor([r["return"] for r in records], dtype=torch.float32)
    if len(records) > 1:
        advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-8)
    metrics = []
    model.train()
    stop = False
    for _ in range(config.epochs):
        for idx in torch.randperm(len(records)).split(config.batch_size):
            dist, values = model(g[idx], c[idx], mask[idx])
            log_ratio = dist.log_prob(actions[idx]) - old_log[idx]
            ratio = log_ratio.exp()
            clipped = ratio.clamp(1 - config.clip, 1 + config.clip)
            policy_loss = -torch.minimum(ratio * advantages[idx], clipped * advantages[idx]).mean()
            value_loss = (values - returns[idx]).square().mean()
            entropy = dist.entropy().mean()
            loss = policy_loss + 0.5 * value_loss - config.entropy_coef * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            kl = float(((ratio - 1) - log_ratio).mean().detach())
            metrics.append((float(loss.detach()), float(entropy.detach()), kl))
            if kl > 0.03:
                stop = True
                break
        if stop:
            break
    model.eval()
    loss, entropy, kl = np.mean(metrics, axis=0)
    return dict(loss=float(loss), policy_entropy=float(entropy), approx_kl=float(kl))


def train(config: TrainConfig):
    if min(config.episodes, config.rollout_episodes, config.epochs, config.batch_size) < 1:
        raise ValueError("Training counts must be positive")
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.set_num_threads(1)
    out = Path(config.output)
    out.mkdir(parents=True, exist_ok=True)
    model = ActorCritic()
    prior_episodes = 0
    payload = None
    if config.resume:
        model, payload = load_checkpoint(config.resume)
        prior_episodes = int(payload["metadata"].get("episodes", 0))
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    if payload and "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = config.learning_rate
    (out / "config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
    start = time.monotonic()
    completed = 0
    while completed < config.episodes:
        # Freeze the self-play opponent while collecting one on-policy batch.
        opponent_model = copy.deepcopy(model).eval()
        records, results = [], []
        count = min(config.rollout_episodes, config.episodes - completed)
        for i in range(count):
            batch, result = collect_episode(model, config, prior_episodes + completed + i, opponent_model)
            records.extend(batch)
            results.append(result)
        completed += count
        metrics = ppo_update(model, optimizer, records, config)
        metrics.update(episodes=prior_episodes + completed, samples=len(records),
                       win_rate=float(np.mean([r["win"] for r in results])),
                       draw_rate=float(np.mean([r["draw"] for r in results])),
                       mean_turns=float(np.mean([r["turns"] for r in results])),
                       elapsed_seconds=round(time.monotonic() - start, 2))
        print(json.dumps(metrics), flush=True)
        with (out / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(metrics) + "\n")
        save_checkpoint(out / "latest.pt", model, {"episodes": prior_episodes + completed,
                        "config": asdict(config), "metrics": metrics}, optimizer)
    return model
