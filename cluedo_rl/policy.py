"""Shared candidate scorer with information-gain prior and PPO residual."""

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from .agents import BeliefAgent, observe, GLOBAL_DIM, CANDIDATE_DIM, legal_rooms, NoLegalAction
from .cards import ACCUSE
from .game import Action


ARCHITECTURE_VERSION = 1


class CheckpointCompatibilityError(ValueError):
    """Checkpoint schema or architecture cannot be loaded without migration."""


class ActorCritic(nn.Module):
    def __init__(self, hidden=96):
        super().__init__()
        self.hidden = hidden
        self.context = nn.Sequential(nn.Linear(GLOBAL_DIM, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.scorer = nn.Sequential(nn.Linear(hidden + CANDIDATE_DIM, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.feature_residual = nn.Linear(CANDIDATE_DIM, 1, bias=False)
        self.value = nn.Linear(hidden, 1)
        nn.init.zeros_(self.scorer[-1].weight)
        nn.init.zeros_(self.scorer[-1].bias)
        nn.init.zeros_(self.feature_residual.weight)

    def forward(self, global_features, candidates, mask):
        context = self.context(global_features)
        expanded = context[:, None, :].expand(-1, candidates.shape[1], -1)
        residual = self.scorer(torch.cat((expanded, candidates), dim=-1)).squeeze(-1)
        # Start with an information-seeking policy; PPO learns deviations.
        prior = 32 * candidates[:, :, 0] + 12 * candidates[:, :, 12]
        residual = residual + self.feature_residual(candidates).squeeze(-1)
        logits = (prior + residual).masked_fill(~mask, -1e9)
        return Categorical(logits=logits), self.value(context).squeeze(-1)

    def choose(self, obs, deterministic=False):
        if not obs.mask.any():
            raise NoLegalAction("No legal policy action is available")
        with torch.no_grad():
            dist, value = self(
                torch.from_numpy(obs.global_features[None]),
                torch.from_numpy(obs.candidates[None]),
                torch.from_numpy(obs.mask[None]))
            action = dist.logits.argmax(-1) if deterministic else dist.sample()
        return int(action.item()), float(dist.log_prob(action).item()), float(value.item())


def save_checkpoint(path, model, metadata=None, optimizer=None):
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"format_version": 1, "architecture_version": ARCHITECTURE_VERSION,
               "hidden": model.hidden, "state_dict": model.state_dict(),
               "metadata": metadata or {}}
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format_version") != 1:
        raise CheckpointCompatibilityError("Unsupported checkpoint format; expected format_version=1")
    version = payload.get("architecture_version", ARCHITECTURE_VERSION)
    if type(version) is not int or version != ARCHITECTURE_VERSION:
        raise CheckpointCompatibilityError(f"Unsupported checkpoint architecture_version={version!r}; "
                                           f"expected {ARCHITECTURE_VERSION}")
    hidden = payload.get("hidden")
    if type(hidden) is not int or hidden < 1:
        raise CheckpointCompatibilityError("Checkpoint architecture requires a positive integer hidden size")
    state = payload.get("state_dict")
    if not isinstance(state, dict):
        raise CheckpointCompatibilityError("Checkpoint architecture is missing a state_dict mapping")
    if "feature_residual.weight" not in state:
        raise CheckpointCompatibilityError(
            "Incompatible starter checkpoint architecture: feature_residual.weight is missing. "
            "Use a current ActorCritic checkpoint such as models/cluedo_ppo.pt. "
            "Automatic migration is disabled.")
    # Versionless format-1 checkpoints are accepted only if their full schema
    # matches. Loading never fills missing weights or rewrites the checkpoint.
    with torch.random.fork_rng(devices=[]):
        model = ActorCritic(hidden)
    expected = model.state_dict()
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    shapes = [key for key in expected.keys() & state.keys()
              if not isinstance(state[key], torch.Tensor) or state[key].shape != expected[key].shape]
    if missing or unexpected or shapes:
        raise CheckpointCompatibilityError(
            f"Checkpoint architecture mismatch: missing={missing}, unexpected={unexpected}, "
            f"invalid tensor shapes={sorted(shapes)}. Automatic migration is disabled.")
    try:
        model.load_state_dict(state)
    except (RuntimeError, TypeError) as exc:
        raise CheckpointCompatibilityError(f"Checkpoint architecture cannot be loaded: {exc}") from exc
    model.eval()
    return model, payload


class RLAgent(BeliefAgent):
    def __init__(self, model, deterministic=True, **kwargs):
        super().__init__(**kwargs)
        self.model = model
        self.deterministic = deterministic

    def act(self, view, allowed_rooms=None, blocked_rooms=()):
        rooms = legal_rooms(allowed_rooms, blocked_rooms)
        belief = self.prepare(view)
        safe = belief.safe_accusation()
        if safe:
            return Action("accuse", safe)
        obs = observe(view, belief, allowed_rooms=rooms)
        action, _, _ = self.model.choose(obs, self.deterministic)
        return obs.action(action)
