import numpy as np
import torch
from cluedo_rl.game import Game
from cluedo_rl.agents import observe
from cluedo_rl.belief import Belief
from cluedo_rl.policy import ActorCritic, load_checkpoint, save_checkpoint
from cluedo_rl.training import TrainConfig, collect_episode, ppo_update


def test_real_rollout_updates_weights_and_checkpoint_roundtrip(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(4)
    model = ActorCritic(hidden=32)
    config = TrainConfig(episodes=1, max_turns=15, particles=16, sweeps=4, epochs=2, seed=30)
    records, result = collect_episode(model, config, 0, model)
    assert records and result["decisions"] == len(records)
    assert all(np.isfinite(r["return"]) for r in records)
    before = {k: t.clone() for k, t in model.state_dict().items()}
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    metrics = ppo_update(model, optimizer, records, config)
    assert np.isfinite(metrics["loss"])
    assert any(not torch.equal(t, before[k]) for k, t in model.state_dict().items())
    assert not torch.equal(model.feature_residual.weight, before["feature_residual.weight"])
    path = tmp_path / "policy.pt"
    save_checkpoint(path, model, {"episodes": 1}, optimizer)
    restored, payload = load_checkpoint(path)
    assert payload["metadata"]["episodes"] == 1
    assert all(torch.equal(v, restored.state_dict()[k]) for k, v in model.state_dict().items())


def test_terminal_proof_forces_accusation():
    from cluedo_rl.game import Action
    g = Game(seed=5, starting_player=0)
    g.step(Action("suggest", g.envelope))
    b = Belief(g.view(0), particles=16, seed=3, sweeps=4)
    obs = observe(g.view(0), b)
    assert obs.mask.sum() == 1 and obs.mask[-1]
    action, _, _ = ActorCritic(hidden=16).choose(obs)
    assert action == 324 and obs.action(action).cards == g.envelope
