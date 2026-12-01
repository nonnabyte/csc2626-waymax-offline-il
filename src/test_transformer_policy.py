"""SceneTransformer policy: shapes, sampling, gradients, eval determinism; MLP path unchanged."""
import os, sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "WaymoOfflineRL"))
from src.shared.utils import TrainingConfig
import policy

cfg = TrainingConfig()
torch.manual_seed(0)
B = 8
s = {"ego": torch.randn(B, 3), "agents": torch.randn(B, cfg.num_closest_agents, 10),
     "lanes": torch.randn(B, cfg.num_closest_map_points, 2), "crosswalks": torch.randn(B, cfg.num_closest_crosswalk_points, 2),
     "route": torch.randn(B, cfg.num_future_waypoints, 2), "rules": torch.randn(B, 9)}
mlp = policy.sized_actor(cfg, 256, 4)
tf = policy.sized_actor(cfg, 256, 4, "transformer")
assert policy.n_params(policy.sized_actor(cfg, 256, 4, "mlp")) == policy.n_params(mlp)
a = policy.deterministic_action(tf.eval(), s)
assert a.shape == (B, 2) and torch.isfinite(a).all()
assert torch.allclose(a, policy.deterministic_action(tf, s))           # eval mode is deterministic
act, logp = tf.train().sample(s)
assert act.shape == (B, 2) and logp.shape[0] == B
loss = (policy.deterministic_action(tf, s) ** 2).mean()
loss.backward()
assert all(p.grad is not None for n, p in tf.named_parameters() if not n.startswith("log_std_head")), "unused params"
s2 = {k: v.clone() for k, v in s.items()}; s2["route"][:, 3] += 5.0     # route tokens reach the output
assert not torch.allclose(policy.deterministic_action(tf.eval(), s), policy.deterministic_action(tf, s2))
print(f"params: mlp 256x4 {policy.n_params(mlp):,}  transformer {policy.n_params(tf):,}")
print("transformer policy tests: OK")
