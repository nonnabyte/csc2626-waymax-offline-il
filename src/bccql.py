"""Arm 4: strong BC + CQL. Upstream stage 3.1 CQLTrainer with a TD3+BC actor loss.

Critic, CQL regularizer, entropy tuning and target update are upstream train_step verbatim.
Only the actor loss changes (Fujimoto & Gu 2021, TD3+BC, on the upstream SAC actor):
    (alpha * log pi(a~|s)).mean() - lambda * Q(s, a~).mean() + || tanh(mean(s)) - (a - bias) / scale ||^2
with lambda = bc_q_weight / mean|Q(s, a~)| (detached) and the BC term in the actor's
normalized [-1, 1] action units, as in TD3+BC (bc_q_weight 2.5 there). As in TD3+BC, lambda
scales the Q term only: scaling the entropy term too (first version) weakens the entropy
gradient as |Q| grows, so the auto-tuned alpha keeps rising and Q diverges (seen in training:
Q from +7 to -400 with rewards in [0, 1]). bc_q_weight=None gives the upstream actor loss exactly.

bc_mode="fixed" instead keeps the upstream actor loss unnormalized and adds a fixed BC weight:
    (alpha * log pi(a~|s) - Q(s, a~)).mean() + bc_weight * || tanh(mean(s)) - (a - bias) / scale ||^2
(TD3+BC's lambda = w / mean|Q| blows up when Q crosses 0, which it does here early in training.)
rl_weight (fixed mode, ablation "arm 4 without RL") scales the upstream actor loss: 0 leaves the
actor trained by the BC term alone, with the same optimizer, lr, batches and critic updates.
"""
import torch
import torch.nn.functional as F

from src.stage_3_1_structured_mlp_cql.cql_trainer import CQLTrainer


class BCCQLTrainer(CQLTrainer):
    def __init__(self, config, device, bc_q_weight=2.5, bc_mode="td3bc", bc_weight=1.0, rl_weight=1.0):
        super().__init__(config=config, device=device)
        assert bc_mode in ("td3bc", "fixed")
        assert rl_weight == 1.0 or bc_mode == "fixed"
        self.bc_q_weight, self.bc_mode, self.bc_weight, self.rl_weight = bc_q_weight, bc_mode, bc_weight, rl_weight

    def train_step(self, batch: tuple) -> dict:
        state_dict, action, reward, next_state_dict, done = batch

        reward = reward.unsqueeze(1)
        done = done.unsqueeze(1)

        # --- 1. Critic Update (upstream) ---
        with torch.no_grad():
            next_actions, next_log_probs = self.actor.sample(next_state_dict)
            q1_target, q2_target = self.critic_target(next_state_dict, next_actions)
            q_target = torch.min(q1_target, q2_target)
            value_target = reward + self.gamma * (1.0 - done) * (q_target - self.alpha * next_log_probs)

        q1_current, q2_current = self.critic(state_dict, action)
        critic_loss_bellman = F.mse_loss(q1_current, value_target) + F.mse_loss(q2_current, value_target)

        batch_size = state_dict['ego'].shape[0]

        def repeat_state_dict(d, n):
            return {k: v.repeat_interleave(n, dim=0) for k, v in d.items()}

        repeated_states_dict = repeat_state_dict(state_dict, self.cql_n_actions)

        random_actions = self.actor.action_scale * (torch.rand(batch_size * self.cql_n_actions, self.config.action_dim, device=self.device) * 2 - 1) + self.actor.action_bias

        q1_random, q2_random = self.critic(repeated_states_dict, random_actions)
        q1_random = q1_random.view(batch_size, self.cql_n_actions, 1)
        q2_random = q2_random.view(batch_size, self.cql_n_actions, 1)

        # No graph through the actor here: the critic step only updates the critic, and the actor's
        # gradients from it are cleared (actor_optimizer.zero_grad) before the actor update, so this is
        # numerically identical to upstream and needs far less memory (n_actions x batch actor passes).
        with torch.no_grad():
            policy_actions, _ = self.actor.sample(repeated_states_dict)
        q1_policy, q2_policy = self.critic(repeated_states_dict, policy_actions)
        q1_policy = q1_policy.view(batch_size, self.cql_n_actions, 1)
        q2_policy = q2_policy.view(batch_size, self.cql_n_actions, 1)

        cql_cat_q1 = torch.cat([q1_random, q1_policy], dim=1)
        cql_cat_q2 = torch.cat([q2_random, q2_policy], dim=1)

        log_sum_exp_q1 = torch.logsumexp(cql_cat_q1, dim=1)
        log_sum_exp_q2 = torch.logsumexp(cql_cat_q2, dim=1)

        cql_loss_q1 = (log_sum_exp_q1 - q1_current).mean()
        cql_loss_q2 = (log_sum_exp_q2 - q2_current).mean()

        critic_loss = critic_loss_bellman + self.cql_alpha * (cql_loss_q1 + cql_loss_q2)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=10.0)
        self.critic_optimizer.step()

        # --- 2. Actor and Alpha Update (actor loss: TD3+BC) ---
        new_actions, log_probs = self.actor.sample(state_dict)
        q1_new, q2_new = self.critic(state_dict, new_actions)
        q_new = torch.min(q1_new, q2_new)
        sac_loss = (self.alpha * log_probs - q_new).mean()
        if self.bc_q_weight is None:
            actor_loss, bc_loss = sac_loss, torch.tensor(0.0)
        else:
            mean, _ = self.actor(state_dict)
            target = (action - self.actor.action_bias) / self.actor.action_scale
            bc_loss = ((torch.tanh(mean) - target) ** 2).sum(-1).mean()
            if self.bc_mode == "td3bc":
                lam = self.bc_q_weight / q_new.abs().mean().detach()
                actor_loss = (self.alpha * log_probs).mean() - lam * q_new.mean() + bc_loss
            else:
                actor_loss = (sac_loss if self.rl_weight == 1.0 else self.rl_weight * sac_loss) + self.bc_weight * bc_loss
        self.n_steps = getattr(self, "n_steps", 0) + 1
        if self.bc_q_weight is not None and self.n_steps % 200 == 0:
            # diagnostic only (no RNG, no update): actor-gradient norm of each loss term
            params = [p for p in self.actor.parameters() if p.requires_grad]
            norm = lambda t: torch.sqrt(sum((g ** 2).sum() for g in torch.autograd.grad(
                t, params, retain_graph=True, allow_unused=True) if g is not None)).item()
            bc_term = bc_loss if self.bc_mode == "td3bc" else self.bc_weight * bc_loss
            self.grad_norms = (norm(actor_loss - bc_term), norm(bc_term))

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=10.0)
        self.actor_optimizer.step()

        if self.tune_alpha:
            alpha_loss = (-self.log_alpha * (log_probs.detach() + self.target_entropy)).mean()
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
        else:
            alpha_loss = torch.tensor(0.0).to(self.device)

        # --- 3. Target Network Update (upstream) ---
        with torch.no_grad():
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.mul_(1.0 - self.tau)
                target_param.data.add_(self.tau * param.data)

        return {
            'critic_loss': critic_loss.item(), 'actor_loss': actor_loss.item(),
            'alpha_loss': alpha_loss.item(), 'alpha': self.alpha,
            'cql_loss_q1': cql_loss_q1.item(), 'bc_loss': bc_loss.item(), 'q_mean': q_new.mean().item(),
            'grad_rl': getattr(self, "grad_norms", (float("nan"),) * 2)[0],
            'grad_bc': getattr(self, "grad_norms", (float("nan"),) * 2)[1],
        }
