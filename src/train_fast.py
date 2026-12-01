"""Upstream BC / CQL training on packed in-memory data (see pack_data.py).

Same networks, loss, optimizer, CQL trainer, sampling rule and checkpointing as the
upstream trainers; only data loading differs (upstream unpickles every scenario file every
epoch, which is I/O-bound on NFS):
  bcs  StructuredMLP_BC_Model, WeightedMSELoss, AdamW(wd=1e-5). Each epoch: every training
       scenario, k=2 random timesteps (stage 2.8 StochasticEpochBCDataset). Val: all val
       samples; best val loss -> model.pth (as upstream), last epoch -> model_last.pth.
  bct  TransformerBCModel, same loss/optimizer. Each epoch: scenarios in random order, all
       of each scenario's timesteps consecutively (stage 2.7 IterableBCDataset).
  cql  stage 3.1 CQLTrainer.train_step on normalized states. Each epoch: every scenario with
       >= 2 samples, k=2 transitions (sample i -> i+1, done if next timestep == 89), reward
       = compute_reward(state) precomputed at packing (stage 3.1 StochasticEpochRLDataset).
       Checkpoint every epoch -> models/cql_epoch_{N}.pth. --ego_dropout applies the sbc ego
       dropout to states and next states (independently).
  awr  arm 5: sbc (ego dropout) with per-sample AWR weights min(exp(A / (tau std A)), max)
       on the BC loss (awr.py; advantages from train_value.py, --advantages, --awr_tau,
       --awr_max_weight). Validation and checkpoints as sbc (unweighted BC loss).
  bccql arm 4: cql with the TD3+BC actor loss of bccql.py (--bc_q_weight, CQL --cql_alpha),
       on ego-dropout states. Validation and checkpoints as bca/sbc: val BC loss of the
       deterministic action each epoch, best -> model.pth, last -> model_last.pth (plus
       models/epoch_{N}.pth every 50 epochs).
  bca  bcs training (loss, optimizer, sampling, best-val checkpoint) on the shared policy
       of policy.py, i.e. the stage 3.1 Actor's deterministic action, on normalized states
       like cql. Checkpoints use the CQL format ({'actor_state_dict': ...}) so they evaluate
       with --model_type cql.
  sbc  bca plus the strong-BC training augmentations of augment.py (--ego_dropout,
       --perturb_prob, --perturb_lat, --perturb_yaw); validation is unaugmented.
  hn   sbc plus the arm 3 hard-negative hinge (negatives.py): each step also draws
       --neg_batch mined negatives (same augmentation) and adds --hinge_weight x hinge with
       relative margin --hinge_margin (--hinge_side one: one-sided, negatives.py). Validation and
       checkpoint selection as sbc (BC loss).
  --steer_weight k (sbc ablation): the training loss multiplies the steering squared error by k
       (arm 3 control: the hinge mostly tightens steering); validation keeps the upstream loss.
--width/--depth resize the stage 3.1 Actor/Critic (bca, sbc, cql); 256/2 is upstream.
--drop_route (validation: no oracle route): the 'route' input (logged SDC positions 0.5..5 s
  ahead) is replaced by its training mean in every train and val sample, for all algorithms;
  evaluate with evaluate.py --route mean. The goal features in 'rules' are kept unless
  --drop_goal (rules[0:3] -> training mean; evaluate.py --goal mean).

Usage: python train_fast.py --algo bcs --seed 0 --epochs 500 --lr 1e-4 --run_dir DIR
"""
import argparse, json, os, shutil, subprocess, sys, time

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SRC, "..", "third_party", "WaymoOfflineRL"))
from src.shared.utils import TrainingConfig, WeightedMSELoss
import policy
from augment import StrongBCAugment
import negatives
import awr

PACKED = os.path.expanduser("~/WaymoOfflineAgent/data/packed")
FORMAT = {"bcs": "cql", "bca": "cql", "sbc": "cql", "hn": "cql", "bccql": "cql", "awr": "cql", "cql": "cql", "bct": "bcs"}  # which packed format each algo trains on


def state_normalizer(config, device):
    stats = torch.load(config.state_stats_structured_path, weights_only=True)
    mean = {k: v.to(device) for k, v in stats["mean"].items()}
    std = {k: v.to(device) for k, v in stats["std"].items()}
    return lambda s: {k: (v - mean[k]) / std[k] for k, v in s.items()}


class PackedData:
    """All samples of one packed format/split, held in (CPU) memory as torch tensors."""

    def __init__(self, path):
        self.path = path
        meta = json.load(open(os.path.join(path, "meta.json")))
        self.n = meta["n_samples"]
        self.fields = {}
        for k, m in meta["fields"].items():
            a = np.fromfile(os.path.join(path, f"{k}.bin"), dtype=m["dtype"]).reshape([self.n] + m["shape"])
            self.fields[k] = torch.from_numpy(a)
        self.offsets = np.load(os.path.join(path, "offsets.npy"))
        self.sizes = np.diff(self.offsets)
        self.timestep = self.fields.pop("timestep").numpy()
        self.state_keys = [k for k in self.fields if k not in ("action", "reward")]
        print(f"loaded {path}: {len(self.sizes)} scenarios, {self.n} samples", flush=True)

    def k_per_scenario(self, rng, k=2, transitions=False):
        """Upstream stochastic epoch: k distinct random positions per scenario (with
        replacement only if it has fewer than k), scenarios in random order. With
        transitions, positions are 0..n-2 (sample i -> i+1) and scenarios with n < 2 are skipped."""
        assert k == 2
        n = self.sizes - 1 if transitions else self.sizes
        start = self.offsets[:-1]
        if transitions:
            start, n = start[n > 0], n[n > 0]
        a = (rng.random(len(n)) * n).astype(np.int64)
        b = (rng.random(len(n)) * np.maximum(n - 1, 1)).astype(np.int64)
        b = np.where(n > 1, b + (b >= a), a)  # distinct when possible
        idx = np.stack([start + a, start + b], axis=1)
        return idx[rng.permutation(len(idx))].reshape(-1)

    def all_by_scenario(self, rng):
        """Upstream stage 2.7 epoch: shuffled scenarios, each one's samples in order."""
        order = rng.permutation(len(self.sizes))
        sizes = self.sizes[order]
        starts = np.repeat(self.offsets[:-1][order] - np.cumsum(sizes) + sizes, sizes)
        return starts + np.arange(sizes.sum())

    def states(self, idx, device):
        t = torch.from_numpy(idx)
        return {k: self.fields[k][t].to(device, non_blocking=True) for k in self.state_keys}

    def get(self, name, idx, device):
        return self.fields[name][torch.from_numpy(idx)].to(device, non_blocking=True)


def batches(idx, batch_size):
    for s in range(0, len(idx), batch_size):
        yield idx[s:s + batch_size]


def train_bc(args, config, train, val, run_dir, writer):
    device, rng = config.device, np.random.default_rng(args.seed)
    augment = lambda s, a: (s, a)
    if args.algo in ("bca", "sbc", "hn", "awr"):
        model = policy.sized_actor(config, args.width, args.depth, args.arch).to(device)
        norm = state_normalizer(config, device)
        predict = lambda s: policy.deterministic_action(model, norm(s))
        save = lambda path: torch.save({"actor_state_dict": model.state_dict()}, path)
        print(f"policy: width {args.width}, depth {args.depth}, {policy.n_params(model)} params", flush=True)
        if args.algo in ("sbc", "hn", "awr"):
            ego_mean = torch.load(config.state_stats_structured_path, weights_only=True)["mean"]["ego"].to(device)
            g = torch.Generator(device=device); g.manual_seed(args.seed)
            augment = StrongBCAugment(ego_mean, args.ego_dropout, args.perturb_prob, args.perturb_lat,
                                      args.perturb_yaw, generator=g)
            print(f"strong BC: ego_dropout {args.ego_dropout}, perturb_prob {args.perturb_prob}, "
                  f"lat {args.perturb_lat} m, yaw {args.perturb_yaw} rad", flush=True)
    else:
        if args.algo == "bcs":
            from src.stage_2_8_structured_mlp_bc.networks import StructuredMLP_BC_Model as Model
        else:
            from src.stage_2_7_transformer_bc.networks import TransformerBCModel as Model
        model = Model(config).to(device)
        predict = model
        save = lambda path: torch.save(model.state_dict(), path)
    if args.algo == "hn":
        assert args.perturb_prob == 0, "hn builds on the ego-dropout strong BC only"
        neg_idx, neg_action, neg_dim, _ = negatives.load_negatives(args.negatives, train.fields["action"].numpy(),
                                                                   args.max_control_dev)
        neg_action, neg_dim = torch.from_numpy(neg_action).to(device), torch.from_numpy(neg_dim).to(device)
        # own random streams, so the BC part samples exactly as sbc does
        neg_rng = np.random.default_rng([args.seed, 1])
        g_neg = torch.Generator(device=device); g_neg.manual_seed(args.seed + 1)
        neg_augment = StrongBCAugment(augment.ego_mean, args.ego_dropout, generator=g_neg)
        print(f"hard negatives: margin {args.hinge_margin}, weight {args.hinge_weight}, batch {args.neg_batch}, "
              f"{args.hinge_side}-sided hinge", flush=True)
    if args.algo == "awr":
        assert args.perturb_prob == 0, "awr builds on the ego-dropout strong BC only"
        adv = torch.from_numpy(np.load(os.path.join(args.advantages, "advantages.npy")))
        assert len(adv) == train.n
        adv_std = float(adv.std())
        w_all = awr.awr_weights(adv, adv_std, args.awr_tau, args.awr_max_weight)
        print(f"awr: tau {args.awr_tau}, max weight {args.awr_max_weight}, adv std {adv_std:.3f}; weights "
              f"mean {w_all.mean():.3f}, p5/p50/p95 {np.quantile(w_all.numpy(), [.05, .5, .95]).round(3).tolist()}, "
              f"at max {(w_all >= args.awr_max_weight).float().mean():.2%}", flush=True)
        adv = adv.to(device)
    assert args.bc_loss == "upstream" or (args.algo in ("sbc", "hn", "awr") and args.steer_weight == 1), "--bc_loss: sbc / hn / awr only"
    if args.steer_weight != 1:
        assert args.algo == "sbc", "--steer_weight: sbc ablation only"
        steer_w = torch.tensor([1.0, args.steer_weight], device=device)
        print(f"steer_weight {args.steer_weight}: training loss scales the steering squared error "
              f"(validation / checkpointing keep the upstream loss)", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=1e-5)
    loss_fn = WeightedMSELoss(os.path.join(run_dir, "action_weights_stage_2_6.pt")).to(device)
    val_idx = np.arange(val.n)
    best = float("inf")
    for epoch in range(config.num_epochs):
        t0 = time.time()
        idx = train.all_by_scenario(rng) if args.algo == "bct" else train.k_per_scenario(rng)
        model.train()
        total, nb, htotal = 0.0, 0, 0.0
        for b in batches(idx, config.batch_size):
            optimizer.zero_grad()
            states, action = augment(train.states(b, device), train.get("action", b, device))
            if args.algo == "awr":
                w = awr.awr_weights(adv[torch.from_numpy(b).to(device)], adv_std, args.awr_tau, args.awr_max_weight)
                if args.bc_loss == "normalized":  # AWR weights on the unweighted BC term (same form as below)
                    loss = (w * 100.0 * (((predict(states) - action) / model.action_scale) ** 2).sum(-1)).mean()
                else:
                    assert args.bc_loss == "upstream"
                    loss = (w * awr.per_sample_weighted_mse(loss_fn, predict(states), action)).mean()
            elif args.steer_weight != 1:
                loss = awr.per_sample_weighted_mse(loss_fn, predict(states), action, steer_w).mean()
            elif args.bc_loss == "normalized":
                # arm 4's BC term (bccql.py, bc_weight 100): squared error in the actor's [-1, 1] action units
                loss = 100.0 * (((predict(states) - action) / model.action_scale) ** 2).sum(-1).mean()
            elif args.bc_loss == "unweighted":
                # upstream loss without its action-rarity weights: squared error in physical units (m/s^2, rad)
                loss = ((predict(states) - action) ** 2).sum(-1).mean()
            else:
                loss = loss_fn(predict(states), action)
            if args.algo == "hn":
                nb_ = neg_rng.integers(len(neg_idx), size=args.neg_batch)
                n_states, n_star = neg_augment(train.states(neg_idx[nb_], device), train.get("action", neg_idx[nb_], device))
                nt = torch.from_numpy(nb_).to(device)
                hinge = negatives.hinge_loss(predict(n_states), neg_action[nt], n_star, neg_dim[nt], args.hinge_margin,
                                             one_sided=args.hinge_side == "one")
                loss = loss + args.hinge_weight * hinge
                htotal += hinge.item()
            loss.backward()
            optimizer.step()
            total += loss.item(); nb += 1
        model.eval()
        vtotal, vnb, preds = 0.0, 0, []
        with torch.no_grad():
            for b in batches(val_idx, config.batch_size):
                pred = predict(val.states(b, device))
                vtotal += loss_fn(pred, val.get("action", b, device)).item(); vnb += 1
                preds.append(pred.cpu())
        tr, va = total / nb, vtotal / vnb
        preds = torch.cat(preds).numpy()
        writer.add_scalar("Loss/Train", tr, epoch)
        writer.add_scalar("Loss/Validation", va, epoch)
        if args.algo == "hn":
            writer.add_scalar("Loss/Hinge", htotal / nb, epoch)
        writer.add_scalar("Action/Pred_Accel_Mean", preds[:, 0].mean(), epoch)
        writer.add_scalar("Action/Pred_Accel_Std", preds[:, 0].std(), epoch)
        writer.add_scalar("Action/Pred_Steer_Mean", preds[:, 1].mean(), epoch)
        writer.add_scalar("Action/Pred_Steer_Std", preds[:, 1].std(), epoch)
        writer.add_scalar("Performance/Epoch_Time_seconds", time.time() - t0, epoch)
        msg = f"Epoch {epoch + 1}/{config.num_epochs} -> Train Loss: {tr:.6f}, Val Loss: {va:.6f} ({time.time() - t0:.0f}s)"
        if args.algo == "hn":
            msg = msg.replace(", Val", f", Hinge: {htotal / nb:.5f}, Val")
        if va < best:
            best = va
            save(os.path.join(run_dir, "model.pth"))
            msg += " -> best"
        print(msg, flush=True)
    save(os.path.join(run_dir, "model_last.pth"))


def train_cql(args, config, train, run_dir, writer, val=None):
    from src.stage_3_1_structured_mlp_cql import cql_trainer
    device, rng = config.device, np.random.default_rng(args.seed)
    norm = state_normalizer(config, device)
    # CQLTrainer builds Actor(config) / Critic(config) itself; have it build the sized ones
    cql_trainer.Actor = lambda c: policy.sized_actor(c, args.width, args.depth, args.arch)
    cql_trainer.Critic = lambda c: policy.sized_critic(c, args.width, args.depth)
    if args.algo == "bccql":
        from bccql import BCCQLTrainer
        config.cql_alpha = args.cql_alpha
        trainer = BCCQLTrainer(config=config, device=device, bc_q_weight=args.bc_q_weight,
                               bc_mode=args.bc_mode, bc_weight=args.bc_weight, rl_weight=args.rl_weight)
        loss_fn = WeightedMSELoss(os.path.join(run_dir, "action_weights_stage_2_6.pt")).to(device)
        save = lambda path: torch.save({"actor_state_dict": trainer.actor.state_dict()}, path)
        best = float("inf")
        print(f"bc+cql: cql_alpha {config.cql_alpha}, bc_mode {args.bc_mode}, bc_q_weight {args.bc_q_weight}, "
              f"bc_weight {args.bc_weight}, rl_weight {args.rl_weight}, ego_dropout {args.ego_dropout}", flush=True)
    else:
        trainer = cql_trainer.CQLTrainer(config=config, device=device)
    augment = lambda s: s
    if args.ego_dropout > 0:
        ego_mean = torch.load(config.state_stats_structured_path, weights_only=True)["mean"]["ego"].to(device)
        g = torch.Generator(device=device); g.manual_seed(args.seed)
        drop = StrongBCAugment(ego_mean, args.ego_dropout, generator=g)
        augment = lambda s: drop(s, torch.zeros(len(s["ego"]), 2, device=device))[0]
    print(f"policy: width {args.width}, depth {args.depth}, actor {policy.n_params(trainer.actor)} / "
          f"critic {policy.n_params(trainer.critic)} params", flush=True)
    os.makedirs(os.path.join(run_dir, "models"), exist_ok=True)
    step = 0
    for epoch in range(config.num_epochs):
        t0 = time.time()
        idx = train.k_per_scenario(rng, transitions=True)
        for i, b in enumerate(batches(idx, config.batch_size)):
            nxt = b + 1
            reward = train.get("reward", b, device)
            done = torch.from_numpy((train.timestep[nxt] == 89).astype(np.float32)).to(device)
            losses = trainer.train_step((norm(augment(train.states(b, device))), train.get("action", b, device), reward,
                                         norm(augment(train.states(nxt, device))), done))
            if (i + 1) % 50 == 0:
                writer.add_scalar("Loss/Critic_Loss", losses["critic_loss"], step)
                writer.add_scalar("Loss/Actor_Loss", losses["actor_loss"], step)
                writer.add_scalar("Loss/Alpha_Loss", losses["alpha_loss"], step)
                writer.add_scalar("Parameters/Alpha", losses["alpha"], step)
                writer.add_scalar("CQL/CQL_Term_Q1", losses["cql_loss_q1"], step)
                writer.add_scalar("Reward/Mean", reward.mean().item(), step)
            step += 1
        msg = (f"Epoch {epoch + 1}/{config.num_epochs} -> step {step}, critic {float(losses['critic_loss']):.3f}, "
               f"actor {float(losses['actor_loss']):.3f}, alpha {float(losses['alpha']):.3f}")
        if args.algo != "bccql":
            trainer.save(os.path.join(run_dir, "models", f"cql_epoch_{epoch + 1}.pth"))
        else:
            trainer.actor.eval()
            vtotal, vnb = 0.0, 0
            with torch.no_grad():
                for b in batches(np.arange(val.n), config.batch_size):
                    pred = policy.deterministic_action(trainer.actor, norm(val.states(b, device)))
                    vtotal += loss_fn(pred, val.get("action", b, device)).item(); vnb += 1
            trainer.actor.train()
            va = vtotal / vnb
            writer.add_scalar("Loss/Validation", va, epoch)
            writer.add_scalar("Loss/BC", losses["bc_loss"], step)
            writer.add_scalar("Q/Mean", losses["q_mean"], step)
            msg += (f", bc {losses['bc_loss']:.4f}, q {losses['q_mean']:.2f}, |grad| rl {losses['grad_rl']:.3g} "
                    f"bc {losses['grad_bc']:.3g}, Val Loss: {va:.6f}")
            if va < best:
                best = va
                save(os.path.join(run_dir, "model.pth"))
                msg += " -> best"
            if (epoch + 1) % 50 == 0:
                save(os.path.join(run_dir, "models", f"epoch_{epoch + 1}.pth"))
        print(msg + f" ({time.time() - t0:.0f}s)", flush=True)
    if args.algo == "bccql":
        save(os.path.join(run_dir, "model_last.pth"))


def drop_route(data, config):
    route_mean = torch.load(config.state_stats_structured_path, weights_only=True)["mean"]["route"]
    data.fields["route"] = route_mean.to(data.fields["route"].dtype).expand_as(data.fields["route"])
    return data


def spatial_route_field(data):
    """route <- route_spatial.bin (pack_spatial_route.py): the timing-free route, same sample order."""
    a = np.fromfile(os.path.join(data.path, "route_spatial.bin"), np.float32)
    assert a.size == data.n * 20, f"route_spatial.bin: {a.size} values for {data.n} samples"
    data.fields["route"] = torch.from_numpy(a.reshape(data.n, 10, 2))
    return data


def drop_goal(data, config):
    """rules[0:3] = [dist_to_goal, goal_dir_x, goal_dir_y] (to the logged final position) -> training mean."""
    mean = torch.load(config.state_stats_structured_path, weights_only=True)["mean"]["rules"]
    rules = data.fields["rules"].clone()
    rules[:, :3] = mean[:3].to(rules.dtype)
    data.fields["rules"] = rules
    return data


def main(args):
    os.makedirs(args.run_dir, exist_ok=False)
    np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    config = TrainingConfig()
    config.learning_rate, config.num_epochs, config.batch_size = args.lr, args.epochs, args.batch_size
    shutil.copy(os.path.join(args.derived, "action_weights_stage_2_6.pt"), args.run_dir)
    config.state_stats_structured_path = os.path.join(args.run_dir, "state_stats_structured.pt")
    shutil.copy(os.path.join(args.derived, "state_stats_structured.pt"), config.state_stats_structured_path)
    commit = subprocess.run(["git", "-C", SRC, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    with open(os.path.join(args.run_dir, "run_args.json"), "w") as f:
        json.dump({**vars(args), "commit": commit, "config": str(config)}, f, indent=2)
    writer = SummaryWriter(os.path.join(args.run_dir, "tb"))
    fmt = FORMAT[args.algo]
    prep = []
    route_input = torch.load(config.state_stats_structured_path, weights_only=True).get("route_input", "log")
    assert route_input == args.route_input, f"--route_input {args.route_input} but --derived stats are for {route_input}"
    if args.route_input == "spatial":
        assert fmt == "cql", "--route_input spatial: cql-format algos only"
        prep.append(spatial_route_field)
        print("route input: timing-free (route_spatial.bin, train and val)", flush=True)
    if args.drop_route:
        assert args.algo in ("sbc", "hn", "bccql"), "--drop_route: strong-BC-based arms only"  # incl. sbc --bc_loss
        prep.append(lambda d: drop_route(d, config))
        print("route input replaced by its training mean (train and val)", flush=True)
    if args.drop_goal:
        assert args.drop_route or args.route_input == "spatial", "--drop_goal: with --drop_route or --route_input spatial"
        prep.append(lambda d: drop_goal(d, config))
        print("goal features (rules[0:3]) replaced by their training mean (train and val)", flush=True)

    def prepare(d):
        for f in prep:
            d = f(d)
        return d
    train = prepare(PackedData(args.train_data or os.path.join(PACKED, f"{fmt}_train")))
    load_val = lambda: prepare(PackedData(args.val_data or os.path.join(PACKED, f"{fmt}_val")))
    if args.algo == "cql":
        train_cql(args, config, train, args.run_dir, writer)
    elif args.algo == "bccql":
        train_cql(args, config, train, args.run_dir, writer, load_val())
    else:
        train_bc(args, config, train, load_val(), args.run_dir, writer)
    writer.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--algo", required=True, choices=["bcs", "bca", "sbc", "hn", "awr", "bct", "cql", "bccql"])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--run_dir", required=True)
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--batch_size", type=int, default=1024)
    p.add_argument("--width", type=int, default=policy.BASE_WIDTH, help="bca/cql policy width")
    p.add_argument("--depth", type=int, default=policy.BASE_DEPTH, help="bca/cql policy depth")
    p.add_argument("--arch", default="mlp", choices=policy.ARCHS, help="policy backbone: structured MLP or SceneTransformer (policy.py)")
    p.add_argument("--ego_dropout", type=float, default=0.0, help="sbc/cql: P(drop ego accel/yaw rate)")
    p.add_argument("--steer_weight", type=float, default=1.0, help="sbc ablation: training weight of the steering squared error")
    p.add_argument("--bc_loss", default="upstream", choices=["upstream", "normalized", "unweighted"],
                   help="sbc ablation: training loss = arm 4's BC term (validation / checkpointing keep the upstream loss)")
    p.add_argument("--perturb_prob", type=float, default=0.0, help="sbc: P(perturb ego pose)")
    p.add_argument("--perturb_lat", type=float, default=1.0, help="sbc: max lateral offset (m)")
    p.add_argument("--perturb_yaw", type=float, default=0.1, help="sbc: max heading offset (rad)")
    p.add_argument("--negatives", default="/w/20262/mnonna/outputs/negatives", help="hn: mined shards dir")
    p.add_argument("--hinge_margin", type=float, default=1.0, help="hn: relative margin m")
    p.add_argument("--hinge_weight", type=float, default=0.1, help="hn: weight beta of the hinge")
    p.add_argument("--hinge_side", default="two", choices=["two", "one"], help="hn: two-sided (first sweep) or one-sided hinge")
    p.add_argument("--neg_batch", type=int, default=256, help="hn: negatives per step")
    p.add_argument("--max_control_dev", type=float, default=1.0, help="hn: max control-branch drift (m)")
    p.add_argument("--advantages", default="/w/20262/mnonna/ckpt/derived/value_w256d4", help="awr: train_value.py output dir")
    p.add_argument("--awr_tau", type=float, default=1.0, help="awr: temperature, in units of std(A)")
    p.add_argument("--awr_max_weight", type=float, default=20.0, help="awr: weight clip (AWR uses 20)")
    p.add_argument("--cql_alpha", type=float, default=10.0, help="bccql: CQL regularizer weight (upstream 10)")
    p.add_argument("--bc_mode", default="td3bc", choices=["td3bc", "fixed"], help="bccql: actor BC regularizer form")
    p.add_argument("--bc_weight", type=float, default=1.0, help="bccql --bc_mode fixed: BC weight")
    p.add_argument("--rl_weight", type=float, default=1.0, help="bccql --bc_mode fixed: weight of the upstream actor loss (0 = BC term only)")
    p.add_argument("--drop_goal", action="store_true", help="validation: goal features (rules[0:3]) replaced by their training mean")
    p.add_argument("--bc_q_weight", type=float, default=2.5, help="bccql: TD3+BC Q weight (lambda = w / mean|Q|)")
    p.add_argument("--route_input", default="log", choices=["log", "spatial"],
                   help="route input: logged future positions (upstream) or timing-free (spatial_route.py; needs --derived with its stats)")
    p.add_argument("--drop_route", action="store_true", help="validation: route input replaced by its training mean")
    p.add_argument("--derived", default="/w/20262/mnonna/ckpt/derived")
    p.add_argument("--train_data", default=None, help="packed dir (default packed/FORMAT_train)")
    p.add_argument("--val_data", default=None, help="packed dir (default packed/FORMAT_val)")
    main(p.parse_args())
