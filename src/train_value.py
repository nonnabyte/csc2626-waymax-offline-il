"""Arm 5 step 1: fit V(s) to the return-to-go and write the advantages A = G - V(s) (awr.py).

Trains on packed cql_train (normalized states, same stats as the policies), MSE, AdamW, a
fresh random subset of samples each epoch; keeps the epoch with the best val MSE (cql_val).
Writes OUT/value.pth, OUT/advantages.npy (float32, one per packed training sample, packed
order) and OUT/value_stats.json (val R^2, advantage std, between-scenario variance shares).

Usage: python train_value.py --out DIR [--epochs 30 --samples_per_epoch 2000000 --width 256 --depth 4]
"""
import argparse, json, os, sys, time

import numpy as np
import torch

sys.argv, ARGV = sys.argv[:1], sys.argv[1:]
from train_fast import PackedData, PACKED, TrainingConfig, batches, state_normalizer, spatial_route_field, drop_goal
import awr


def predict_all(model, data, norm, device, bs=65536):
    out = []
    with torch.no_grad():
        for b in batches(np.arange(data.n), bs):
            out.append(model(norm(data.states(b, device))).cpu())
    return torch.cat(out)


def between_share(x):
    s = x.reshape(-1, awr.N_STEPS)
    return float(s.mean(1).var() / x.var())


def main(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    config = TrainingConfig()
    config.state_stats_structured_path = os.path.join(args.derived, "state_stats_structured.pt")
    device = config.device
    norm = state_normalizer(config, device)
    train = PackedData(os.path.join(PACKED, "cql_train"))
    val = PackedData(os.path.join(PACKED, "cql_val"))
    route_input = torch.load(config.state_stats_structured_path, weights_only=True).get("route_input", "log")
    assert route_input == args.route_input, f"--route_input {args.route_input} but --derived stats are for {route_input}"
    if args.route_input == "spatial":
        train, val = spatial_route_field(train), spatial_route_field(val)
        print("route input: timing-free (route_spatial.bin)", flush=True)
    if args.drop_goal:
        train, val = drop_goal(train, config), drop_goal(val, config)
        print("goal features (rules[0:3]) replaced by their training mean", flush=True)
    for d in (train, val):
        assert (np.diff(d.offsets) == awr.N_STEPS).all() and (d.timestep.reshape(-1, awr.N_STEPS) == np.arange(awr.N_STEPS)).all()
    g_train = awr.returns_to_go(train.fields["reward"], config.gamma)
    g_val = awr.returns_to_go(val.fields["reward"], config.gamma)
    print(f"G train: mean {g_train.mean():.3f} std {g_train.std():.3f}, between-scenario share {between_share(g_train):.2f}", flush=True)

    model = awr.ValueNet(config, args.width, args.depth).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    os.makedirs(args.out, exist_ok=False)
    best = float("inf")
    for epoch in range(args.epochs):
        t0 = time.time()
        model.train()
        idx = rng.choice(train.n, args.samples_per_epoch, replace=False)
        total, nb = 0.0, 0
        for b in batches(idx, args.batch_size):
            loss = ((model(norm(train.states(b, device))) - g_train[torch.from_numpy(b)].to(device)) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item(); nb += 1
        model.eval()
        v = predict_all(model, val, norm, device)
        va = float(((v - g_val) ** 2).mean())
        msg = f"Epoch {epoch + 1}/{args.epochs} -> train MSE {total / nb:.4f}, val MSE {va:.4f}, val R2 {1 - va / float(g_val.var()):.3f} ({time.time() - t0:.0f}s)"
        if va < best:
            best = va
            torch.save(model.state_dict(), os.path.join(args.out, "value.pth"))
            msg += " -> best"
        print(msg, flush=True)

    model.load_state_dict(torch.load(os.path.join(args.out, "value.pth"), map_location=device))
    model.eval()
    adv = g_train - predict_all(model, train, norm, device)
    adv_val = g_val - predict_all(model, val, norm, device)
    np.save(os.path.join(args.out, "advantages.npy"), adv.numpy().astype(np.float32))
    stats = dict(val_mse=best, val_r2=1 - best / float(g_val.var()), adv_mean=float(adv.mean()), adv_std=float(adv.std()),
                 g_between_share=between_share(g_train), adv_between_share=between_share(adv),
                 adv_val_std=float(adv_val.std()), corr_adv_speed=float(np.corrcoef(adv.numpy(), train.fields["ego"][:, 0].numpy())[0, 1]),
                 corr_g_speed=float(np.corrcoef(g_train.numpy(), train.fields["ego"][:, 0].numpy())[0, 1]),
                 gamma=config.gamma, args=vars(args))
    json.dump(stats, open(os.path.join(args.out, "value_stats.json"), "w"), indent=2)
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--samples_per_epoch", type=int, default=2_000_000)
    p.add_argument("--batch_size", type=int, default=4096)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--derived", default="/w/20262/mnonna/ckpt/derived")
    p.add_argument("--route_input", default="log", choices=["log", "spatial"])
    p.add_argument("--drop_goal", action="store_true")
    main(p.parse_args(ARGV))
