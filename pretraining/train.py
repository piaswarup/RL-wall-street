"""Fit angle commands and report errors on two untouched PhysX control histories."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F
from policy import GimbalPolicy

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "teacher"))
from analytical_model import predict
from config import Config

PROFILE = Config(**json.loads((HERE / "teacher/chassis.json").read_text()))


def tensor(arr):
    return torch.as_tensor(arr, dtype=torch.float32)


def trace_inputs(name):
    with np.load(HERE / "traces" / (name + ".npz")) as trace:
        states, actions = trace["state"], trace["action"]
    previous = np.concatenate((np.zeros((1, 2)), actions[:-1]))
    # At reset the simulator prepositions both gimbals with one noiseless solve.
    with np.load(HERE / "traces/ideal.npz") as ideal:
        previous[0] = ideal["action"][0]
    return np.column_stack([states, previous, np.ones(len(states))]), actions


def stats(angles, truth, states):
    err = np.rad2deg(np.abs(angles - truth))
    loads = np.array([predict(PROFILE, *s, a, [PROFILE.thrust]*2)[2:] for s, a in zip(states, angles)])
    return {"ticks": len(err), "mae_deg_rear_front": err.mean(0).tolist(),
            "p95_deg_rear_front": np.percentile(err, 95, axis=0).tolist(),
            "max_deg_rear_front": err.max(0).tolist(),
            "predicted_load_below_2N_ticks": int((loads.min(1) < 2 - 1e-6).sum())}


@torch.no_grad()
def evaluate(net, name):
    x, truth = trace_inputs(name)
    predictions = net(tensor(x)).numpy()
    # Replay the recorded measurements with only the student's previous commands as memory.
    previous = net(tensor([np.deg2rad(5), 0, 0, 0, 0])).numpy()
    rollout = []
    for point in x[:, :2]:
        previous = net(tensor([*point, *previous, 1])).numpy()
        rollout.append(previous)
    return {mode: stats(np.asarray(a), truth, x[:, :2]) for mode, a in [
        ("teacher_history", predictions), ("student_history", rollout), ("repeat_previous", x[:, 2:4]),
        ("teacher", truth)]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--epochs", type=int, default=220)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(17)
    x, y = [], []
    with np.load(args.data / "train.npz") as data:
        x.extend(data["x"]); y.extend(data["y"])
    for name in ("ideal", "hz500"):
        obs, act = trace_inputs(name)
        x.extend(np.tile(obs, (10, 1))); y.extend(np.tile(act, (10, 1)))
    start_obs = [np.deg2rad(5), 0., 0., 0., 0.]
    x.extend([start_obs]*100); y.extend([trace_inputs("ideal")[1][0]]*100)
    x, y = tensor(np.array(x)), tensor(np.array(y))
    with np.load(args.data / "validation.npz") as data:
        vx, vy = tensor(data["x"]), tensor(data["y"])
    net = GimbalPolicy()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=.00015)
    best = float("inf")
    checkpoint = args.out / "gimbal_policy.pt"
    for epoch in range(args.epochs):
        for batch in torch.randperm(len(x)).split(384):
            prediction = net(x[batch])
            loss = F.smooth_l1_loss(prediction, y[batch], beta=.025)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        schedule.step()
        with torch.no_grad():
            score = (net(vx) - vy).abs().mean().item()
        if score < best:
            best = score
            torch.save(net.state_dict(), checkpoint)
    net.load_state_dict(torch.load(checkpoint, weights_only=True))
    net.eval()
    result = {"train_rows_including_repeats": len(x), "validation_ticks": len(vx),
              "validation_mae_deg": float(np.rad2deg(best)),
              "held_out": {name: evaluate(net, name) for name in ("limited", "hz2000")}}
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
