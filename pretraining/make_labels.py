"""Distill the warm-started chassis controller on perturbed control histories."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "teacher"))
from config import Config
from controller import Allocator

PROFILE = Config(**json.loads((HERE / "teacher/chassis.json").read_text()))


def extract(source):
    cases = {"ideal": "C/ideal", "hz500": "convergence/hz_500",
             "limited": "D/limited", "hz2000": "convergence/hz_2000"}
    for name, case in cases.items():
        directory = source / case
        with np.load(directory / "control.npz") as control, np.load(directory / "physics.npz") as physics:
            ok = control["ok"]
            times = control["time"][ok]
            # Commands are logged on the first post-step physics row of each control interval.
            indices = np.rint(times * json.loads((directory / "config.json").read_text())["physics_hz"]).astype(int)
            measured = control["measurement"][ok]
            commanded = physics["alpha_command"][indices]
            np.savez(HERE / "traces" / (name + ".npz"), state=measured, action=commanded, time=times)


def episode(seed):
    rng = np.random.default_rng(seed)
    # Only the two training trajectories supply states and warm-start anchors.
    with np.load(HERE / "traces" / ("ideal.npz" if seed % 2 else "hz500.npz")) as trace:
        state, action = trace["state"], trace["action"]
    solver = Allocator(PROFILE)
    start = rng.integers(1, len(state) - 30)
    if seed % 5:
        solver.last = action[start - 1] + rng.normal(0, .10, 2)
    offset = rng.normal(0, [.035, .45])
    samples = []
    rejected = 0
    for point in state[start:start + 30]:
        theta, omega = point + offset + rng.normal(0, [.009, .13])
        prev = np.zeros(2) if solver.last is None else solver.last.copy()
        features = [theta, omega, *prev, float(solver.last is not None)]
        result = solver.solve(theta, omega)
        if not result["ok"]:
            rejected += 1
            break
        samples.append([*features, *result["alpha"]])
    return samples, rejected


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--extract", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.extract:
        extract(args.extract)
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for split, seeds in [("train", range(600)), ("validation", range(100000, 100060))]:
            chunks = list(pool.map(episode, seeds, chunksize=4))
            rows = np.array([r for samples, _ in chunks for r in samples], dtype=np.float32)
            np.savez_compressed(args.out / (split + ".npz"), x=rows[:, :5], y=rows[:, 5:])
            print(split, len(rows), "accepted,", sum(n for _, n in chunks), "rejected", flush=True)
