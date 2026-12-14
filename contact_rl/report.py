"""Summarize paired PhysX rollouts at the requested force thresholds."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def report(directory):
    results = json.loads((directory/"evaluation.json").read_text())
    for result in results:
        episode = directory / "evaluation" / result["name"]
        with np.load(episode / "physics.npz") as data:
            good = (data["rear_floor"] >= 5.) & (data["front_wall"] >= 10.)
            boundaries = np.flatnonzero(np.diff(np.r_[False, good, False]))
            lengths = boundaries[1::2] - boundaries[::2]
            dt = 1/json.loads((episode/"config.json").read_text())["physics_hz"]
            result["longest_continuous_compliance_s"] = float(max(lengths, default=0)*dt)
            result["strict_force_pass"] = bool(result["reached"] and good.all()
                                                and not result["collision"] and not result["outside_plane"])
    with (directory/"comparison.csv").open("w") as f:
        table = csv.DictWriter(f, fieldnames=[k for k in results[0] if k != "params"], extrasaction="ignore", lineterminator="\n")
        table.writeheader()
        table.writerows(results)
    # First untouched seed, chosen independently of its performance.
    seed = next(r["seed"] for r in results if r["limited"] and r["seed"] != 17)
    fig, axes = plt.subplots(3, 1, figsize=(8,7), sharex=True, layout="constrained")
    for name, label in [("original","Imitation checkpoint"),("rl","Contact-reward RL")]:
        with np.load(directory/"evaluation"/f"{name}_limited_{seed}"/"physics.npz") as data:
            for axis, values in zip(axes,[np.degrees(data["theta"]),data["rear_floor"],data["front_wall"]]):
                axis.plot(data["time"], values, lw=.9, label=label)
    for ax, level, unit in zip(axes,[90,5,10],["Pitch (degrees)","Rear wheels on floor (N)","Front wheels on wall (N)"]):
        ax.axhline(level,ls=":",color="black")
        ax.set_ylabel(unit)
    for ax in axes[1:]:
        ax.set_yscale("symlog",linthresh=5)
    axes[0].legend()
    axes[-1].set_xlabel("Simulation time (s)")
    fig.suptitle(f"Actuator-limited flip-up on held-out sensor seed {seed}")
    fig.savefig(directory/"force-comparison.png", dpi=150)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("directory",type=Path)
    report(parser.parse_args().directory)
