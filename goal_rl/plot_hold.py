"""Plot height error for paired stationary wall-hold evaluation traces."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def plot(directory):
    rows = json.loads((directory / "results.json").read_text())
    trials = [r for r in rows if r["command_m"] is None]
    heights = sorted({round(r["target_m"], 2) for r in trials})
    fig, axes = plt.subplots(len(heights), 1, figsize=(8, 5), sharex=True, layout="constrained", squeeze=False)
    for r in trials:
        height = round(r["target_m"], 2)
        ax = axes[heights.index(height), 0]
        with np.load(directory / "evaluation" / r["name"] / "physics.npz") as trace:
            ax.plot(trace["time"], 100*(trace["com"][:,2]-r["target_m"]),
                    label="Prior navigation" if r["name"].startswith("previous") else "Wall-hold RL")
        ax.set(title=f"Start and target {height:.2f} m", ylabel="Height error (cm)")
    for ax in axes[:,0]:
        ax.axhspan(-5, 5, color="gray", alpha=.12)
        ax.axhline(0, color="gray", lw=.7)
        ax.legend()
    axes[-1,0].set_xlabel("Simulation time (s)")
    fig.savefig(directory / "stationary-holds.png", dpi=140)

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("directory",type=Path)
    plot(parser.parse_args().directory)
