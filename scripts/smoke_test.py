"""Physics sanity checks for the Wall Street wall-climb task (run before burning training/cluster hours).

Runs scripted (non-learned) commands and checks the robot does what physics says it should. Actions are the
force each propeller should put on the robot, in the body x-z plane: [front_fx, front_fz, rear_fx, rear_fz].
On the wall, body +x points UP the wall and body -z points INTO the wall.

  1. zero thrust on the wall                   -> falls
  2. thrust up + into the wall, above weight   -> climbs and stays on the wall
  3. thrust up + into the wall, below weight   -> slides down, slower than free fall (free wheels give no grip)
  4. thrust forward + down on the floor        -> rolls toward the wall on its free wheels
  5. tilt command past the servo range         -> servo stops at the +/-150 deg limit

Runs on PhysX (the engine in Isaac Sim) by default; --engine newton_mjwarp runs the same checks on Newton, the
engine used for Isaac Lab training.

Usage:
    uv run python scripts/smoke_test.py [--engine newton_mjwarp]
"""

import argparse
import math

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--num_envs", type=int, default=32)
# not named --physics: Isaac Lab's launcher uses args.physics itself, and overwriting it breaks the simulation
parser.add_argument("--engine", choices=["isaacsim_physx", "newton_mjwarp"], default="isaacsim_physx")
add_launcher_args(parser)
args_cli = parser.parse_args()

import sys  # noqa: E402

# resolve_task_config re-parses sys.argv with Hydra; our flags are already consumed, so pass only the engine choice
sys.argv = [sys.argv[0], f"physics={args_cli.engine}"]

from typing import TYPE_CHECKING, cast  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

import wall_street_rl.tasks  # noqa: E402,F401

if TYPE_CHECKING:  # type-only imports: nothing extra is loaded before the simulator starts
    from wall_street_rl.tasks.wall_climb_direct.config.wall_street.env import WallClimbEnv
    from wall_street_rl.tasks.wall_climb_direct.config.wall_street.env_cfg import WallClimbEnvCfg

TASK = "WallStreet-Wall-Climb-Direct"


def push(fx: float, fz: float, magnitude: float) -> list[float]:
    """Action for one propeller: push direction (fx, fz) in the body frame, scaled to `magnitude` of thrust_max."""
    norm = math.hypot(fx, fz)
    return [magnitude * fx / norm, magnitude * fz / norm]


@torch.inference_mode()
def run_phase(env, action: list[float], seconds: float) -> dict[str, torch.Tensor]:
    """Step with a constant action and return start/end root positions (env-local)."""
    u = env.unwrapped
    act = torch.tensor(action, device=u.device).expand(u.num_envs, -1)
    start = (u.robot.data.root_pos_w.torch - u.scene.env_origins).clone()
    for _ in range(int(seconds / u.step_dt)):
        obs, rew, *_ = env.step(act)
        assert torch.isfinite(obs["policy"]).all() and torch.isfinite(obs["critic"]).all(), "non-finite observation"
        assert torch.isfinite(rew).all(), "non-finite reward"
    end = (u.robot.data.root_pos_w.torch - u.scene.env_origins).clone()
    return {"start": start, "end": end}


# Minimum climb / roll in 0.5 s. Set between the free-rolling and jammed-wheel results for the measured robot
# (PhysX and Newton: climb 0.55 m vs 0.30 m jammed, roll 0.34-0.36 m vs 0.17 m jammed), so the check catches wheels
# that are held back, e.g. by a too-low angular velocity limit.
CLIMB_MIN = 0.45  # [m] frictionless estimate ~0.8 m before the thrust lag
ROLL_MIN = 0.25  # [m]


def main():
    env_cfg, _ = resolve_task_config(TASK, "")
    env_cfg = cast("WallClimbEnvCfg", env_cfg)  # resolve_task_config is typed generically
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.episode_length_s = 60.0  # no timeouts during the checks
    env_cfg.airborne_time_limit = 1e3  # no "flying" terminations: we want to watch the robot fall
    env_cfg.terminate_on_overshoot = False  # measure the whole climb: no restart at the height limit
    args_cli.device = env_cfg.sim.device

    with launch_simulation(env_cfg, args_cli):
        env = gym.make(TASK, cfg=env_cfg)
        u = cast("WallClimbEnv", env.unwrapped)  # gym.make is typed as a generic Env
        weight = u._weight
        engine = type(u.sim.cfg.physics).__name__
        expected = {"isaacsim_physx": "PhysxCfg", "newton_mjwarp": "NewtonCfg"}[args_cli.engine]
        assert engine == expected, f"asked for {args_cli.engine} but the simulator is running {engine}"
        print(f"[smoke] physics engine: {engine} ({type(u.robot).__module__})")
        print(f"[smoke] obs {env.observation_space}, critic {u.state_space}, actions {env.action_space}")
        print(f"[smoke] thrust_max per prop = {u.cfg.thrust_max:.1f} N, robot weight = {weight:.1f} N")
        results = {}

        @torch.inference_mode()
        def reset(start_mode: int, height: float = 1.0):
            probs = [0.0, 0.0, 0.0]
            probs[start_mode] = 1.0
            u.cfg.start_mode_probs = tuple(probs)
            u.cfg.wall_start_height = (height, height)
            env.reset()

        def wall_gap(r):
            return (u.cfg.wall_x - r["end"][:, 0]).mean().item()

        touching = u.cfg.ride_height + 0.03  # [m] body-to-surface distance that still counts as on the surface

        # 1) zero thrust on the wall
        reset(start_mode=2)
        r = run_phase(env, [0.0] * 4, 0.4)
        dz = (r["end"][:, 2] - r["start"][:, 2]).mean().item()
        results["zero thrust on wall falls"] = (dz < -0.3, f"dz={dz:+.2f} m in 0.4 s (free fall = -0.78 m)")

        # 2) push up the wall (+x) and into it (-z), upward part > weight
        up, into = 0.85, -0.53
        mag_hi = 1.0
        up_force = 2 * mag_hi * up * u.cfg.thrust_max
        reset(start_mode=1, height=0.8)
        r = run_phase(env, push(up, into, mag_hi) * 2, 0.5)  # short: a longer climb runs off the top of the wall
        dz = (r["end"][:, 2] - r["start"][:, 2]).mean().item()
        results["upward thrust > weight climbs"] = (
            dz > CLIMB_MIN and wall_gap(r) < touching,
            f"up force {up_force:.1f} N: dz={dz:+.2f} m in 0.5 s, wall gap={wall_gap(r):.3f} m",
        )

        # 3) same direction, upward part < weight
        mag_lo = 0.6 * weight / (2 * up * u.cfg.thrust_max)
        reset(start_mode=1, height=1.5)
        r = run_phase(env, push(up, into, mag_lo) * 2, 0.4)
        dz = (r["end"][:, 2] - r["start"][:, 2]).mean().item()
        results["upward thrust < weight slides slower"] = (
            -0.6 < dz < -0.05 and wall_gap(r) < touching,
            f"up force {0.6 * weight:.1f} N: dz={dz:+.2f} m in 0.4 s, wall gap={wall_gap(r):.3f} m",
        )

        # 4) floor: push forward (+x) and a little down (-z) -> rolls on the free wheels
        reset(start_mode=0)
        r = run_phase(env, push(1.0, -0.3, 0.3) * 2, 0.5)
        dx = (r["end"][:, 0] - r["start"][:, 0]).mean().item()
        z_end = r["end"][:, 2].mean().item()
        results["forward thrust rolls on floor"] = (
            dx > ROLL_MIN and z_end < touching,
            f"dx={dx:+.2f} m in 0.5 s, z={z_end:.3f} m",
        )

        # 5) tilt limits: target 170 deg, then -170 deg -> servo stops at +150, then -150 (no wrap-around)
        reset(start_mode=0)
        tiny = 0.1  # small thrust so the robot stays put; enough to steer the servo

        def tilt_cmd(deg):
            t = math.radians(deg)  # force direction = -(sin t, cos t)
            return [-tiny * math.sin(t), -tiny * math.cos(t)] * 2

        def tilt_deg():
            return math.degrees(u.robot.data.joint_pos.torch[:, u._tilt_ids].mean().item())

        lim = math.degrees(u.cfg.tilt_limit)
        run_phase(env, tilt_cmd(170), 1.5)
        hi = tilt_deg()
        run_phase(env, tilt_cmd(-170), 1.5)
        lo = tilt_deg()
        results["tilt stops at the servo limits"] = (
            abs(hi - lim) < 10 and abs(lo + lim) < 10,
            f"joint = {hi:+.0f} then {lo:+.0f} deg (want +/-{lim:.0f})",
        )

        print("\n================ smoke test ================")
        ok = True
        for name, (passed, detail) in results.items():
            ok &= passed
            print(f"  [{'PASS' if passed else 'FAIL'}] {name:38s} {detail}")
        print("=============================================")
        env.close()
        raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
