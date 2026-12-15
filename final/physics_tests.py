"""Physics tests: make sure the simulated world makes sense before we train a robot in it.

There is no trained model here. We give the robot a simple command where we already know what should happen, then
check that the simulation agrees.

  1. Propellers off, on the wall         -> the robot falls
  2. Push up harder than its weight      -> it climbs and stays on the wall
  3. Push up with less than its weight   -> it slides down slowly
  4. Push forward on the floor           -> it rolls
  5. Ask a propeller to tilt too far     -> it stops at its limit (150 degrees each way)

"""

import argparse
import math

from isaaclab.app import add_launcher_args, launch_simulation

# options you can set when you run the file
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--num_envs", type=int, default=32)  # how many robots to test at once
# don't rename this to --physics: Isaac Lab already uses that name, and the simulation breaks
parser.add_argument("--engine", choices=["isaacsim_physx", "newton_mjwarp"], default="isaacsim_physx")
add_launcher_args(parser)  # add Isaac Lab's own options
args_cli = parser.parse_args()

import torch  # noqa: E402
from env import WallClimbEnv  # noqa: E402
from env_cfg import WallClimbEnvCfg  # noqa: E402

from isaaclab_physx.physics import PhysxCfg  # noqa: E402


def push(fx: float, fz: float, magnitude: float) -> list[float]:
    """Turn a direction into a command for one propeller. A magnitude of 1 means full thrust.

    fx is forward (up, when the robot is on the wall). A negative fz pushes the robot into the surface it's on.
    """
    norm = math.hypot(fx, fz)  # length of the arrow
    return [magnitude * fx / norm, magnitude * fz / norm]  # same direction, but with the strength we want


@torch.inference_mode()
def run_phase(env, action: list[float], seconds: float) -> dict[str, torch.Tensor]:
    """Hold one command for a few moments, and return where the robots started and ended."""
    u = env
    act = torch.tensor(action, device=u.device).expand(u.num_envs, -1)  # give every robot the same command
    start = (u.robot.data.root_pos_w.torch - u.scene.env_origins).clone()  # where each robot starts
    for _ in range(int(seconds / u.step_dt)):  # repeat until the time is up
        obs, rew, *_ = env.step(act)  # move the simulation forward one step
        # stop if the simulation gives us broken numbers (infinity or "not a number")
        assert torch.isfinite(obs["policy"]).all() and torch.isfinite(obs["critic"]).all(), "non-finite observation"
        assert torch.isfinite(rew).all(), "non-finite reward"
    end = (u.robot.data.root_pos_w.torch - u.scene.env_origins).clone()  # where each robot ends up
    return {"start": start, "end": end}


# How far the robot must move in half a second to pass
# We once had a bug that kept the wheels from turning freely.
# the robot only climbed 0.30 m and rolled 0.17 m so these limits are set high enough to catch it
CLIMB_MIN = 0.45  # meters 
ROLL_MIN = 0.25  # meters 


def main():
    env_cfg = WallClimbEnvCfg()  # load the same settings we train with
    if args_cli.engine == "isaacsim_physx":  # the settings use Newton, so switch to PhysX if asked
        env_cfg.sim.physics = PhysxCfg(bounce_threshold_velocity=0.2)  # slow bumps (under 0.2 m/s) don't bounce
        env_cfg.scene.robot.spawn.activate_contact_sensors = True  # PhysX needs this to measure wheel forces
    env_cfg.scene.num_envs = args_cli.num_envs
    # turn off the rules that end an attempt early so we can watch the whole motion
    env_cfg.episode_length_s = 60.0  # plenty of time
    env_cfg.airborne_time_limit = 1e3  # let the robot fall
    env_cfg.terminate_on_overshoot = False  # let the robot climb as high as it wants
    args_cli.device = env_cfg.sim.device  # run on the same device as the simulation (usually the GPU)

    with launch_simulation(env_cfg, args_cli):
        env = u = WallClimbEnv(env_cfg)  # build the world and the robots
        weight = u._weight  # the robot's weight in newtons
        # make sure we really got the physics engine we asked for
        engine = type(u.sim.cfg.physics).__name__
        expected = {"isaacsim_physx": "PhysxCfg", "newton_mjwarp": "NewtonCfg"}[args_cli.engine]
        assert engine == expected, f"asked for {args_cli.engine} but the simulator is running {engine}"
        # print the basics so we know what we're testing
        print(f"[physics tests] physics engine: {engine} ({type(u.robot).__module__})")
        print(f"[physics tests] obs {env.observation_space}, critic {u.state_space}, actions {env.action_space}")
        print(f"[physics tests] thrust_max per prop = {u.cfg.thrust_max:.1f} N, robot weight = {weight:.1f} N")
        results = {}  # each test saves pass/fail and its numbers here

        @torch.inference_mode()
        def reset(start_mode: int, height: float = 1.0):
            """Put every robot back at the start: 0 = on the floor, 1 = climbing the wall, 2 = holding on the wall."""
            probs = [0.0, 0.0, 0.0]
            probs[start_mode] = 1.0  # 100% chance of the start we want
            u.cfg.start_mode_probs = tuple(probs)
            u.cfg.wall_start_height = (height, height)  # how high up the wall to start
            env.reset()

        def wall_gap(r):
            """How far the robots are from the wall at the end, on average."""
            return (u.cfg.wall_x - r["end"][:, 0]).mean().item()

        touching = u.cfg.ride_height + 0.03  # closer than this counts as touching the surface

        # turn the propellers off
        # Nothing holds the robot on the wall so it should fall
        reset(start_mode=2)  # start on the wall
        r = run_phase(env, [0.0] * 4, 0.4)  # no thrust for 0.4 seconds
        dz = (r["end"][:, 2] - r["start"][:, 2]).mean().item()  # change in height
        results["zero thrust on wall falls"] = (dz < -0.3, f"dz={dz:+.2f} m in 0.4 s (free fall = -0.78 m)")

        # push up with more force than the robot weighs
        # It should climb and stay against the wall
        up, into = 0.85, -0.53  # mostly up the wall partly into it
        mag_hi = 1.0  # full thrust
        up_force = 2 * mag_hi * up * u.cfg.thrust_max  # total upward push from both propellers
        reset(start_mode=1, height=0.8)  # start low so there's room to climb
        r = run_phase(env, push(up, into, mag_hi) * 2, 0.5)  # only half a second or it runs off the top of the wall
        dz = (r["end"][:, 2] - r["start"][:, 2]).mean().item()  # how far it climbed
        results["upward thrust > weight climbs"] = (
            dz > CLIMB_MIN and wall_gap(r) < touching,  # it climbed far enough and didn't leave the wall
            f"up force {up_force:.1f} N: dz={dz:+.2f} m in 0.5 s, wall gap={wall_gap(r):.3f} m",
        )

        # push up with only 60% of the robot's weight
        mag_lo = 0.6 * weight / (2 * up * u.cfg.thrust_max)  # the thrust that gives us 60%
        reset(start_mode=1, height=1.5)  # start high so there's room to slide
        r = run_phase(env, push(up, into, mag_lo) * 2, 0.4)
        dz = (r["end"][:, 2] - r["start"][:, 2]).mean().item()  # how far it slid
        results["upward thrust < weight slides slower"] = (
            -0.6 < dz < -0.05 and wall_gap(r) < touching,  # it slid a little didn't drop and stayed on the wall
            f"up force {0.6 * weight:.1f} N: dz={dz:+.2f} m in 0.4 s, wall gap={wall_gap(r):.3f} m",
        )

        # push forward on the floor
        reset(start_mode=0)  # start on the floor
        r = run_phase(env, push(1.0, -0.3, 0.3) * 2, 0.5)  # 30% thrust
        dx = (r["end"][:, 0] - r["start"][:, 0]).mean().item()  # how far it rolled
        z_end = r["end"][:, 2].mean().item()  # its height at the end
        results["forward thrust rolls on floor"] = (
            dx > ROLL_MIN and z_end < touching,  # it rolled far enough and stayed on the floor
            f"dx={dx:+.2f} m in 0.5 s, z={z_end:.3f} m",
        )

        # ask the propellers to tilt to 170 degrees
        # The real servos only reach 150, so they should stop there
        reset(start_mode=0)  # start on the floor
        tiny = 0.1  # 10% thrust

        def tilt_cmd(deg):
            """Make the command that asks both propellers to tilt to this angle."""
            t = math.radians(deg)
            return [-tiny * math.sin(t), -tiny * math.cos(t)] * 2  

        def tilt_deg():
            """The real angle of the propellers right now, on average."""
            return math.degrees(u.robot.data.joint_pos.torch[:, u._tilt_ids].mean().item())

        lim = math.degrees(u.cfg.tilt_limit)  # the limit from our settings
        run_phase(env, tilt_cmd(170), 1.5)  # ask for too much one way
        hi = tilt_deg()  # where did it stop?
        run_phase(env, tilt_cmd(-170), 1.5)  # ask for too much the other way
        lo = tilt_deg()
        results["tilt stops at the servo limits"] = (
            abs(hi - lim) < 10 and abs(lo + lim) < 10,  # within 10 degrees of the limit both ways
            f"joint = {hi:+.0f} then {lo:+.0f} deg (want +/-{lim:.0f})",
        )

        print("\n physics tests ")
        ok = True
        for name, (passed, detail) in results.items():
            ok &= passed  # one failed test fails the whole run
            print(f"  [{'PASS' if passed else 'FAIL'}] {name:38s} {detail}")
        env.close()
        raise SystemExit(0 if ok else 1)  # tell the computer if we passed or failed


if __name__ == "__main__":
    main()
