"""Episodic policy search on independently measured PhysX wheel contact loads."""
import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "pretraining"
FLOOR_N, WALL_N = 5., 10.


def score(path, status):
    with np.load(path / "physics.npz") as trace:
        floor, wall = trace["rear_floor"], trace["front_wall"]
        both = (floor >= FLOOR_N) & (wall >= WALL_N)
        # Loads above either threshold cannot compensate for unloading the other wheel.
        quality = np.minimum(np.clip(floor/FLOOR_N, 0, 1), np.clip(wall/WALL_N, 0, 1))
        angle = float(np.degrees(trace["theta"][-1]))
        reached = status in ("transition_success", "target_reached_after_mode_violation")
        collision = bool(trace["collision"].any())
        outside = bool(np.max(trace["out_of_plane"]) > np.deg2rad(5))
        progress = np.clip((angle-5)/85, 0, 1)
        reward = 4.*reached + progress + 2.*both.mean() + quality.mean() - 3.*collision - outside
        return dict(reward=float(reward), reached=reached, status=status, end_deg=angle,
                    seconds=float(trace["time"][-1]), both=float(both.mean()),
                    floor=float((floor>=FLOOR_N).mean()), wall=float((wall>=WALL_N).mean()),
                    minimum_floor_N=float(floor.min()), minimum_wall_N=float(wall.min()),
                    collision=collision, outside_plane=outside)


def train(app, args):
    import torch
    from simulation import run

    rng = np.random.default_rng(args.search_seed)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = BASE / "gimbal_policy.pt"
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    # Adapt the two biases and the three strongest outgoing connections of each angle.
    # This restricts exploration to eight parameters while preserving the learned features.
    top = weights["net.6.weight"].abs().topk(3, dim=1).indices
    original = Config(**json.loads((args.sim_dir / "chassis.json").read_text()))
    original = replace(original, min_wall=WALL_N, min_floor=FLOOR_N)
    history = []
    def save_policy(directory, params):
        directory.mkdir(exist_ok=True)
        trained = {k: v.clone() for k, v in weights.items()}
        correction = torch.tensor(params.reshape(2,4), dtype=torch.float32)
        trained["net.6.bias"] += correction[:, 0]
        trained["net.6.weight"].scatter_add_(1, top, correction[:, 1:])
        torch.save(trained, directory / "gimbal_policy.pt")
        shutil.copyfile(BASE / "policy.py", directory / "policy.py")

    with tempfile.TemporaryDirectory() as tmp:
        temp = Path(tmp)
        def trial(params, name, seed=17, limited=True, keep=False, horizon=2.2):
            profile = replace(original, **original.realistic) if limited else original
            profile = replace(profile, seed=seed, duration=horizon)
            policy = temp / "actor"
            save_policy(policy, params)
            trace = (output / "evaluation" if keep else temp) / name
            status = run(app, profile, trace, policy)
            result = dict(name=name, seed=seed, limited=limited, params=params.tolist(), **score(trace,status))
            history.append(result)
            with (output / "episodes.jsonl").open("a") as log:
                log.write(json.dumps(result)+"\n")
            if not keep:
                shutil.rmtree(trace)
            print("EPISODE",name,"both",round(result["both"],3),"reached",result["reached"],flush=True)
            return result

        zero = np.zeros(8)
        baseline = trial(zero,"initial")
        if args.cross_profile:
            # Search interpolations in policy parameter space. Gate on flip-up and
            # body safety under both actuator profiles, then rank by contact return.
            study = args.cross_profile
            previous = json.loads((study/"training.json").read_text())
            if previous["base_sha256"] != digest:
                raise ValueError("Incompatible initialization")
            source = list(map(json.loads,(study/"episodes.jsonl").read_text().splitlines()))
            proposals = [previous["best"]]
            for item in sorted((e for e in source if e["name"].startswith("g") and e["reached"]),
                               key=lambda e:e["reward"],reverse=True):
                if item["params"] not in [p["params"] for p in proposals]:
                    proposals.append(item)
                if len(proposals) == 3:
                    break
            scored = []
            def qualify(vector, name):
                runs = [trial(vector,name+"_limited",17,True,horizon=5.),
                        trial(vector,name+"_ideal",17,False,horizon=5.)]
                ok = all(e["reached"] and not e["collision"] and not e["outside_plane"] for e in runs)
                return dict(name=name, params=vector.tolist(), eligible=ok,
                            contact=sum(e["both"] for e in runs)/2, runs=runs)
            scored.append(qualify(zero,"qual_original"))
            for i, proposal in enumerate(proposals):
                for j, fraction in enumerate((.2,.4,.6,.8,1.)):
                    scored.append(qualify(fraction*np.array(proposal["params"]),f"qual_{i}_{j}"))
            valid = sorted((e for e in scored if e["eligible"]),key=lambda e:e["contact"],reverse=True)
            shortlist = valid[:4]
            if scored[0] not in shortlist and scored[0]["eligible"]:
                shortlist.append(scored[0])
            for entry in shortlist:
                dev = trial(np.array(entry["params"]), "cross_dev_"+entry["name"],23,horizon=5.)
                entry["dev"] = dev
                entry["rank"] = (2*entry["contact"]+dev["both"])/3 if dev["reached"] and not dev["collision"] and not dev["outside_plane"] else -1
            best = max(shortlist,key=lambda e:e["rank"])
            params = np.array(best["params"])
            save_policy(output/"policy",params)
            (output/"training.json").write_text(json.dumps(dict(base_sha256=digest,best=best,
                 floor_N=FLOOR_N,wall_N=WALL_N,source_search=args.cross_profile.name),indent=2))
            evaluated = []
            for limited,seed in [(True,17),(True,53),(True,79),(True,113),(False,17)]:
                for label,vec in [("original",zero),("rl",params)]:
                    name=f"{label}_{'limited' if limited else 'ideal'}_{seed}"
                    evaluated.append(trial(vec,name,seed,limited,True,5.))
            (output/"evaluation.json").write_text(json.dumps(evaluated,indent=2))
            assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == digest
            return
        population = [baseline]
        mean = zero.copy()
        if args.resume_search:
            previous = json.loads(args.resume_search.read_text())
            if previous["base_sha256"] != digest:
                raise ValueError("Search center belongs to a different pretrained model")
            mean = np.array(previous["best"]["params"])
            population.append(trial(mean, "incumbent"))
        scale = args.exploration * np.tile([.018,.030,.030,.030],2)
        for gen in range(args.generations):
            population = sorted(population, key=lambda r:r["reward"], reverse=True)[:2]
            for k, delta in enumerate(rng.normal(size=(3,8))*scale):
                for sign in (-1,1):
                    params = mean + sign*delta
                    population.append(trial(params,f"g{gen}_{k}_{sign}"))
            elite = sorted(population,key=lambda r:r["reward"],reverse=True)[:2]
            mean = np.mean([r["params"] for r in elite],axis=0)
            scale *= .85
        candidates = sorted((r for r in history if r["name"].startswith("g")),key=lambda r:r["reward"],reverse=True)[:args.finalists]
        if args.resume_search:
            candidates.append(next(r for r in history if r["name"] == "incumbent"))
            candidates.append(baseline)
        for entry in candidates:
            entry["dev"] = trial(np.array(entry["params"]), "dev_"+entry["name"],seed=23)["reward"]
        best = max(candidates,key=lambda r:r["reward"]+r["dev"])
        params = np.array(best["params"])
        save_policy(output/"policy",params)
        (output/"training.json").write_text(json.dumps(dict(base_sha256=digest,best=best,
            generations=args.generations, exploration=args.exploration, search_seed=args.search_seed, floor_N=FLOOR_N,wall_N=WALL_N),indent=2))
        evaluated = []
        for limited, seed in [(True,17),(True,41),(True,73),(True,101),(False,17)]:
            for label, vector in [("original",zero),("rl",params)]:
                name = f"{label}_{'limited' if limited else 'ideal'}_{seed}"
                evaluated.append(trial(vector,name,seed,limited,True,5.))
        (output/"evaluation.json").write_text(json.dumps(evaluated,indent=2))
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--generations",type=int,default=4)
    parser.add_argument("--cross-profile",type=Path)
    parser.add_argument("--resume-search",type=Path)
    parser.add_argument("--exploration",type=float,default=1.)
    parser.add_argument("--finalists",type=int,default=3)
    parser.add_argument("--search-seed",type=int,default=1701)
    args = parser.parse_args()
    sys.path.insert(0,str(args.sim_dir.resolve()))
    from config import Config
    from isaacsim import SimulationApp
    app = SimulationApp({"headless":True,"disable_viewport_updates":True,"multi_gpu":False})
    try:
        sys.path.insert(0,str(args.sim_dir.resolve()))
        train(app,args)
    except Exception:
        import os
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    app.close()
