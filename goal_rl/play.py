"""Evaluate a user-supplied navigation goal using saved weights."""
import argparse
import json
from dataclasses import replace
from pathlib import Path
import sys
import time
import numpy as np

p=argparse.ArgumentParser()
p.add_argument("--sim-dir",type=Path,default=Path.home()/"wall_street_lab/vertigo")
p.add_argument("--checkpoint",type=Path,required=True)
p.add_argument("--surface",choices=["floor","wall"],required=True,help="Starting pose only")
goals=p.add_mutually_exclusive_group(required=True)
goals.add_argument("--hold",action="store_true",help="Maintain the measured wall height from reset")
goals.add_argument("--goal",type=float,help="Floor displacement or absolute wall COM height, in metres")
p.add_argument("--gui",action="store_true")
p.add_argument("--seconds",type=float,default=6.)
p.add_argument("--clearance",type=float,default=.42,help="Initial rear wheel clearance above floor for wall starts, m")
p.add_argument("--output",type=Path)
args=p.parse_args()
if args.hold and args.surface != "wall":
    p.error("--hold requires a vertical wall start")
if (args.goal is not None and not np.isfinite(args.goal)) or args.seconds<.75:
    p.error("Provide a finite goal and at least 0.75 s of simulated time")
sim=str(args.sim_dir.resolve())
src=str(Path(__file__).resolve().parent)
sys.path.insert(0,sim)
from config import Config
from isaacsim import SimulationApp
app=SimulationApp({"headless":not args.gui,"disable_viewport_updates":not args.gui,"multi_gpu":False})
try:
    sys.path[:0]=[src,sim]
    import torch
    sys.path.insert(0,str(Path(src).parent))
    from goal_rl.train import metrics
    from goal_rl.actor import GoalActor,Navigator
    from simulation import run
    base=Config(**json.loads((args.sim_dir/"chassis.json").read_text()))
    base=replace(base,**base.realistic)
    wall=args.surface=="wall"
    c=replace(base,mode="navigation",duration=args.seconds,initial_deg=90. if wall else 0.,
              wall_gap=0. if wall else 4.5,initial_clearance=args.clearance if wall else 0.,
              noise=[0.,0.],sensor_delay=0.,filter_tau=0.,gui=args.gui)
    c.floor_length=20.;c.wall_height=6.
    starting_height=args.clearance+.31
    framing_goal=starting_height if args.hold else args.goal
    center=(-.15,0.,(starting_height+framing_goal)/2) if wall else (-4.85+framing_goal/2,0.,.3)
    c.camera_center=center
    c.camera_distance=max(2.,(abs(framing_goal-starting_height) if wall else abs(framing_goal))*2.1)
    model=GoalActor().eval()
    model.load_state_dict(torch.load(args.checkpoint,map_location="cpu",weights_only=True))
    nav=Navigator(model,args.goal)
    path=args.output or Path(c.results)/("navigation-"+time.strftime("%Y%m%d-%H%M%S"))
    status=run(app,c,path,navigation=nav)
    result=metrics(path,nav,status,c.duration,c.physics_hz)
    (path/"navigation.json").write_text(json.dumps(result,indent=2))
    print("RESULT",path,result,flush=True)
except Exception:
    import os,traceback
    traceback.print_exc();sys.stderr.flush();os._exit(1)
app.close()
