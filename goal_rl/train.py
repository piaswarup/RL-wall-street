"""Train and test one navigation head by episodic policy search in Isaac Sim."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile

import numpy as np


def metrics(path, nav, status, duration, hz):
    with np.load(path/"physics.npz") as f:
        pos, vel, time = f["com"], f["vcom"], f["time"]
        axis = 2 if nav.wall else 0
        error = nav.target[axis]-pos[:,axis]
        speed = np.linalg.norm(vel,axis=1)
        pitch_error = abs(f["theta"]-(np.pi/2 if nav.wall else 0.))
        # Contact proximity from the actual oriented tire cylinders. A zero
        # impulse at rest does not by itself mean the robot left the surface.
        q=f["body_quats"][:,3:]
        x,y,z,w=np.moveaxis(q,-1,0)
        ax=np.stack((1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)),axis=-1)
        centers=f["body_positions"][:,3:]+.03175*ax
        normal=0 if nav.wall else 2
        extent=.00635*abs(ax[:,:,normal])+.127*np.sqrt(np.maximum(0,1-ax[:,:,normal]**2))
        gap=((-1 if nav.wall else 1)*centers[:,:,normal]-extent).min(axis=1)
        lateral_error=abs(pos[:,1]-nav.start[1])
        good=((abs(error)<=.05)&(speed<=.08)&(np.linalg.norm(f["angular_velocity"],axis=1)<.15)
              &(pitch_error<np.deg2rad(10))&(f["out_of_plane"]<np.deg2rad(10))&(gap<=.005)&(lateral_error<=.05))
        width=int(np.ceil(.75*hz))
        stayed = status!="left_surface" and len(good)>=width and good[-width:].all() and not f["collision"].any()
        terminal = np.mean(np.abs(error[-width:]))
        reward=(3*float(stayed)+np.mean(np.exp(-2*abs(error)))+2*np.exp(-4*terminal)
                +good[-width:].mean()-.12*speed[-width:].mean() - 3*(status=="left_surface") - float(f["collision"].any()))
        if nav.value is None:
            stayed = len(good) == round(duration*hz) and good.all() and not f["collision"].any()
            reward = (3.*float(stayed) + good.mean() + np.mean(np.exp(-20*abs(error)))
                      + np.exp(-15*abs(error).max()) - 3*(status=="left_surface") - float(f["collision"].any()))
        return dict(peak_error_m=float(abs(error).max()), good_fraction=float(good.mean()),
                    reward=float(reward),success=bool(stayed),left_surface=status=="left_surface",
                    target_m=float(nav.target[axis]),start_m=float(nav.start[axis]),end_m=float(pos[-1,axis]),
                    final_error_m=float(error[-1]),duration_s=float(time[-1]), final_speed_m_s=float(speed[-1]),
                    tail_good_fraction=float(good[-width:].sum()/width), peak_speed_m_s=float(speed.max()),
                    body_collision=bool(f["collision"].any()),max_gap_m=float(gap.max()))


def train(app,args):
    import torch
    from simulation import run
    from actor import GoalActor, Navigator

    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    net=GoalActor().eval()
    base=Config(**json.loads((args.sim_dir/"chassis.json").read_text()))
    base=replace(base,**base.realistic)
    base=replace(base,mode="navigation",duration=6.,physics_hz=500,noise=[0.,0.],sensor_delay=0.,filter_tau=0.)
    rng=np.random.default_rng(307)
    with tempfile.TemporaryDirectory() as td:
        def episode(head,name,surface,value,keep=False,hz=500,clearance=.42,seconds=6.):
            net.head.data.copy_(torch.as_tensor(head))
            nav=Navigator(net,value)
            wall=surface=="wall"
            cfg=replace(base,initial_deg=90. if wall else 0.,wall_gap=0. if wall else 4.5,
                        initial_clearance=clearance if wall else 0.,physics_hz=hz,duration=seconds)
            cfg.floor_length=20.;cfg.wall_height=6.
            path=(out/"evaluation" if keep else Path(td))/name
            status=run(app,cfg,path,navigation=nav)
            result=dict(name=name,surface=surface,command_m=value,hz=hz,**metrics(path,nav,status,cfg.duration,hz))
            with (out/"episodes.jsonl").open("a") as f:
                f.write(json.dumps(result)+"\n")
            if not keep:
                import shutil
                shutil.rmtree(path)
            print("TRIAL",name,"goal",value,"error",round(result["final_error_m"],3),"hold",result["success"],flush=True)
            return result

        if args.wall_hold_from:
            net.load_state_dict(torch.load(args.wall_hold_from,map_location="cpu",weights_only=True))
            original=net.head.detach().numpy().copy()
            # Search the vertical gravity trim. The floor contribution is zero at horizontal pitch.
            candidates=[]
            for i,bias in enumerate([0.,-.30,.30,-.65,.65]):
                head=original.copy()
                head[4]+=bias
                hold=episode(head,f"train_hold_{i}","wall",None,clearance=.55,seconds=4.)
                candidates.append((hold["reward"],head))
            best=candidates[0][1]
            best_score=-np.inf
            finalists=[original]+[v for _,v in sorted(candidates,key=lambda x:x[0],reverse=True)[:2]]
            for i,head in enumerate(finalists):
                if any(np.array_equal(v,head) for v in finalists[:i]):
                    continue
                hold=episode(head,f"dev_hold_{i}","wall",None,clearance=1.05,seconds=5.)
                climb=episode(head,f"dev_climb_{i}","wall",1.65)
                floor=episode(head,f"dev_floor_{i}","floor",1.5)
                score=hold["reward"]+.15*(floor["reward"]+climb["reward"])
                if score>best_score:
                    best_score,best=score,head
            net.head.data.copy_(torch.as_tensor(best))
            torch.save(net.state_dict(),out/"goal_policy.pt")
            (out/"selection.json").write_text(json.dumps(dict(parent=str(args.wall_hold_from),
                    parent_head=original.tolist(),selected_head=best.tolist(),score=float(best_score)),indent=2))
            results=[]
            for label,head in [("previous",original),("hold_rl",best)]:
                for i,clearance in enumerate((.45,1.65)):
                    results.append(episode(head,f"{label}_hold_{i}","wall",None,True,1000,clearance,8.))
                results.append(episode(head,f"{label}_floor","floor",3.,True,1000))
                results.append(episode(head,f"{label}_climb","wall",1.30,True,1000,.40))
            (out/"results.json").write_text(json.dumps(results,indent=2))
            return

        zero=np.zeros(10)
        def candidate(head,label,goals):
            rows=[episode(head,label+surface,surface,val) for surface,val in zip(("floor","wall"),goals)]
            return dict(params=head.tolist(),score=sum(r["reward"] for r in rows)/2,rows=rows)

        incumbent=zero
        archive=[zero]
        for gen,goals in enumerate([(2.,1.6),(-1.7,2.2),(2.5,1.45),(1.5,2.4)]):
            spread=np.array([.25,.28,.27,.15,.6,.6,.32,.45,.45,.4])*.84**gen
            pool=[candidate(incumbent,f"g{gen}base",goals)]
            for k,noise in enumerate(rng.normal(size=(2,10))*spread):
                for sign in (-1,1):
                    pool.append(candidate(incumbent+sign*noise,f"g{gen}p{k}_{sign}",goals))
            pool.sort(key=lambda c:c["score"],reverse=True)
            archive.append(np.array(pool[0]["params"]))
            incumbent=np.mean([p["params"] for p in pool[:2]],axis=0)
        # Select on different commands before unblinding the test goals.
        choices=[candidate(v,f"dev{i}",(2.25,1.85)) for i,v in enumerate(archive)]
        best=max(choices,key=lambda c:c["score"])
        net.head.data.copy_(torch.tensor(best["params"]))
        torch.save(net.state_dict(),out/"goal_policy.pt")
        (out/"selection.json").write_text(json.dumps(dict(chosen=best,validation=choices),indent=2))
        results=[]
        for surface,value,clearance in [("floor",3.,0.),("floor",-1.25,0.),("floor",.65,0.),
                                       ("wall",1.3,.40),("wall",2.75,.50),("wall",.85,.85)]:
            for label,params in [("initial",zero),("rl",best["params"])]:
                name=f"{label}_{surface}_{value}"
                results.append(episode(params,name,surface,value,True,1000,clearance))
        (out/"results.json").write_text(json.dumps(results,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sim-dir",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--wall-hold-from",type=Path)
    args=p.parse_args()
    sim=str(args.sim_dir.resolve())
    src=str(Path(__file__).resolve().parent)
    sys.path.insert(0,sim)
    from config import Config
    from isaacsim import SimulationApp
    app=SimulationApp({"headless":True,"disable_viewport_updates":True,"multi_gpu":False})
    try:
        sys.path[:0]=[src,sim]
        train(app,args)
    except Exception:
        import os,traceback
        traceback.print_exc();sys.stderr.flush();os._exit(1)
    app.close()
