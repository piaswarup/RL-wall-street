"""One goal-conditioned controller with a frozen flip-up network and trainable navigation head."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn

PRETRAIN = Path(__file__).resolve().parents[1] / "pretraining"
sys.path.insert(0, str(PRETRAIN))
from policy import GimbalPolicy


class GoalActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.flip = GimbalPolicy().eval()
        self.flip.load_state_dict(torch.load(PRETRAIN/"gimbal_policy.pt", map_location="cpu", weights_only=True))
        self.flip.requires_grad_(False)
        self.head = nn.Parameter(torch.zeros(10))

    def forward(self, obs):
        # World-frame goal displacement and COM velocity, then pitch, pitch rate,
        # integrated goal error and previous rear/front commands (radians).
        dx,dz,vx,vz,theta,omega,integral,rear,front = obs.unbind(-1)
        co,si = theta.cos(), theta.sin()
        error, speed = dx*co+dz*si, vx*co+vz*si
        p = self.head
        # Bounded longitudinal acceleration, gravity feed-forward, and pressure
        # toward the supporting surface; both surfaces share the same decoder.
        gain = torch.exp(p[:4].clamp(-1.5,1.5))
        acceleration = 3.4*gain[0]*torch.tanh(1.65*gain[1]*error-1.45*gain[2]*speed+.15*gain[3]*integral)
        along = 2.*(acceleration+9.81*si) + p[4]*si
        pressure = (5.+4.*si.square()+p[5]*2.).clamp(2.,16.)
        pitch_correction = (3.*torch.sin(4*theta)+omega+p[6]*along*.25).clamp(-6.,6.)
        prev = torch.stack((rear,front),dim=-1)
        flip_obs = torch.stack((theta,omega,rear,front,torch.ones_like(theta)),dim=-1)
        feature = torch.tanh(self.flip(flip_obs)-prev)
        shear = along.unsqueeze(-1) + 3*p[7:9]*feature
        normal = -torch.stack((pressure-pitch_correction, pressure+pitch_correction),dim=-1)
        normal = normal + 2.*p[9]*feature
        return torch.atan2(normal,shear), torch.sqrt(normal.square()+shear.square()).clamp(max=24.525)


class Navigator:
    def __init__(self, net, value):
        self.net, self.value = net, value
        self.integral = 0.

    @torch.inference_mode()
    def act(self, x):
        angle, force = self.net(torch.tensor(x,dtype=torch.float32))
        self.previous = angle.numpy().astype(float)
        return self.previous, force.numpy().astype(float)

    def trim(self, theta):
        return self.act([0,0,0,0,theta,0,0,-np.pi/2,-np.pi/2])

    def reset(self, s):
        self.start = s["com"].copy()
        self.wall = abs(np.sin(s["theta"])) > .707
        self.target = self.start.copy()
        if self.wall:
            if self.value is not None:  # None commands the measured height at reset.
                self.target[2] = self.value
        else:
            self.target[0] += self.value

    def command(self,s,dt):
        delta = self.target-s["com"]
        vx,_,vz = s["vcom"]
        t=s["theta"]
        self.integral = np.clip(self.integral + dt*(delta[0]*np.cos(t)+delta[2]*np.sin(t)),-2.,2.)
        alpha,force=self.act([delta[0],delta[2],vx,vz,t,s["omega"],self.integral,*self.previous])
        status = (f"Hold {self.target[2]:.3f} m | actual {s['com'][2]:.3f} m"
                  if self.value is None else "Navigation policy")
        return dict(ok=True,alpha=alpha,force=force,solve_ms=0.,attempts=0,message=status,
                    objective=np.nan, desired_acc=np.nan,desired_q=np.nan,pred=np.full(4,np.nan),residual=np.full(6,np.nan))

    def fallen(self,s):
        angle = np.pi/2 if self.wall else 0.
        normal_axis = 0 if self.wall else 2
        return (abs(s["theta"]-angle) > np.deg2rad(50) or abs(s["com"][normal_axis]-self.start[normal_axis])>.4
                or s["out_of_plane"] > np.deg2rad(40) or s["com"][2]<0.)
