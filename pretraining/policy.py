"""Supervised fixed-thrust, two-angle policy. All angles and rates use radians."""
import math
import torch
from torch import nn


class GimbalPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(8, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(),
                                 nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 2))

    def forward(self, observation):
        theta, omega, rear, front, warm = observation.unbind(-1)
        features = torch.stack((theta, omega / 4, rear / 2, front / 2, warm,
                                torch.sin(theta + rear), torch.sin(theta + front),
                                torch.cos(2*theta)), dim=-1)
        previous = torch.stack((rear, front), dim=-1) * warm.unsqueeze(-1)
        alpha = previous + self.net(features)
        absolute = torch.clamp(theta.unsqueeze(-1) + alpha, -math.pi/2, math.pi/2)
        return torch.clamp(absolute - theta.unsqueeze(-1), -math.pi, math.pi)
