"""Four simple checks that the flip network loads and runs. No simulator or GPU needed.

Run from final/:  python physics_tests.py
"""
import math
from pathlib import Path

import torch

from pretrain import GimbalPolicy, gimbal_action

WEIGHTS = Path(__file__).resolve().parents[1] / "pretraining" / "gimbal_policy.pt"


def load_network():
    """makes the flip network and loads the trained weights into it."""
    net = GimbalPolicy()
    net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    return net.eval()


def test_weights_load():
    """the saved weights fit the network and are all real numbers."""
    net = load_network()
    assert all(weight.isfinite().all() for weight in net.parameters())


def test_output_shape():
    """5 inputs go in and 2 gimbal angles come out, for every robot."""
    angles = load_network()(torch.zeros(10, 5))
    assert angles.shape == (10, 2)


def test_same_input_same_output():
    """the network gives the same answer twice for the same input."""
    net, x = load_network(), torch.rand(10, 5)
    assert torch.equal(net(x), net(x))


def test_gimbal_action():
    """0 degrees pushes straight forward and 90 degrees pushes straight up."""
    action = gimbal_action(torch.tensor([[0.0, math.pi / 2]]))  # [rear, front]
    expected = torch.tensor([[0.0, 1.0, 1.0, 0.0]])  # [front_fx, front_fz, rear_fx, rear_fz]
    assert torch.allclose(action, expected, atol=1e-6)


if __name__ == "__main__":
    for test in (test_weights_load, test_output_shape, test_same_input_same_output, test_gimbal_action):
        test()
        print("passed", test.__name__)
