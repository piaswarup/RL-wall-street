# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Paths and configurations for project-owned assets."""

from pathlib import Path

from .wall_street import (
    PROP_TORQUE_COEFF,
    RIDE_HEIGHT,
    STEER_JOINTS,
    STEER_LIMIT,
    THRUST_MAX,
    THRUST_TIME_CONSTANT,
    TILT_LIMIT,
    WALL_STREET_CFG,
    WALL_STREET_USD_PATH,
    WHEEL_DROP,
    WHEEL_RADIUS,
    WHEEL_X,
)

WALL_STREET_RL_ASSETS_DIR = Path(__file__).resolve().parent / "data"
"""Path to project-owned asset data."""
