"""Reduced two-contact dynamics in world X (toward wall) and Z (up)."""
import numpy as np


def com_kinematics(c, theta):
    """Return position derivatives dx/dθ, dz/dθ, d²x/dθ² and d²z/dθ²."""
    half = c.length / 2
    h = c.com_height
    sin, cos = np.sin(theta), np.cos(theta)
    return half*sin-h*cos, half*cos-h*sin, half*cos+h*sin, -half*sin-h*cos


def effective_inertia(c, theta=0.0):
    """Pitch inertia in the reduced coordinate at the requested orientation."""
    jx, jz, _, _ = com_kinematics(c, theta)
    return c.inertia + c.model_mass * (jx*jx + jz*jz)


def inertia_and_bias(c, theta, omega):
    jx, jz, dx, dz = com_kinematics(c, theta)
    inertia = c.inertia + c.model_mass * (jx*jx + jz*jz)
    bias = c.model_mass * ((jx*dx + jz*dz)*omega**2 + c.gravity*jz)
    return inertia, bias


def predict(c, theta, omega, alpha, thrust):
    a = np.asarray(alpha)
    forces = np.asarray(thrust)
    stations = np.array([-c.distance, c.distance])
    q = forces @ (c.length/2*np.sin(2*theta + a) + stations*np.sin(a) - c.prop_height*np.cos(a))
    inertia, bias = inertia_and_bias(c, theta, omega)
    acc = (q-bias)/inertia
    jx, jz, dx, dz = com_kinematics(c, theta)
    ax = jx*acc + dx*omega**2
    az = jz*acc + dz*omega**2
    return np.array([q, acc, forces @ np.cos(theta+a) - c.model_mass*ax,
                     c.model_mass*(c.gravity+az) - forces @ np.sin(theta+a)])
