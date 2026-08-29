"""Small SE(2) helpers used to make coordinate-frame assumptions testable."""

from __future__ import annotations

import numpy as np


def wrap_angle(angle: np.ndarray | float) -> np.ndarray:
    values = np.asarray(angle)
    return np.arctan2(np.sin(values), np.cos(values))


def world_to_local(
    points: np.ndarray,
    *,
    origin_xy: np.ndarray,
    origin_yaw: float,
) -> np.ndarray:
    """Transform ``[...,2]`` points into an x-forward/y-left ego frame."""

    points = np.asarray(points, dtype=np.float64)
    origin_xy = np.asarray(origin_xy, dtype=np.float64)
    if points.shape[-1] != 2 or origin_xy.shape != (2,):
        raise ValueError("points must end in 2 and origin_xy must have shape [2]")
    cosine = np.cos(origin_yaw)
    sine = np.sin(origin_yaw)
    rotation = np.array(((cosine, sine), (-sine, cosine)), dtype=np.float64)
    return (points - origin_xy) @ rotation.T


def local_to_world(
    points: np.ndarray,
    *,
    origin_xy: np.ndarray,
    origin_yaw: float,
) -> np.ndarray:
    """Inverse of :func:`world_to_local`."""

    points = np.asarray(points, dtype=np.float64)
    origin_xy = np.asarray(origin_xy, dtype=np.float64)
    if points.shape[-1] != 2 or origin_xy.shape != (2,):
        raise ValueError("points must end in 2 and origin_xy must have shape [2]")
    cosine = np.cos(origin_yaw)
    sine = np.sin(origin_yaw)
    rotation = np.array(((cosine, -sine), (sine, cosine)), dtype=np.float64)
    return points @ rotation.T + origin_xy
