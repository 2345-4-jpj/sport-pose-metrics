"""Pure-NumPy geometry helpers.

Kept free of MediaPipe, OpenCV and pandas so that the core maths can be unit
tested on any machine (including CI without a camera stack).
"""

from __future__ import annotations

import numpy as np

_EPS = 1e-9


def angle_at(a, b, c) -> float:
    """Angle in degrees at vertex ``b`` for the polyline ``a -> b -> c``.

    Returns ``nan`` when either limb has (near) zero length, which happens when
    landmarks collapse on top of each other in a badly tracked frame.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    c = np.asarray(c, dtype=float)
    ba = a - b
    bc = c - b
    na = float(np.linalg.norm(ba))
    nc = float(np.linalg.norm(bc))
    if na < _EPS or nc < _EPS:
        return float("nan")
    cos = float(np.dot(ba, bc) / (na * nc))
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def tilt_from_vertical(a, b) -> float:
    """Angle in degrees between vector ``a -> b`` and the vertical axis.

    0 deg = perfectly vertical, 90 deg = perfectly horizontal.

    The function is orientation independent: it only uses the absolute value of
    the second (vertical) component, so it gives the same answer whether the
    coordinate system has y increasing up or down — which matters because
    image coordinates and MediaPipe world coordinates do not agree on this.
    """
    v = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    n = float(np.linalg.norm(v))
    if n < _EPS:
        return float("nan")
    return float(np.degrees(np.arccos(np.clip(abs(v[1]) / n, 0.0, 1.0))))


def tilt_from_horizontal(a, b) -> float:
    """Complement of :func:`tilt_from_vertical`: 0 deg = horizontal."""
    return 90.0 - tilt_from_vertical(a, b)


def midpoint(a, b):
    """Component-wise midpoint of two points."""
    return (np.asarray(a, dtype=float) + np.asarray(b, dtype=float)) / 2.0


def wrap_deg(x):
    """Wrap an angle in degrees to (-180, 180]."""
    return (np.asarray(x, dtype=float) + 180.0) % 360.0 - 180.0


def heading_deg(left, right) -> float:
    """Heading of the segment ``left -> right`` in the horizontal plane.

    Uses the x and z components, i.e. the plane a camera looks across. The
    result is the segment's yaw: 0 deg points along +x, 90 deg along +z.
    This is what makes trunk and pelvis rotation measurable at all — a single
    camera cannot see rotation about the vertical axis from 2D coordinates,
    but the 3D world landmarks expose it as a change of heading.
    """
    v = np.asarray(right, dtype=float) - np.asarray(left, dtype=float)
    if v.size < 3:
        return float("nan")
    if float(np.hypot(v[0], v[2])) < _EPS:
        return float("nan")
    return float(np.degrees(np.arctan2(v[2], v[0])))


def twist_deg(a_left, a_right, b_left, b_right) -> float:
    """Signed rotation of segment ``b`` relative to segment ``a``, in degrees.

    For a trunk twist pass the pelvis as ``a`` and the shoulders as ``b``:
    the result is how far the thorax has rotated about the vertical axis
    relative to the pelvis, which is the standard way to describe trunk
    rotation in throwing and striking movements.
    """
    ha = heading_deg(a_left, a_right)
    hb = heading_deg(b_left, b_right)
    if np.isnan(ha) or np.isnan(hb):
        return float("nan")
    return float(wrap_deg(hb - ha))
