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


def circular_range(values) -> float:
    """Range of a set of angles in degrees, respecting the wrap point.

    ``max - min`` is meaningless on a circle: 170 deg and -170 deg are 20 deg
    apart, not 340. The range is therefore taken as the complement of the
    largest gap between sorted samples.

    Why this matters: a trunk-twist signal that crosses +/-180 would otherwise
    report a 338 deg range of motion, which no human thorax can produce. That
    number did appear in real data before this guard existed.
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    if arr.size == 1:
        return 0.0
    radians = np.sort(np.deg2rad(arr % 360.0))
    gaps = np.diff(np.concatenate([radians, [radians[0] + 2.0 * np.pi]]))
    return float(np.degrees(2.0 * np.pi - np.max(gaps)))


def unstable_wrap_frames(values, threshold_deg: float = 90.0) -> int:
    """Count frame-to-frame jumps larger than ``threshold_deg``.

    A real joint cannot rotate 90 deg between two frames. Such a jump means the
    heading estimate flipped, which happens when a segment points nearly along
    the camera axis and its horizontal projection becomes dominated by noise.
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < 2:
        return 0
    jumps = np.abs(wrap_deg(np.diff(arr)))
    return int(np.sum(jumps > threshold_deg))


# --- frontal plane ---------------------------------------------------------
# A rear or front camera sees the x-y plane. Sagittal angles (flexion) are
# foreshortened to nothing there, but frontal-plane quantities — knee valgus,
# pelvic obliquity, lateral lean — are exactly what it does see. The two views
# measure disjoint sets of variables; neither substitutes for the other.


def frontal_angle_from_horizontal(a, b) -> float:
    """Angle of segment a->b from the horizontal, measured in the frontal plane.

    0 deg = level, 90 deg = vertical. Depth (z) is deliberately ignored: on a
    rear view it is the least reliable axis, and pelvic obliquity is defined in
    the frontal plane anyway.
    """
    v = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    if v.size < 2:
        return float("nan")
    horizontal = abs(float(v[0]))
    vertical = abs(float(v[1]))
    if horizontal < _EPS and vertical < _EPS:
        return float("nan")
    return float(np.degrees(np.arctan2(vertical, horizontal)))


def frontal_deviation_deg(hip, knee, ankle) -> float:
    """Magnitude of knee deviation from the hip-ankle line, frontal plane.

    This is the two-dimensional frontal plane projection angle used in landing
    and squat screening: 0 deg means the thigh and shank form a straight line
    when seen from the front or back; larger values mean the knee has drifted
    off that line, which is what "knee valgus" describes.

    The sign is dropped on purpose. Left and right legs mirror each other, so a
    signed value would mean inward on one side and outward on the other; the
    magnitude is the quantity that is comparable across sides.
    """
    hip = np.asarray(hip, dtype=float)
    knee = np.asarray(knee, dtype=float)
    ankle = np.asarray(ankle, dtype=float)
    v1 = np.array([hip[0] - knee[0], hip[1] - knee[1]], dtype=float)
    v2 = np.array([ankle[0] - knee[0], ankle[1] - knee[1]], dtype=float)
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < _EPS or n2 < _EPS:
        return float("nan")
    dot = float(np.dot(v1, v2))
    cross = float(v1[0] * v2[1] - v1[1] * v2[0])
    angle = float(np.degrees(np.arctan2(cross, dot)))
    return float(abs(180.0 - abs(angle)))


def relative_height(upper, lower, ref_a, ref_b) -> float:
    """Vertical distance from ``upper`` down to ``lower``, in torso lengths.

    Positive when ``upper`` is the higher of the two. Normalising by a body
    segment makes the value independent of how tall the subject is and of how
    far away the camera is, which is what allows a squat to be compared across
    people and sessions.

    This quantity is the one thing a rear camera measures as well as a side
    camera: the vertical axis is the same from every direction, whereas a knee
    flexion angle is a sagittal quantity that a rear view cannot see.
    """
    upper = np.asarray(upper, dtype=float)
    lower = np.asarray(lower, dtype=float)
    a = np.asarray(ref_a, dtype=float)
    b = np.asarray(ref_b, dtype=float)
    reference = float(np.linalg.norm(b - a))
    if reference < _EPS:
        return float("nan")
    return float((lower[1] - upper[1]) / reference * 100.0)
