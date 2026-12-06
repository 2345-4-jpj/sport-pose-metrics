"""Load-path visualisation: where the external load sits along a limb chain.

A single camera cannot measure force. It can measure **moment arms**, and the
moment a joint experiences from an external force is that force times the
perpendicular distance from the joint to the force's line of action. For a
movement supported at one contact point (the hands in a push-up) that distance
is pure geometry: the horizontal distance from the joint to the vertical line
through the hand.

So the quantity plotted here is

    relative load(joint) = |horizontal offset from joint to its hand|
                           / torso length

which is dimensionless, camera-distance independent, body-size independent, and
exactly computable. What it is *not* is newtons, and it is not muscle force: it
is the lever arm that converts the support force into joint load.

**Per side, never midline.** An earlier version averaged the left and right
joints into ``*_mid`` points. In a side view the two arms sit at different
depths, so the midpoint falls between them — inside the torso — and the coloured
segments were drawn through the chest instead of along the visible arm. Each arm
carries its own hand reaction and its own lever arm, so each arm is computed and
drawn separately.

Muscle names appear next to each segment because that is what a coach needs to
read. They are the standard antagonists for the joint moment in question, not a
measurement: the tool reports which muscle group resists the load, not how hard
it is working.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

SIDES = ("l", "r")

#: Which muscle group resists the joint moment. Anatomical attribution only.
MUSCLE = {
    "elbow": ("肘 · 肱三头肌", "elbow · triceps"),
    "shoulder": ("肩 · 三角肌前束 / 胸大肌", "shoulder · ant. deltoid / pec. major"),
    "chest": ("胸廓 · 胸大肌 / 前锯肌", "thorax · pec. major / serratus"),
    "abdomen": ("腹部 · 腹直肌 / 腹横肌", "abdomen · rectus / transverse"),
    "knee": ("膝 · 股四头肌", "knee · quadriceps"),
    "ankle": ("踝 · 小腿三头肌", "ankle · triceps surae"),
}

#: Joints whose lever arm is traced against the nearest support.
BODY_JOINTS = (
    "elbow_l", "shoulder_l", "elbow_r", "shoulder_r",
    "chest", "abdomen",
    "knee_l", "knee_r", "ankle_l", "ankle_r",
)

#: (from_joint, to_joint, load_column) for every drawn segment.
#:
#: Each limb is a two-link chain — thigh then shin for the legs, upper arm then
#: forearm for the arms — so every joint sits on a real MediaPipe landmark and
#: the whole limb reads as one connected unit. An earlier version cut the arm
#: at the shoulder, which left the upper arm floating above the elbow and made
#: the skeleton look broken. The trunk is drawn as its two side outlines
#: rather than a line across the chest, which reads as clutter.
BODY_SEGMENTS = (
    # left leg: thigh then shin
    ("hip_l", "knee_l", "knee_l"),
    ("knee_l", "ankle_l", "ankle_l"),
    # right leg
    ("hip_r", "knee_r", "knee_r"),
    ("knee_r", "ankle_r", "ankle_r"),
    # left arm: upper arm then forearm
    ("shoulder_l", "elbow_l", "elbow_l"),
    ("elbow_l", "wrist_l", "elbow_l"),
    # right arm
    ("shoulder_r", "elbow_r", "elbow_r"),
    ("elbow_r", "wrist_r", "elbow_r"),
    # trunk: two side outlines plus the midline
    ("shoulder_l", "hip_l", "chest"),
    ("shoulder_r", "hip_r", "chest"),
    ("shoulder_mid", "hip_mid", "abdomen"),
)

#: Support points. Hands and feet are both ground contacts in a push-up.
DEFAULT_CONTACTS = ("wrist_l", "wrist_r", "toe_l", "toe_r")


def horizontal_offset(point, contact, plane: str = "3d") -> float:
    """Distance from ``point`` to the vertical line through ``contact``.

    Uses the two axes perpendicular to the vertical, so the value is the same
    whether the clip was filmed from the side, the front, or anywhere between.
    """
    p = np.asarray(point, dtype=float)
    c = np.asarray(contact, dtype=float)
    if p.size < 3 or c.size < 3:
        return float("nan")
    if plane == "2d":
        # image-plane only. The depth axis carries roughly twice the frame-to-frame
        # noise of the image axes, so on wide shots with a small subject the 3D
        # distance is dominated by depth error.
        return float(abs(p[0] - c[0]))
    return float(np.hypot(p[0] - c[0], p[2] - c[2]))


def load_arms(
    frames,
    sides: Sequence[str] = SIDES,
    joints: Sequence[str] = ("elbow", "shoulder"),
    contact: str = "wrist",
    scale: Sequence[str] = ("shoulder_mid", "hip_mid"),
    smooth_frames: int = 5,
) -> List[Dict[str, float]]:
    """Per-frame, per-side relative load for every joint in ``joints``.

    Column names are ``<joint>_<side>``, e.g. ``shoulder_l``. Values are in
    torso lengths. A frame is skipped when the contact, the scaling segment, or
    any required joint is missing.

    Landmark noise shows up as one-frame spikes once differenced into a geometry
    that is sensitive to a single point, so the series is median-filtered. A
    median rather than a mean, because the failure mode is isolated spikes.
    """
    rows: List[Dict[str, float]] = []
    for pose_frame in frames:
        coords = pose_frame.coords
        ref_a = coords.get(scale[0])
        ref_b = coords.get(scale[1])
        if ref_a is None or ref_b is None:
            continue
        torso = float(np.linalg.norm(np.asarray(ref_b, float) - np.asarray(ref_a, float)))
        if torso <= 1e-9:
            continue

        row: Dict[str, float] = {"frame": float(pose_frame.frame), "time": float(pose_frame.time)}
        complete = True
        for side in sides:
            point = coords.get(f"{contact}_{side}")
            if point is None:
                complete = False
                break
            for joint in joints:
                value = coords.get(f"{joint}_{side}")
                if value is None:
                    complete = False
                    break
                row[f"{joint}_{side}"] = horizontal_offset(value, point) / torso
        if complete:
            rows.append(row)

    if smooth_frames and smooth_frames > 1 and len(rows) > smooth_frames:
        window = int(smooth_frames)
        columns = [c for c in rows[0] if c not in ("frame", "time")]
        for column in columns:
            series = np.array([row[column] for row in rows], dtype=float)
            smoothed = (
                pd.Series(series).rolling(window, center=True, min_periods=1).median().to_numpy()
            )
            for row, value in zip(rows, smoothed):
                row[column] = float(value)
    return rows


def mean_chain(rows: List[Dict[str, float]], joints: Sequence[str] = ("elbow", "shoulder")):
    """Add side-averaged columns (``elbow``, ``shoulder``) alongside the sides."""
    out = [dict(row) for row in rows]
    for row in out:
        for joint in joints:
            values = [row[f"{joint}_{side}"] for side in SIDES if f"{joint}_{side}" in row]
            if values:
                row[joint] = float(np.mean(values))
    return out


def peaks(rows: List[Dict[str, float]], columns: Sequence[str]) -> Dict[str, float]:
    """Peak lever arm per column, over the whole clip."""
    out: Dict[str, float] = {}
    for column in columns:
        values = [row[column] for row in rows if column in row and np.isfinite(row[column])]
        out[column] = max(values) if values else 1.0
    return out


def load_share(rows: List[Dict[str, float]], chain: Sequence[str]) -> List[Dict[str, float]]:
    """Each joint's share of the total lever arm across the chain.

    With two joints this is ``d_j / (d_1 + d_2)``. It is a share of leverage,
    not of force: moments at two joints in series are not additive, so the ratio
    is descriptive. What it describes honestly is which joint the support force
    has more leverage over at any instant, and that ratio is what changes during
    a push-up.
    """
    out: List[Dict[str, float]] = []
    for row in rows:
        values = [row.get(joint) for joint in chain]
        if any(v is None or not np.isfinite(v) for v in values):
            continue
        total = float(sum(values))
        if total <= 1e-9:
            continue
        item = {"frame": row["frame"], "time": row["time"]}
        for joint, value in zip(chain, values):
            item[joint] = value
            item[f"{joint}_share"] = float(value) / total
        out.append(item)
    return out


def share_summary(rows: List[Dict[str, float]], chain: Sequence[str]) -> Dict[str, Dict[str, float]]:
    """Min, max and mean of each joint's share over the clip."""
    shares = load_share(rows, chain)
    summary: Dict[str, Dict[str, float]] = {}
    for joint in chain:
        values = [row[f"{joint}_share"] for row in shares]
        if not values:
            continue
        summary[joint] = {
            "min": float(min(values)),
            "max": float(max(values)),
            "mean": float(np.mean(values)),
        }
    return summary


def summarise(rows: List[Dict[str, float]], columns: Sequence[str]) -> Dict[str, Dict[str, float]]:
    """Peak value, its time, and the mean, per column."""
    out: Dict[str, Dict[str, float]] = {}
    for column in columns:
        values = [(row[column], row["time"]) for row in rows if column in row]
        values = [(v, t) for v, t in values if np.isfinite(v)]
        if not values:
            continue
        best = max(values, key=lambda vt: vt[0])
        out[column] = {
            "peak": best[0],
            "peak_time": best[1],
            "mean": float(np.mean([v for v, _ in values])),
        }
    return out


# --- rendering -------------------------------------------------------------


def _ramp(t: float):
    """Pale grey (low) to red (high). Single-hue and monotone on purpose."""
    t = float(min(1.0, max(0.0, t)))
    low = np.array([225.0, 225.0, 225.0])
    high = np.array([45.0, 45.0, 235.0])
    b, g, r = low + (high - low) * t
    return (int(b), int(g), int(r))


_FONT_CACHE: Dict[int, object] = {}


def _load_font(size: int):
    """A CJK-capable TrueType font, or None if none can be found.

    OpenCV's Hershey fonts are ASCII only: drawing Chinese with ``cv2.putText``
    produces rows of question marks. Pillow with a system font is the way round
    that, so text is drawn by Pillow and the skeleton by OpenCV.
    """
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    import os

    from PIL import ImageFont

    candidates = [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyhl.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    ]
    font = None
    for path in candidates:
        if os.path.exists(path):
            try:
                font = ImageFont.truetype(path, size)
                break
            except Exception:
                continue
    _FONT_CACHE[size] = font
    return font


def _draw_texts(frame, items):
    """Draw a batch of (text, xy, size, colour) labels; CJK-capable."""
    if not items:
        return frame
    import cv2
    from PIL import Image, ImageDraw

    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    for text, (x, y), size, colour in items:
        font = _load_font(size)
        if font is None:
            cv2.putText(frame, text, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX,
                        size / 32.0, (int(colour[2]), int(colour[1]), int(colour[0])),
                        2, cv2.LINE_AA)
            continue
        rgb = (int(colour[2]), int(colour[1]), int(colour[0]))
        draw.text((x + 1, y + 1), text, font=font, fill=(20, 20, 20))
        draw.text((x, y), text, font=font, fill=rgb)
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def near_side(frames, sides: Sequence[str]) -> str:
    """Which arm the camera sees better: highest mean wrist visibility.

    Both arms are drawn, but only the near one gets a muscle label. Labelling
    both produces overlapping text because in a side view the two arms project
    almost on top of each other.
    """
    scores = {}
    for side in sides:
        values = [
            f.visibility.get(f"wrist_{side}", float("nan"))
            for f in frames
            if f"wrist_{side}" in f.visibility
        ]
        values = [v for v in values if np.isfinite(v)]
        scores[side] = float(np.mean(values)) if values else 0.0
    return max(scores, key=scores.get) if scores else sides[0]


def _segments(sides: Sequence[str]):
    """(from_joint, to_joint, load_column) triples, per side."""
    out = []
    for side in sides:
        out.append((f"wrist_{side}", f"elbow_{side}", f"elbow_{side}"))
        out.append((f"elbow_{side}", f"shoulder_{side}", f"shoulder_{side}"))
    return out


def joint_loads(
    frames,
    joints: Sequence[str] = BODY_JOINTS,
    contacts: Sequence[str] = DEFAULT_CONTACTS,
    scale: Sequence[str] = ("shoulder_mid", "hip_mid"),
    smooth_frames: int = 5,
    support: str = "per_side",
    plane: str = "3d",
) -> List[Dict[str, float]]:
    """Lever arm of every joint against the support that actually loads it.

    ``chest`` and ``abdomen`` are aliases for the shoulder and hip midpoints.

    ``support`` picks which contact point a joint is levered against:

    ``per_side`` (default)
        Each limb uses its own side's contact. The left arm and left leg are
        levered against the left hand or left foot; the right against the right.
        The trunk has no side of its own and uses the midpoint of all contacts.

        This is the model that keeps the four limbs independent. An earlier
        version took the *nearest* contact for every joint, which collapsed both
        sides onto whichever foot happened to be closer — left and right came
        out nearly identical, which is physically wrong: in a badminton stance
        the left arm and the left leg are loaded through the left foot, not
        through whichever foot is nearer the camera.
    ``nearest``
        Whichever contact is closest. Only sensible with a single support.
    ``center``
        The midpoint of all contacts, i.e. a centre-of-pressure proxy.

    **Limitation, deliberately exposed rather than hidden.** For joints between
    two supports — the thorax and the abdomen — both reactions act, with opposite
    sign, and they partially cancel. The number here is the distance to one
    reference line, not the net moment. It says how much leverage that reference
    has, and it will overstate the net load at the trunk.
    """
    if support not in ("per_side", "nearest", "center"):
        raise ValueError(f"unknown support mode: {support!r}")

    rows: List[Dict[str, float]] = []
    for pose_frame in frames:
        coords = pose_frame.coords
        ref_a = coords.get(scale[0])
        ref_b = coords.get(scale[1])
        if ref_a is None or ref_b is None:
            continue
        torso = float(np.linalg.norm(np.asarray(ref_b, float) - np.asarray(ref_a, float)))
        if torso <= 1e-9:
            continue

        available = [(c, coords.get(c)) for c in contacts]
        available = [(c, p) for c, p in available if p is not None]
        if not available:
            continue
        centre = np.mean([p for _, p in available], axis=0)

        row: Dict[str, float] = {"frame": float(pose_frame.frame), "time": float(pose_frame.time)}
        complete = True
        for joint in joints:
            source = {"chest": "shoulder_mid", "abdomen": "hip_mid"}.get(joint, joint)
            value = coords.get(source)
            if value is None:
                complete = False
                break

            if support == "center":
                row[joint] = horizontal_offset(value, centre, plane) / torso
                continue
            if support == "nearest":
                row[joint] = float(
                    min(horizontal_offset(value, p, plane) for _, p in available)
                ) / torso
                continue

            suffix = joint[-2:] if joint[-2:] in ("_l", "_r") else None
            same_side = [(c, p) for c, p in available if suffix and c.endswith(suffix)]
            if same_side:
                row[joint] = float(
                    min(horizontal_offset(value, p, plane) for _, p in same_side)
                ) / torso
            else:
                row[joint] = horizontal_offset(value, centre, plane) / torso
        if complete:
            rows.append(row)

    if smooth_frames and smooth_frames > 1 and len(rows) > smooth_frames:
        window = int(smooth_frames)
        columns = [c for c in rows[0] if c not in ("frame", "time")]
        for column in columns:
            series = np.array([row[column] for row in rows], dtype=float)
            smoothed = (
                pd.Series(series).rolling(window, center=True, min_periods=1).median().to_numpy()
            )
            for row, value in zip(rows, smoothed):
                row[column] = float(value)
    return rows


def smooth_pixels(frames, window: int = 5) -> None:
    """Gap-fill and low-pass the 2D drawing coordinates, in place.

    Three separate problems are fixed here:

    * **Gaps.** MediaPipe drops a handful of frames per clip, and a dropped
      frame means a joint vanishes for one frame and the segment flickers.
      Missing values are interpolated across the gap so the overlay stays
      continuous.
    * **Jitter.** Pixel coordinates wobble by a few pixels frame to frame, which
      reads as a shaking skeleton even when the underlying pose is steady. A
      short centred moving average removes the wobble.
    * **Sub-pixel location.** MediaPipe reports landmark positions in pixel
      units, and when the model is uncertain a point can still be off by a few
      pixels. A second, tighter moving average over the already-gap-filled
      coordinates pulls each joint toward the sub-pixel position of the
      underlying motion, without adding a second order of lag.

    A centred window is used on purpose: a causal filter would lag the overlay
    behind the athlete, which is the opposite of "follows quickly". Centred
    smoothing needs a few frames of look-ahead, which is free because the whole
    clip is already extracted before anything is drawn.
    """
    if not frames:
        return
    names = set()
    for pose_frame in frames:
        names.update((pose_frame.pixel or {}).keys())
    if not names:
        return

    n = len(frames)
    index = np.arange(n, dtype=float)
    window = max(1, int(window))
    tighten = max(1, window - 2)

    for name in names:
        xs = np.full(n, np.nan)
        ys = np.full(n, np.nan)
        for i, pose_frame in enumerate(frames):
            point = (pose_frame.pixel or {}).get(name)
            if point is not None:
                xs[i], ys[i] = float(point[0]), float(point[1])
        if not np.isfinite(xs).any():
            continue

        for series in (xs, ys):
            good = np.isfinite(series)
            series[~good] = np.interp(index[~good], index[good], series[good])
            if window > 1:
                series[:] = (
                    pd.Series(series).rolling(window, center=True, min_periods=1).mean().to_numpy()
                )
            if tighten > 1:
                series[:] = (
                    pd.Series(series).rolling(tighten, center=True, min_periods=1).mean().to_numpy()
                )
        for i, pose_frame in enumerate(frames):
            if pose_frame.pixel is None:
                pose_frame.pixel = {}
            pose_frame.pixel[name] = np.array([xs[i], ys[i]], dtype=float)


def render_body_video(
    video_path,
    frames,
    rows: List[Dict[str, float]],
    out_path,
    label_threshold: float = 0.55,
    show_baseline_skeleton: bool = True,
    show_text: bool = False,
    show_joints: bool = True,
    pixel_smoothing: int = 3,
):
    """Full-body colour map: arms, thorax, abdomen and both legs.

    Colour is per joint, normalised against that joint's own peak, so every
    segment reaches deep red at the moment its own leverage is largest.

    The frame carries **no text** by default. Numbers belong in the report; a
    clip with a dozen labels on it is harder to read than the movement itself,
    and the viewer ends up reading instead of watching. Set ``show_text=True``
    for a diagnostic overlay.
    """
    import cv2
    from .pose import SKELETON

    if pixel_smoothing and pixel_smoothing > 1:
        smooth_pixels(frames, pixel_smoothing)

    columns = [c for c in rows[0] if c not in ("frame", "time")] if rows else []
    per_joint = peaks(rows, columns)
    by_frame = {int(row["frame"]): row for row in rows}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    writer = cv2.VideoWriter(
        str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    pose_by_frame = {f.frame: f for f in frames}
    near = near_side(frames, SIDES)

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        pose_frame = pose_by_frame.get(idx)
        row = by_frame.get(idx)
        if pose_frame is not None and row is not None:
            pixel = pose_frame.pixel or {}

            if show_baseline_skeleton:
                for a, b in SKELETON:
                    if a in pixel and b in pixel:
                        cv2.line(frame, tuple(np.round(pixel[a]).astype(int)),
                                 tuple(np.round(pixel[b]).astype(int)), (150, 150, 150), 1,
                                 cv2.LINE_AA)

            # draw the whole coloured skeleton first, so joint circles land on
            # top of every segment that passes through them
            segments = [
                (a, b, column)
                for a, b, column in BODY_SEGMENTS
                if a in pixel and b in pixel
                and row.get(column) is not None
                and np.isfinite(row.get(column))
            ]
            for a, b, column in segments:
                value = row.get(column)
                t = value / per_joint.get(column, 1.0)
                colour = _ramp(t)
                # All four limbs are drawn at full colour. Dimming the far side
                # was tempting for clutter, but it reads as "that limb is not
                # under load", which is the opposite of the truth: both arms and
                # both legs carry load in every one of these movements.
                thickness = 3 + int(round(7 * t))
                if column.endswith(("_l", "_r")) and not column.endswith(f"_{near}"):
                    thickness = max(3, thickness - 1)
                pa = np.round(pixel[a]).astype(int)
                pb = np.round(pixel[b]).astype(int)
                # dark casing under the coloured line keeps it legible on any
                # background without needing a label
                cv2.line(frame, tuple(pa), tuple(pb), (25, 25, 25), thickness + 3, cv2.LINE_AA)
                cv2.line(frame, tuple(pa), tuple(pb), colour, thickness, cv2.LINE_AA)

            # then every joint that a coloured segment touches, on top of it
            labels: list = []
            if show_joints:
                drawn: set = set()
                for a, b, column in segments:
                    value = row.get(column)
                    t = value / per_joint.get(column, 1.0)
                    colour = _ramp(t)
                    radius = max(3, (3 + int(round(7 * t))) // 2)
                    for joint in (a, b):
                        if joint in drawn or joint not in pixel:
                            continue
                        drawn.add(joint)
                        point = tuple(np.round(pixel[joint]).astype(int))
                        cv2.circle(frame, point, radius + 1, (25, 25, 25), -1, cv2.LINE_AA)
                        cv2.circle(frame, point, radius, colour, -1, cv2.LINE_AA)

            if show_text:
                for a, b, column in segments:
                    value = row.get(column)
                    t = value / per_joint.get(column, 1.0)
                    if t >= label_threshold:
                        label_cn = MUSCLE.get(column, ("", ""))[0]
                        if label_cn:
                            pa = np.round(pixel[a]).astype(int)
                            pb = np.round(pixel[b]).astype(int)
                            mid = (pa + pb) / 2.0
                            direction = (pb - pa).astype(float)
                            norm = float(np.linalg.norm(direction)) or 1.0
                            offset = np.array([-direction[1], direction[0]]) / norm * 22.0
                            labels.append((f"{label_cn} {100 * t:.0f}%",
                                           (float(mid[0] + offset[0]),
                                            float(mid[1] + offset[1]) - 10),
                                           17, (255, 255, 255)))

                labels.append(("relative joint load", (16, 12), 20, (255, 255, 255)))
                y = 44
                for column in BODY_JOINTS:
                    value = row.get(column)
                    if value is None or not np.isfinite(value):
                        continue
                    labels.append((f"{column:11s} {value:4.2f}", (16, y), 15, (255, 255, 255)))
                    y += 19
                frame = _draw_texts(frame, labels)
        writer.write(frame)
        idx += 1

    cap.release()
    writer.release()
    return out_path


def render_load_video(
    video_path,
    frames,
    rows: List[Dict[str, float]],
    out_path,
    sides: Sequence[str] = SIDES,
    show_muscles: bool = True,
    show_baseline_skeleton: bool = True,
    label_side: Optional[str] = None,
):
    """Draw the skeleton with each arm coloured by its own relative load.

    Colour is normalised **per joint against that joint's own peak**, so the
    shoulder starts near a fifth of its own maximum at lockout and reaches full
    red at the bottom. Each side is drawn from its own landmarks: averaging the
    two sides would put the coloured segment between the arms rather than on
    either of them, which is what an earlier version did wrong.
    """
    import cv2
    from .pose import SKELETON

    columns = [c for c in rows[0] if c not in ("frame", "time")] if rows else []
    per_joint = peaks(rows, columns)
    by_frame = {int(row["frame"]): row for row in rows}
    if label_side is None:
        label_side = near_side(frames, sides)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    writer = cv2.VideoWriter(
        str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )

    pose_by_frame = {f.frame: f for f in frames}

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        pose_frame = pose_by_frame.get(idx)
        row = by_frame.get(idx)
        if pose_frame is not None and row is not None:
            pixel = pose_frame.pixel or {}

            if show_baseline_skeleton:
                for a, b in SKELETON:
                    if a in pixel and b in pixel:
                        cv2.line(
                            frame,
                            tuple(np.round(pixel[a]).astype(int)),
                            tuple(np.round(pixel[b]).astype(int)),
                            (150, 150, 150),
                            1,
                            cv2.LINE_AA,
                        )

            labels = []
            for a, b, column in _segments(sides):
                if a not in pixel or b not in pixel:
                    continue
                value = row.get(column)
                if value is None or not np.isfinite(value):
                    continue
                t = value / per_joint.get(column, 1.0)
                colour = _ramp(t)
                is_near = column.endswith(f"_{label_side}")
                thickness = (3 + int(round(6 * t))) if is_near else (2 + int(round(3 * t)))
                alpha_colour = colour if is_near else tuple(
                    int(c * 0.55 + 235 * 0.45) for c in colour
                )
                pa = np.round(pixel[a]).astype(int)
                pb = np.round(pixel[b]).astype(int)
                cv2.line(frame, tuple(pa), tuple(pb), (35, 35, 35), thickness + 3, cv2.LINE_AA)
                cv2.line(frame, tuple(pa), tuple(pb), alpha_colour, thickness, cv2.LINE_AA)

                if show_muscles and is_near and t > 0.3:
                    joint = column.rsplit("_", 1)[0]
                    label_cn = MUSCLE.get(joint, ("", ""))[0]
                    if label_cn:
                        mid = (pa + pb) / 2.0
                        direction = (pb - pa).astype(float)
                        norm = float(np.linalg.norm(direction)) or 1.0
                        # offset perpendicular to the segment so text sits beside it
                        offset = np.array([-direction[1], direction[0]]) / norm * 26.0
                        org = (float(mid[0] + offset[0]), float(mid[1] + offset[1]) - 12)
                        labels.append((f"{label_cn}  {100 * t:.0f}%", org, 18, (255, 255, 255)))

            header = "relative joint load  (% of that joint's own peak)"
            labels.append((header, (16, 12), 20, (255, 255, 255)))
            y = 44
            for joint in ("elbow", "shoulder"):
                for side in sides:
                    column = f"{joint}_{side}"
                    value = row.get(column)
                    if value is None or not np.isfinite(value):
                        continue
                    t = value / per_joint.get(column, 1.0)
                    labels.append(
                        (f"{joint:9s}{side}  {value:4.2f}  {100 * t:3.0f}%", (16, y), 17, (255, 255, 255))
                    )
                    bar_x, bar_w = 210, int(185 * t)
                    cv2.rectangle(frame, (bar_x, y + 2), (bar_x + 185, y + 13), (90, 90, 90), 1)
                    cv2.rectangle(frame, (bar_x, y + 2), (bar_x + bar_w, y + 13), _ramp(t), -1)
                    y += 22
            frame = _draw_texts(frame, labels)
        writer.write(frame)
        idx += 1

    cap.release()
    writer.release()
    return out_path


def plot_transfer(
    rows: List[Dict[str, float]],
    chain: Sequence[str] = ("elbow", "shoulder"),
    out_png="load_transfer.png",
    reference: Optional[List[float]] = None,
    reference_label: str = "elbow angle (deg)",
):
    """Two panels: absolute lever arms, and the share each joint carries.

    The upper panel answers "how big is the lever arm", the lower answers "who
    has more leverage right now". The lower panel is the one that shows
    transfer: during the descent the shoulder's share climbs while the elbow's
    falls, even though both lever arms grow in absolute terms.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = mean_chain(rows, tuple(chain))
    share_rows = load_share(data, chain)
    if not share_rows:
        raise ValueError("no usable rows to plot")

    times = np.array([row["time"] for row in data], dtype=float)
    share_times = np.array([row["time"] for row in share_rows], dtype=float)
    colours = {"elbow": "#d1495b", "shoulder": "#1f6feb"}

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(11, 6.6), dpi=130, sharex=True, gridspec_kw={"height_ratios": [1.35, 1]}
    )

    for joint in chain:
        ax_top.plot(times, [row.get(joint, np.nan) for row in data], lw=2.0,
                    label=joint, color=colours.get(joint))
        for side in SIDES:
            column = f"{joint}_{side}"
            if any(column in row for row in data):
                ax_top.plot(times, [row.get(column, np.nan) for row in data],
                            lw=0.9, alpha=0.45, color=colours.get(joint), ls=":")
        ax_bot.plot(share_times, [100.0 * row[f"{joint}_share"] for row in share_rows],
                    lw=2.0, label=joint, color=colours.get(joint))

    if reference is not None and len(reference) == len(data):
        ax_ref = ax_top.twinx()
        ax_ref.plot(times, reference, lw=1.2, ls="--", color="#777777", label=reference_label)
        ax_ref.set_ylabel(reference_label, color="#777777")
        ax_ref.tick_params(axis="y", colors="#777777")

    ax_top.set_ylabel("lever arm\n(torso lengths)")
    ax_top.set_title("Lever arm and load share (thick = mean of both sides, dotted = each side)")
    ax_top.grid(alpha=0.25)
    ax_top.legend(loc="upper left")

    ax_bot.set_ylabel("share of leverage (%)")
    ax_bot.set_xlabel("time (s)")
    ax_bot.set_ylim(0, 100)
    ax_bot.grid(alpha=0.25)
    ax_bot.legend(loc="upper left")
    summary = share_summary(data, chain)
    if "shoulder" in summary:
        s = summary["shoulder"]
        ax_bot.set_title(
            f"shoulder share ranges {100 * s['min']:.0f}% - {100 * s['max']:.0f}% "
            f"(mean {100 * s['mean']:.0f}%)",
            fontsize=10,
        )

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    return out_png
