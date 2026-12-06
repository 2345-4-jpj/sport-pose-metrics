"""Proximal-to-distal power flow for a striking movement.

Draws the whole body as one connected skeleton and colours each limb segment by
the angular speed of the joint that drives it. The chain, bottom to top:

    knee/ankle -> pelvis rotation -> trunk rotation -> shoulder -> elbow

Both legs and both arms are drawn. An earlier version drew only the left leg and
the right arm, and additionally extrapolated a "racket" line out of the right
wrist, which put three lines on that arm and left the other two limbs with no
colour at all. Both were plainly wrong: a chain that is missing two of its four
limbs is not a chain.

What the colour means, precisely: **angular speed of that segment about its
joint**, in degrees per second, scaled by that segment's own peak in the clip.
It is not muscle force and it is not newtons. Speed is the honest quantity a
single camera can measure, and the *order* in which the segments peak is the
part that carries the coaching meaning.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spm.cli import load_movement  # noqa: E402
from spm.dynamics import compute_velocities, sequencing  # noqa: E402
from spm.loadpath import _ramp, smooth_pixels  # noqa: E402
from spm.metrics import compute_signals  # noqa: E402
from spm.pose import extract_pose  # noqa: E402

#: (segment start, segment end, driving link, label)
#:
#: Four limbs, two links each, plus the two trunk outlines and the pelvis line.
#: Every joint is a real landmark, so the skeleton is fully connected.
#:
#: The trunk is drawn as its two side outlines rather than as a midline from
#: shoulder_mid to hip_mid. The midline ends at the same point the arms start
#: from, so at a pose with the arms overhead it converged with both arm segments
#: and read as a third line on the arm.
FLOW_SEGMENTS = (
    # left leg
    ("hip_l", "knee_l", "knee_l", "左大腿"),
    ("knee_l", "ankle_l", "knee_l", "左小腿"),
    # right leg
    ("hip_r", "knee_r", "knee_r", "右大腿"),
    ("knee_r", "ankle_r", "knee_r", "右小腿"),
    # pelvis and trunk
    ("hip_l", "hip_r", "pelvis_rot", "骨盆"),
    ("shoulder_l", "hip_l", "trunk_twist", "左躯干"),
    ("shoulder_r", "hip_r", "trunk_twist", "右躯干"),
    # left arm
    ("shoulder_l", "elbow_l", "arm_l", "左上臂"),
    ("elbow_l", "wrist_l", "elbow_l", "左前臂"),
    # right arm
    ("shoulder_r", "elbow_r", "arm_r", "右上臂"),
    ("elbow_r", "wrist_r", "elbow_r", "右前臂"),
)

#: Joints whose *own side* velocity is needed, so each limb can be coloured
#: independently rather than all four sharing the two-side average.
SIDE_LINKS = (
    "knee_l", "knee_r",
    "arm_l", "arm_r",
    "elbow_l", "elbow_r",
)


def _robust_peak(values: np.ndarray) -> float:
    """95th percentile, so one tracking spike cannot own the colour scale."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 1.0
    peak = float(np.percentile(np.abs(finite), 95))
    return peak if peak > 1e-6 else 1.0


def build_activity(df: pd.DataFrame, links) -> pd.DataFrame:
    out = df[["frame", "time"]].copy()
    for link in links:
        column = f"{link}_vel"
        if column not in df.columns:
            raise KeyError(f"missing velocity column {column}")
        out[link] = df[column].astype(float).abs()
    return out


def render_flow(video_path, frames, activity, out_path, racket: bool = False):
    """Draw the connected skeleton, coloured per limb segment.

    A thin grey full-body skeleton is drawn underneath the coloured chain. Without
    it the figure is ten disconnected coloured bars with no head, neck or feet,
    which reads as a broken skeleton rather than a body with highlighted load
    paths.

    ``racket`` is off by default. Extending the forearm to fake a racket puts a
    third line on that arm which reads as an extra limb; when it is enabled it is
    drawn dashed so it cannot be mistaken for a body segment.
    """
    import cv2
    from spm.pose import SKELETON

    smooth_pixels(frames, 5)

    links = sorted({s[2] for s in FLOW_SEGMENTS})
    peaks = {link: _robust_peak(activity[link].to_numpy()) for link in links}

    by_frame = {int(r["frame"]): r for _, r in activity.iterrows()}
    pose_by_frame = {f.frame: f for f in frames}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(video_path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    writer = cv2.VideoWriter(
        str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        pose_frame = pose_by_frame.get(idx)
        row = by_frame.get(idx)
        if pose_frame is not None and row is not None:
            pixel = pose_frame.pixel or {}

            # thin grey body underneath, so the figure reads as a person
            for a, b in SKELETON:
                if a in pixel and b in pixel:
                    cv2.line(frame,
                             tuple(np.round(pixel[a]).astype(int)),
                             tuple(np.round(pixel[b]).astype(int)),
                             (155, 155, 155), 1, cv2.LINE_AA)

            drawn = [
                (a, b, link)
                for a, b, link, _label in FLOW_SEGMENTS
                if a in pixel and b in pixel
            ]
            for a, b, link in drawn:
                t = min(1.0, float(row.get(link, 0.0)) / peaks.get(link, 1.0))
                colour = _ramp(t)
                thickness = 4 + int(round(8 * t))
                pa = tuple(np.round(pixel[a]).astype(int))
                pb = tuple(np.round(pixel[b]).astype(int))
                cv2.line(frame, pa, pb, (25, 25, 25), thickness + 3, cv2.LINE_AA)
                cv2.line(frame, pa, pb, colour, thickness, cv2.LINE_AA)

            # joints on top, so connections never look broken
            radii: dict = {}
            for a, b, link in drawn:
                t = min(1.0, float(row.get(link, 0.0)) / peaks.get(link, 1.0))
                radius = max(3, (4 + int(round(8 * t))) // 2)
                for joint in (a, b):
                    radii[joint] = max(radii.get(joint, 0), radius)
            for joint, radius in radii.items():
                point = tuple(np.round(pixel[joint]).astype(int))
                cv2.circle(frame, point, radius + 1, (25, 25, 25), -1, cv2.LINE_AA)
                cv2.circle(frame, point, radius, (245, 245, 245), -1, cv2.LINE_AA)

            if racket and "elbow_r" in pixel and "wrist_r" in pixel:
                fore = np.asarray(pixel["wrist_r"]) - np.asarray(pixel["elbow_r"])
                length = float(np.linalg.norm(fore))
                if length > 1e-6:
                    tip = np.asarray(pixel["wrist_r"]) + fore
                    t = min(1.0, float(row.get("elbow_r", 0.0)) / peaks.get("elbow_r", 1.0))
                    _dashed_line(frame, tuple(np.round(pixel["wrist_r"]).astype(int)),
                                 tuple(np.round(tip).astype(int)), _ramp(t), 2)
        writer.write(frame)
        idx += 1

    cap.release()
    writer.release()
    return out_path


def _dashed_line(frame, p0, p1, colour, thickness, dash=9, gap=7):
    import cv2

    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    total = float(np.linalg.norm(p1 - p0))
    if total < 1e-6:
        return
    direction = (p1 - p0) / total
    pos = 0.0
    while pos < total:
        start = p0 + direction * pos
        end = p0 + direction * min(total, pos + dash)
        cv2.line(frame, tuple(np.round(start).astype(int)),
                 tuple(np.round(end).astype(int)), colour, thickness, cv2.LINE_AA)
        pos += dash + gap


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True)
    parser.add_argument("--movement", default="badminton_smash")
    parser.add_argument("--config", default=str(ROOT / "configs" / "movements.yaml"))
    parser.add_argument("--out", default=str(ROOT / "results" / "power_flow"))
    parser.add_argument("--model-complexity", type=int, default=1, choices=(0, 1, 2))
    parser.add_argument("--racket", action="store_true",
                        help="extend the forearm as a dashed racket line")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = load_movement(args.config, args.movement)
    spec.setdefault("key", args.movement)

    # make sure every per-side link is computed
    dynamics = spec.setdefault("dynamics", {})
    joints = list(dynamics.get("joints") or [])
    for link in SIDE_LINKS:
        if link not in joints:
            joints.append(link)
    dynamics["joints"] = joints

    print(f"extracting pose from {args.video}")
    frames = extract_pose(args.video, model_complexity=args.model_complexity, progress=False)
    if not frames:
        print("no pose detected")
        return 1
    print(f"{len(frames)} frames")

    df = compute_signals(frames, spec)
    df = compute_velocities(df, spec)
    links = sorted({s[2] for s in FLOW_SEGMENTS})
    activity = build_activity(df, links)
    activity.to_csv(out_dir / "flow_activity.csv", index=False, encoding="utf-8-sig")

    print("\npeak angular speed per segment (deg/s):")
    peak_times = {}
    for link in links:
        values = activity[link].to_numpy()
        if not np.isfinite(values).any():
            continue
        index = int(np.nanargmax(values))
        peak_times[link] = float(activity.loc[index, "time"])
        print(f"  {link:<12} {values[index]:8.0f} deg/s   at {peak_times[link]:5.2f}s")

    seq = sequencing(peak_times, links)
    if seq["order"]:
        print("\npeak timing over the whole clip: " + " -> ".join(seq["order"]))
        print("  (a whole clip contains several strokes, so this order is not a")
        print("   within-stroke sequence; segment the clip first)")

    if not args.no_video:
        mp4 = render_flow(args.video, frames, activity,
                          out_dir / "power_flow.mp4", racket=args.racket)
        print(f"\n  {mp4}")

    print(
        "\nnote: colour = angular speed of that segment, scaled by its own peak. "
        "Not force."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
