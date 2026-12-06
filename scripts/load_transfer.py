"""Render the load path along the hand-supported chain for one clip.

Usage
    python scripts/load_transfer.py --video clips/pushup.mp4
    python scripts/load_transfer.py --video clips/pushup.mp4 --side r

Each arm is computed and coloured separately: averaging left and right would
place the coloured segment between the two arms instead of on either of them.

Produces, in --out:
    load_transfer.mp4   skeleton coloured by relative joint load, with muscles
    load_transfer.png   lever-arm curves and the share each joint carries
    load_arms.csv       the raw numbers, one row per frame
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spm.angles import angle_at  # noqa: E402
from spm.loadreport import build_payload, write_html, write_markdown  # noqa: E402
from spm.loadpath import (  # noqa: E402
    SIDES,
    joint_loads,
    near_side,
    load_arms,
    mean_chain,
    peaks,
    plot_transfer,
    render_body_video,
    render_load_video,
    share_summary,
    summarise,
)
from spm.pose import extract_pose  # noqa: E402

JOINTS = ("elbow", "shoulder")


def elbow_angle_series(frames, rows):
    """Elbow angle per row, so the plot can show which phase is the descent."""
    by_frame = {f.frame: f for f in frames}
    out = []
    for row in rows:
        pose_frame = by_frame.get(int(row["frame"]))
        if pose_frame is None:
            out.append(float("nan"))
            continue
        pts = [pose_frame.coords.get(j) for j in ("shoulder_mid", "elbow_mid", "wrist_mid")]
        out.append(float("nan") if any(p is None for p in pts) else angle_at(*pts))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True)
    parser.add_argument("--out", default=str(ROOT / "results" / "load_transfer"))
    parser.add_argument("--side", default="near", choices=("near", "both", "l", "r"),
                        help="which arm to colour; numbers always use both sides")
    parser.add_argument("--model-complexity", type=int, default=1, choices=(0, 1, 2))
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--no-muscles", action="store_true")
    parser.add_argument("--plane", default="3d", choices=("3d", "2d"),
                        help="2d ignores depth, which is noisier on wide shots")
    parser.add_argument("--contacts", default="both",
                        choices=("both", "feet", "hands"),
                        help="which points the load is levered against")
    parser.add_argument("--show-text", action="store_true",
                        help="burn numbers onto the video (off by default)")
    parser.add_argument("--no-tracking-smoothing", action="store_true",
                        help="disable MediaPipe temporal smoothing for a faster follow")
    parser.add_argument("--chain-only", action="store_true",
                        help="render only the arm chain instead of the full body")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"extracting pose from {args.video}")
    frames = extract_pose(
        args.video,
        model_complexity=args.model_complexity,
        smooth_landmarks=not args.no_tracking_smoothing,
        progress=False,
    )
    if not frames:
        print("no pose detected")
        return 1
    print(f"{len(frames)} frames with a detected person")

    rows = load_arms(frames, joints=JOINTS)
    if not rows:
        print("no frames had the whole chain visible")
        return 1
    print(f"{len(rows)} frames with the full chain\n")

    pd.DataFrame(rows).to_csv(out_dir / "load_arms.csv", index=False, encoding="utf-8-sig")

    data = mean_chain(rows, JOINTS)
    columns = [f"{j}_{s}" for j in JOINTS for s in SIDES]
    per_joint = peaks(rows, columns)

    print("peak lever arm per side (torso lengths):")
    for joint in JOINTS:
        left, right = per_joint.get(f"{joint}_l", 0.0), per_joint.get(f"{joint}_r", 0.0)
        print(f"  {joint:<10} left {left:5.3f}   right {right:5.3f}")

    stats = summarise(data, JOINTS)
    print(f"\n{'joint':<12}{'peak':>8}{'at (s)':>9}{'mean':>8}{'min':>8}   peak/min")
    for joint in JOINTS:
        if joint not in stats:
            continue
        s = stats[joint]
        values = [row[joint] for row in data if joint in row]
        low = min(values) if values else float("nan")
        ratio = s["peak"] / low if low > 1e-9 else float("inf")
        print(f"{joint:<12}{s['peak']:>8.2f}{s['peak_time']:>9.2f}"
              f"{s['mean']:>8.2f}{low:>8.2f}   {ratio:>5.1f}x")

    share = share_summary(data, JOINTS)
    print("\nshare of leverage  d_j / (d_elbow + d_shoulder):")
    for joint in JOINTS:
        if joint not in share:
            continue
        s = share[joint]
        print(f"  {joint:<10} min {100 * s['min']:5.1f}%   max {100 * s['max']:5.1f}%"
              f"   mean {100 * s['mean']:5.1f}%")

    print("\nwriting outputs")
    png = plot_transfer(data, JOINTS, out_dir / "load_transfer.png",
                        reference=elbow_angle_series(frames, rows),
                        reference_label="elbow angle (deg)")
    print(f"  {png}")

    contact_map = {
        "both": ("wrist_l", "wrist_r", "toe_l", "toe_r"),
        "feet": ("toe_l", "toe_r"),
        "hands": ("wrist_l", "wrist_r"),
    }
    contacts = contact_map[args.contacts]
    print(f"supports: {', '.join(contacts)}")
    body_rows = joint_loads(frames, contacts=contacts, plane=args.plane)
    if body_rows:
        body_df = pd.DataFrame(body_rows)
        body_df.to_csv(out_dir / "load_body.csv", index=False, encoding="utf-8-sig")
        print("\nfull-body lever-arm variation (per joint, over the clip):")
        print(f"  {'joint':<11}{'min':>7}{'max':>7}{'varies':>10}")
        for column in [c for c in body_df.columns if c not in ("frame", "time")]:
            values = body_df[column].astype(float)
            span = values.max() / max(values.min(), 1e-6)
            print(f"  {column:<11}{values.min():>7.2f}{values.max():>7.2f}{span:>9.1f}x")

    if not args.no_video and not args.chain_only:
        if body_rows:
            mp4 = render_body_video(
                args.video, frames, body_rows, out_dir / "load_transfer.mp4"
            )
            print(f"  {mp4}  (full body)")
    elif not args.no_video:
        if args.side == "both":
            sides = SIDES
        elif args.side == "near":
            sides = (near_side(frames, SIDES),)
        else:
            sides = (args.side,)
        try:
            mp4 = render_load_video(
                args.video, frames, rows, out_dir / "load_transfer.mp4",
                sides=sides, show_muscles=not args.no_muscles,
            )
            print(f"  {mp4}")
        except Exception as exc:
            print(f"  video render skipped: {exc}")

    print(f"  {out_dir / 'load_arms.csv'}")

    if body_rows:
        duration = frames[-1].time - frames[0].time if len(frames) > 1 else 0.0
        payload = build_payload(
            args.video, frames, body_rows, rows,
            share_summary(data, JOINTS),
            fps=(len(frames) / duration) if duration > 0 else 0.0,
            duration=duration,
        )
        md = write_markdown(
            out_dir / "load_report.md", payload, "load_transfer.png", "load_transfer.mp4"
        )
        html = write_html(
            out_dir / "load_report.html", payload, "load_transfer.png", "load_transfer.mp4"
        )
        print(f"  {md}")
        print(f"  {html}")
    print(
        "\nnote: lever-arm ratio, not force. Assumes the support force acts "
        "vertically at each hand and ignores inertia — reasonable for a slow "
        "push-up, not for a fast strike. Muscle names say which group resists the "
        "moment, not how hard it is working."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
