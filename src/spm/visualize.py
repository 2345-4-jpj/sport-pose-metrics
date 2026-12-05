"""Rendering: annotated video and angle-over-time plots."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


def _draw_skeleton(frame, pose_frame, colour=(120, 220, 120), thickness=2):
    import cv2

    pixel = pose_frame.pixel or {}
    for a, b in _skeleton_pairs():
        if a in pixel and b in pixel:
            pa = tuple(np.round(pixel[a]).astype(int))
            pb = tuple(np.round(pixel[b]).astype(int))
            cv2.line(frame, pa, pb, colour, thickness, cv2.LINE_AA)
    for name, p in pixel.items():
        if name.endswith("_mid"):
            continue
        cv2.circle(frame, tuple(np.round(p).astype(int)), 4, (60, 160, 255), -1, cv2.LINE_AA)


def _skeleton_pairs():
    from .pose import SKELETON

    return SKELETON


def render_video(
    video_path,
    frames,
    df,
    reps: List[dict],
    out_path,
    primary_label: str = "primary angle",
    show_all_signals: bool = True,
) -> Optional[Path]:
    """Write an annotated copy of the input video.

    Frames without a detour detection are passed through untouched. The primary
    angle is printed top-left; the current rep index is printed top-right.
    """
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if width <= 0 or height <= 0:
        cap.release()
        raise ValueError("video reports an invalid frame size")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

    pose_by_frame = {f.frame: f for f in frames}
    signal_cols = [c for c in df.columns if c not in ("frame", "time", "primary")]
    row_by_frame = {int(r["frame"]): r for _, r in df.iterrows()}
    rep_of_frame: Dict[int, int] = {}
    for rep in reps:
        for i in range(int(rep["start_frame"]), int(rep["end_frame"]) + 1):
            rep_of_frame[i] = int(rep["rep"])

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        pose_frame = pose_by_frame.get(idx)
        if pose_frame is not None:
            _draw_skeleton(frame, pose_frame)
            row = row_by_frame.get(idx)
            if row is not None:
                primary = row.get("primary", float("nan"))
                if np.isfinite(primary):
                    cv2.putText(
                        frame,
                        f"{primary_label}: {primary:5.1f} deg",
                        (16, 36),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                if show_all_signals:
                    y = 64
                    for col in signal_cols:
                        val = row.get(col, float("nan"))
                        if isinstance(val, (int, float)) and np.isfinite(val):
                            cv2.putText(
                                frame,
                                f"{col}: {val:5.1f}",
                                (16, y),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.55,
                                (200, 255, 200),
                                1,
                                cv2.LINE_AA,
                            )
                            y += 24
            rep_no = rep_of_frame.get(idx)
            if rep_no is not None:
                cv2.putText(
                    frame,
                    f"REP {rep_no}",
                    (width - 160, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (80, 220, 255),
                    2,
                    cv2.LINE_AA,
                )
        writer.write(frame)
        idx += 1

    cap.release()
    writer.release()
    return out_path


def plot_signals(df, reps: List[dict], out_png, primary_label: str = "primary angle") -> Path:
    """Save a time-series plot of every signal, with detected reps shaded."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if df.empty:
        raise ValueError("nothing to plot: the per-frame table is empty")

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(11, 4.5), dpi=130)
    t = df["time"].to_numpy(dtype=float)

    ax.plot(t, df["primary"].to_numpy(dtype=float), lw=2.2, color="#1f6feb", label=primary_label)

    # Left/right traces are the interesting ones (they expose asymmetry); other
    # single-valued signals such as trunk lean go on a secondary axis.
    side_cols = [c for c in df.columns if c.endswith(("_l", "_r"))]
    for col in side_cols:
        ax.plot(t, df[col].to_numpy(dtype=float), lw=1.0, alpha=0.65, label=col)

    tilt_cols = [
        c for c in df.columns
        if c not in ("frame", "time", "primary") and c not in side_cols
    ]
    if tilt_cols:
        ax2 = ax.twinx()
        for col in tilt_cols:
            ax2.plot(
                t, df[col].to_numpy(dtype=float), lw=1.4, ls="-.", alpha=0.85, label=col
            )
        ax2.set_ylabel("secondary signals (deg)")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7, ncol=3, loc="best")
    else:
        ax.legend(fontsize=7, ncol=3, loc="best")

    for rep in reps:
        ax.axvspan(rep["start_time"], rep["end_time"], color="#f0c419", alpha=0.18)
        ax.axvline(rep["bottom_time"], color="#d1495b", lw=1.0, ls="--")
        ax.annotate(
            f"R{rep['rep']}",
            (rep["bottom_time"], df["primary"].min()),
            fontsize=8,
            color="#d1495b",
        )

    ax.set_xlabel("time (s)")
    ax.set_ylabel("angle (deg)")
    ax.set_title("Joint-angle signals and detected repetitions")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, ncol=3, loc="best")
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    return out_png
