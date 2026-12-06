"""How much does frame rate change the numbers?

Takes one video, extracts the pose track **once** at full rate, then re-runs the
whole measurement chain on every N-th frame while keeping the real timestamps.
That isolates the effect of temporal sampling from every other source of error.

What this models well
    The loss of information from sampling a fast movement less often: fewer
    points across the acceleration phase, a lower and later measured peak.

What it does not model
    A camera genuinely recording at 30 fps also has *more motion blur per frame*
    than one recording at 240 fps. Real low-frame-rate footage would therefore
    be somewhat worse than this simulation suggests. Treat these numbers as a
    lower bound on the error.

Usage
    python scripts/framerate_study.py --video clip.mp4 --movement badminton_smash
    python scripts/framerate_study.py --video clip.mp4 --movement badminton_smash --strides 1,2,4,8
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
from spm.dynamics import compute_velocities  # noqa: E402
from spm.metrics import compute_signals, detect_reps, rep_metrics  # noqa: E402
from spm.pose import extract_pose  # noqa: E402


def measure(frames, spec, stride: int):
    """Run the measurement chain on every ``stride``-th frame."""
    subset = frames[::stride]
    if len(subset) < 5:
        return None, None
    df = compute_signals(subset, spec)
    if spec.get("dynamics"):
        df = compute_velocities(df, spec)
    rep_cfg = spec.get("reps", {})
    max_rep = rep_cfg.get("max_rep_sec")
    reps = detect_reps(
        df,
        up_threshold=float(rep_cfg.get("up_threshold", 160)),
        down_threshold=float(rep_cfg.get("down_threshold", 100)),
        smooth_frames=int(rep_cfg.get("smooth_frames", 3)),
        min_rep_sec=float(rep_cfg.get("min_rep_sec", 0.15)),
        min_amplitude=float(rep_cfg.get("min_amplitude", 40)),
        max_rep_sec=float(max_rep) if max_rep is not None else None,
    )
    rows = [rep_metrics(df, rep, spec) for rep in reps]
    return df, rows


def summarise(rows, joints, primary: str):
    if not rows:
        return {"reps": 0}
    out = {"reps": len(rows)}
    base = [r.get("min_primary") for r in rows if r.get("min_primary") is not None]
    if base:
        out["min_primary_mean"] = float(np.mean(base))
        out["min_primary_sd"] = float(np.std(base, ddof=1)) if len(base) > 1 else 0.0
    for joint in joints:
        values = [r.get(f"{joint}_peak_vel") for r in rows if r.get(f"{joint}_peak_vel") is not None]
        if values:
            out[f"{joint}_peak_vel_mean"] = float(np.mean(np.abs(values)))
            out[f"{joint}_peak_vel_max"] = float(np.max(np.abs(values)))
    spans = [r.get("seq_span_ms") for r in rows if r.get("seq_span_ms") is not None]
    if spans:
        out["seq_span_ms_mean"] = float(np.mean(spans))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True)
    parser.add_argument("--movement", default="badminton_smash")
    parser.add_argument("--config", default=str(ROOT / "configs" / "movements.yaml"))
    parser.add_argument("--strides", default="1,2,4,8", help="frame strides, e.g. 1,2,4,8")
    parser.add_argument("--out", default=str(ROOT / "results" / "framerate_study"))
    parser.add_argument("--model-complexity", type=int, default=1, choices=(0, 1, 2))
    args = parser.parse_args()

    spec = load_movement(args.config, args.movement)
    spec.setdefault("key", args.movement)
    joints = (spec.get("dynamics") or {}).get("joints") or []

    print(f"extracting pose once from {args.video}")
    frames = extract_pose(args.video, model_complexity=args.model_complexity, progress=False)
    if len(frames) < 10:
        print("not enough frames with a detected person")
        return 1
    duration = frames[-1].time - frames[0].time
    source_fps = len(frames) / duration if duration > 0 else float("nan")
    print(f"{len(frames)} frames, {duration:.2f} s, source ≈ {source_fps:.1f} fps")

    strides = [int(s) for s in args.strides.split(",") if s.strip()]
    records = []
    for stride in strides:
        rate = source_fps / stride
        df, rows = measure(frames, spec, stride)
        if df is None:
            print(f"  stride {stride}: too few frames, skipped")
            continue
        summary = summarise(rows, joints, spec.get("primary", ""))
        summary["stride"] = stride
        summary["effective_fps"] = round(rate, 2)
        summary["sample_interval_ms"] = round(1000.0 * stride / source_fps, 1)
        records.append(summary)
        print(f"  stride {stride:>2}  ≈{rate:6.1f} fps  reps={summary.get('reps')}")

    if not records:
        print("no usable results")
        return 1

    table = pd.DataFrame(records).sort_values("effective_fps", ascending=False)
    reference = table.iloc[0]

    print("\n" + "=" * 78)
    print(f"frame-rate sensitivity — {spec.get('label', args.movement)}")
    print("=" * 78)
    columns = ["effective_fps", "sample_interval_ms", "reps"] + [
        c for c in table.columns if c.endswith(("_peak_vel_mean", "_peak_vel_max", "_mean", "_sd"))
        and c not in ("sample_interval_ms",)
    ]
    with pd.option_context("display.width", 200, "display.max_columns", 50):
        print(table[columns].to_string(index=False, float_format=lambda v: f"{v:8.1f}"))

    print("\nrelative to the highest frame rate (percent change):")
    for column in [c for c in table.columns if c.endswith("_peak_vel_max")]:
        print(f"  {column}")
        for _, row in table.iterrows():
            if pd.isna(row.get(column)) or pd.isna(reference.get(column)) or reference.get(column) == 0:
                continue
            change = 100.0 * (row[column] - reference[column]) / reference[column]
            print(f"    {row['effective_fps']:6.1f} fps : {change:+6.1f}%")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"framerate_{spec.get('key', args.movement)}.csv"
    table.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"\nwrote {csv_path}")
    print(
        "\nnote: this simulates temporal sampling only. Real low-frame-rate footage "
        "also carries more motion blur per frame, so the true error is larger."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
