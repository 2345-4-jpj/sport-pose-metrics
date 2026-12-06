"""Command-line entry point: ``python -m spm.cli --video clip.mp4 --movement squat``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from . import __version__
from .metrics import compute_signals, detect_reps, rep_metrics
from .pose import extract_pose, frames_to_dataframe
from .report import write_frame_csv, write_json, write_markdown, write_per_rep_csv
from .scoring import score_rep, score_session
from .visualize import plot_signals, render_video


def load_movement(config_path, movement: str) -> dict:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"config not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    movements = (data or {}).get("movements", {})
    if movement not in movements:
        raise KeyError(
            f"movement {movement!r} not in config; available: {', '.join(sorted(movements))}"
        )
    spec = dict(movements[movement])
    spec.setdefault("signals", {})
    return spec


def analyse(
    video_path,
    spec: dict,
    out_dir,
    render: bool = True,
    save_landmarks: bool = False,
    model_complexity: int = 1,
    max_frames=None,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/5] extracting pose from {video_path}")
    frames = extract_pose(
        video_path,
        model_complexity=model_complexity,
        progress=True,
        max_frames=max_frames,
    )
    if not frames:
        raise RuntimeError("no pose detected — check camera angle, lighting, and that the full body is in frame")
    print(f"      {len(frames)} frames with a detected person")

    print("[2/5] computing joint-angle signals")
    df = compute_signals(frames, spec)
    if spec.get("dynamics"):
        from .dynamics import compute_velocities

        df = compute_velocities(df, spec)
        print("      angular velocities added")
    write_frame_csv(out_dir / "per_frame.csv", df)
    if save_landmarks:
        write_frame_csv(out_dir / "landmarks.csv", frames_to_dataframe(frames))

    print("[3/5] detecting repetitions")
    rep_cfg = spec.get("reps", {})
    max_rep = rep_cfg.get("max_rep_sec")
    reps = detect_reps(
        df,
        up_threshold=float(rep_cfg.get("up_threshold", 160)),
        down_threshold=float(rep_cfg.get("down_threshold", 100)),
        smooth_frames=int(rep_cfg.get("smooth_frames", 5)),
        min_rep_sec=float(rep_cfg.get("min_rep_sec", 0.6)),
        min_amplitude=float(rep_cfg.get("min_amplitude", 25)),
        max_rep_sec=float(max_rep) if max_rep is not None else None,
    )
    print(f"      {len(reps)} reps")

    print("[4/5] scoring")
    rubric = spec.get("rubric", {})
    scored = []
    for rep in reps:
        metrics = rep_metrics(df, rep, spec)
        scored.append({**rep, "metrics": metrics, "rubric": score_rep(metrics, rubric)})
    session_score = score_session([s["rubric"] for s in scored])

    duration = float(df["time"].max()) if not df.empty else 0.0
    measured_fps = (len(frames) / duration) if duration > 0 else None
    from .dynamics import sampling_note

    # How much of the frame does the subject occupy? Broadcast footage puts the
    # athlete in a small part of a wide shot, which costs landmark precision
    # long before frame rate becomes the limiting factor.
    height_fraction = None
    frame_height = 0.0
    try:
        import cv2 as _cv2

        _cap = _cv2.VideoCapture(str(video_path))
        frame_height = float(_cap.get(_cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        _cap.release()
    except Exception:
        frame_height = 0.0
    try:
        fractions = []
        for pose_frame in frames:
            pixel = pose_frame.pixel or {}
            if not pixel:
                continue
            ys = [float(p[1]) for p in pixel.values()]
            span = max(ys) - min(ys)
            if frame_height > 0:
                fractions.append(span / frame_height)
        if fractions:
            height_fraction = float(sorted(fractions)[len(fractions) // 2])
    except Exception:
        height_fraction = None

    warnings = []
    if height_fraction is not None and height_fraction < 0.25:
        warnings.append(
            f"subject occupies only {height_fraction * 100:.0f}% of frame height — "
            "too small for reliable landmark angles; film closer"
        )
    if measured_fps is not None and measured_fps < 45:
        warnings.append(
            f"{measured_fps:.0f} fps — angular velocities are under-estimated; "
            "use 60-120 fps for striking movements"
        )

    # Does the camera sit where the movement config assumes it does?
    from .dynamics import median_abs_heading, view_consistency

    camera_heading = median_abs_heading(frames)
    view_warning = view_consistency(spec.get("view"), camera_heading)
    if view_warning:
        warnings.append(view_warning)

    result = {
        "version": __version__,
        "movement": spec.get("key", spec.get("label", "movement")),
        "movement_label": spec.get("label", "movement"),
        "meta": {
            "video": str(video_path),
            "frames_analysed": len(frames),
            "duration_sec": duration,
            "fps": measured_fps,
            "sampling_note": sampling_note(measured_fps),
            "subject_height_fraction": height_fraction,
            "declared_view": spec.get("view"),
            "camera_heading_deg": camera_heading,
            "validity_warnings": warnings,
            "primary_signal": spec.get("primary"),
            "has_dynamics": bool(spec.get("dynamics")),
        },
        "rep_count": len(scored),
        "session_score": session_score,
        "reps": scored,
    }
    print(f"      sampling: {result['meta']['sampling_note']}")
    for warning in warnings:
        print(f"      WARNING: {warning}")

    print("[5/5] writing outputs")
    write_json(out_dir / "report.json", result)
    write_markdown(out_dir / "report.md", result)
    write_per_rep_csv(
        out_dir / "per_rep.csv",
        [
            {
                "rep": s["rep"],
                "start_time": s["start_time"],
                "bottom_time": s["bottom_time"],
                "end_time": s["end_time"],
                "score": s["rubric"]["score"],
                **{f"m_{k}": v for k, v in s["metrics"].items()},
            }
            for s in scored
        ],
    )
    try:
        plot_signals(df, scored, out_dir / "signals.png", primary_label=spec.get("primary", "primary"))
        print(f"      wrote {out_dir / 'signals.png'}")
    except Exception as exc:  # plotting is optional, never fatal
        print(f"      plot skipped: {exc}")

    if render:
        out_video = out_dir / "annotated.mp4"
        render_video(video_path, frames, df, scored, out_video, primary_label=f"{spec.get('primary')} (deg)")
        print(f"      wrote {out_video}")

    print(f"\nsession score: {session_score if session_score is None else round(session_score, 1)} / 100")
    for s in scored:
        print(f"  rep {s['rep']}: {s['rubric']['score'] if s['rubric']['score'] is None else round(s['rubric']['score'], 1)}")
    print(f"outputs in {out_dir}")
    return result


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="spm",
        description="Markerless movement-quality assessment from a single video.",
    )
    p.add_argument("--video", required=False, help="input video file")
    p.add_argument("--movement", default="squat", help="movement key from the config (default: squat)")
    p.add_argument("--config", default="configs/movements.yaml", help="path to the movement config")
    p.add_argument("--out", default="results", help="output directory")
    p.add_argument("--no-video", action="store_true", help="skip annotated video rendering")
    p.add_argument("--save-landmarks", action="store_true", help="also dump the raw landmark table")
    p.add_argument("--model-complexity", type=int, default=1, choices=(0, 1, 2))
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--list-movements", action="store_true")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.list_movements:
        data = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
        for key, spec in (data.get("movements") or {}).items():
            print(f"{key:12s} {spec.get('label', '')}  primary={spec.get('primary')}")
        return 0

    if not args.video:
        build_parser().error("--video is required (or use --list-movements)")

    spec = load_movement(args.config, args.movement)
    spec.setdefault("key", args.movement)
    try:
        analyse(
            args.video,
            spec,
            args.out,
            render=not args.no_video,
            save_landmarks=args.save_landmarks,
            model_complexity=args.model_complexity,
            max_frames=args.max_frames,
        )
    except (FileNotFoundError, RuntimeError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
