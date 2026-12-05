"""Convenience wrapper: analyse every clip in a directory.

Usage:
    python scripts/run_example.py --video examples/squat_side.mp4 --movement squat
    python scripts/run_example.py --dir examples --movement squat
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spm.cli import analyse, load_movement  # noqa: E402

VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video")
    parser.add_argument("--dir")
    parser.add_argument("--movement", default="squat")
    parser.add_argument("--config", default=str(ROOT / "configs" / "movements.yaml"))
    parser.add_argument("--out", default=str(ROOT / "results"))
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()

    spec = load_movement(args.config, args.movement)
    spec.setdefault("key", args.movement)

    if args.video:
        clips = [Path(args.video)]
    elif args.dir:
        clips = sorted(
            p for p in Path(args.dir).iterdir() if p.suffix.lower() in VIDEO_SUFFIXES
        )
        if not clips:
            print(f"no video files in {args.dir}")
            return 1
    else:
        parser.error("pass --video or --dir")

    failures = 0
    for clip in clips:
        out = Path(args.out) / clip.stem
        print(f"\n=== {clip.name} -> {out}")
        try:
            analyse(clip, spec, out, render=not args.no_video)
        except Exception as exc:
            failures += 1
            print(f"failed: {exc}")

    print(f"\n{len(clips) - failures}/{len(clips)} clips processed")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
