"""Result serialisation: JSON, CSVs and a human-readable Markdown report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List


def write_json(path, payload) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def write_per_rep_csv(path, rows: List[dict]) -> Path:
    import pandas as pd

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def write_frame_csv(path, df) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def _fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.1f}"
    return str(value)


def write_markdown(path, result: dict) -> Path:
    """Render the report a coach or a reviewer can read without any tooling."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    lines = []
    lines.append(f"# Movement assessment — {result.get('movement_label', result.get('movement', ''))}")
    lines.append("")
    meta = result.get("meta", {})
    lines.append(f"- video: `{meta.get('video', '-')}`")
    lines.append(f"- frames analysed: {meta.get('frames_analysed', '-')}")
    lines.append(f"- duration: {_fmt(meta.get('duration_sec'))} s @ {_fmt(meta.get('fps'))} fps")
    lines.append(f"- reps detected: {result.get('rep_count', 0)}")
    lines.append(f"- **session score: {_fmt(result.get('session_score'))} / 100**")
    lines.append("")

    reps = result.get("reps", [])
    if reps:
        lines.append("## Per-repetition scores")
        lines.append("")
        rubric_names = list(reps[0]["rubric"]["dimensions"].keys())
        header = ["rep", "time (s)"] + [reps[0]["rubric"]["dimensions"][n]["label_zh"] for n in rubric_names] + ["score"]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "---|" * len(header))
        for rep in reps:
            cells = [str(rep["rep"]), _fmt(rep["start_time"])]
            for name in rubric_names:
                dim = rep["rubric"]["dimensions"][name]
                cells.append(f"{_fmt(dim['value'])} → {_fmt(dim['score'])}")
            cells.append(_fmt(rep["rubric"]["score"]))
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

        lines.append("## Measurements")
        lines.append("")
        keys = [k for k in reps[0].get("metrics", {}) if not k.startswith("_")]
        lines.append("| rep | " + " | ".join(keys) + " |")
        lines.append("|" + "---|" * (len(keys) + 1))
        for rep in reps:
            metrics = rep.get("metrics", {})
            lines.append(
                "| " + str(rep["rep"]) + " | " + " | ".join(_fmt(metrics.get(k)) for k in keys) + " |"
            )
        lines.append("")

    lines.append("## Notes")
    lines.append("")
    lines.append(
        "Scores come from a fixed rubric in the movement config: 100 inside the target "
        "band, decaying linearly to 0 across the tolerance band. They are intended for "
        "within-subject trend monitoring, not for clinical or diagnostic use."
    )
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    return path
