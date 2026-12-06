"""Report for the load-path analysis.

All numbers live here rather than on the video. A clip with a dozen labels on it
is harder to read than the movement itself: the viewer ends up reading numbers
instead of watching the load move. The video shows the colour map, the report
carries the values, and each can be read properly on its own.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

JOINT_CN = {
    "elbow_l": "左肘", "elbow_r": "右肘",
    "shoulder_l": "左肩", "shoulder_r": "右肩",
    "chest": "胸廓", "abdomen": "腹部",
    "knee_l": "左膝", "knee_r": "右膝",
    "ankle_l": "左踝", "ankle_r": "右踝",
}

MUSCLE_CN = {
    "elbow": "肱三头肌", "shoulder": "三角肌前束 / 胸大肌",
    "chest": "胸大肌 / 前锯肌", "abdomen": "腹直肌 / 腹横肌",
    "knee": "股四头肌", "ankle": "小腿三头肌",
}


def _row_stats(frame_df: pd.DataFrame, column: str) -> Optional[dict]:
    if column not in frame_df.columns:
        return None
    values = frame_df[column].astype(float).dropna()
    if values.empty:
        return None
    times = frame_df.loc[values.index, "time"].astype(float)
    peak_index = values.idxmax()
    return {
        "min": float(values.min()),
        "max": float(values.max()),
        "mean": float(values.mean()),
        "peak_time": float(frame_df.loc[peak_index, "time"]),
        "timeline": list(zip(times.round(2).tolist(), values.round(3).tolist())),
    }


def build_payload(
    video_path,
    frames,
    body_rows: List[Dict[str, float]],
    chain_rows: List[Dict[str, float]],
    share: Dict[str, Dict[str, float]],
    fps: float,
    duration: float,
) -> dict:
    body_df = pd.DataFrame(body_rows)
    chain_df = pd.DataFrame(chain_rows)
    joints = {}
    for column in [c for c in body_df.columns if c not in ("frame", "time")]:
        stats = _row_stats(body_df, column)
        if stats:
            stats["label"] = JOINT_CN.get(column, column)
            muscles = [v for k, v in MUSCLE_CN.items() if column.startswith(k)]
            stats["muscles"] = muscles[0] if muscles else "-"
            joints[column] = stats
    chain = {}
    for column in [c for c in chain_df.columns if c not in ("frame", "time")]:
        stats = _row_stats(chain_df, column)
        if stats:
            chain[column] = stats
    return {
        "video": str(video_path),
        "fps": fps,
        "duration_sec": duration,
        "frames": len(frames),
        "joints": joints,
        "chain": chain,
        "share": share,
    }


def write_markdown(path, payload: dict, plot_name: str, video_name: str) -> Path:
    path = Path(path)
    joints = payload["joints"]

    lines = ["# 载荷传导分析报告", ""]
    lines.append(f"- 视频：`{payload['video']}`")
    lines.append(
        f"- {payload['frames']} 帧，{payload['duration_sec']:.1f} 秒，{payload['fps']:.1f} fps"
    )
    lines.append(f"- 标注视频：`{video_name}`")
    lines.append(f"- 曲线图：`{plot_name}`")
    lines.append("")

    lines.append("## 一、各关节相对负荷")
    lines.append("")
    lines.append("单位是「躯干长」，含义是关节到最近支撑点力线的水平距离 ÷ 躯干长度。")
    lines.append("")
    lines.append("| 部位 | 对应肌群 | 最小 | 最大 | 均值 | 峰值时刻 | 变化幅度 |")
    lines.append("|---|---|---|---|---|---|---|")
    for column, stats in joints.items():
        span = stats["max"] / max(stats["min"], 1e-6)
        lines.append(
            f"| {stats['label']} | {stats['muscles']} | {stats['min']:.2f} | "
            f"{stats['max']:.2f} | {stats['mean']:.2f} | {stats['peak_time']:.2f}s | {span:.1f}× |"
        )
    lines.append("")

    share = payload.get("share") or {}
    if share:
        lines.append("## 二、杠杆占比")
        lines.append("")
        lines.append("占比 = 该关节力臂 ÷（肘力臂 + 肩力臂）。这是「谁对支撑力更有杠杆」，不是力的分配。")
        lines.append("")
        lines.append("| 关节 | 最小 | 最大 | 均值 |")
        lines.append("|---|---|---|---|")
        for column, values in share.items():
            lines.append(
                f"| {column} | {100 * values['min']:.1f}% | "
                f"{100 * values['max']:.1f}% | {100 * values['mean']:.1f}% |"
            )
        lines.append("")

    lines.append("## 三、怎么读")
    lines.append("")
    lines.append(
        "变化幅度大的关节，说明它只在动作的一部分时间里承担杠杆；变化幅度小的关节，"
        "说明它从头到尾都在承重。俯卧撑里前者的典型是肩，后者是躯干和腿。"
    )
    lines.append("")
    lines.append("## 四、方法与局限")
    lines.append("")
    lines.append(
        "关节力矩 = 支撑力 × 关节到支撑力线的水平距离。支撑力是常数，"
        "所以力矩的变化完全由力臂的变化决定；只报告比值，不需要知道力有多大。"
    )
    lines.append("")
    lines.append("- 假设支撑力竖直作用在手上和脚尖上，忽略惯性力——慢速动作成立，快速动作不成立。")
    lines.append(
        "- 胸廓和腹部夹在手、脚两个支撑点之间，两个反力方向相反并部分抵消，"
        "报告的是「到最近支撑点的距离」，不是净力矩，会高估。"
    )
    lines.append("- 远侧手臂被躯干遮挡，其深度估计误差较大，左右差异不宜解读为左右不均衡。")
    lines.append("- 肌群名称表示「由哪组肌肉对抗该力矩」，不表示肌肉实际发力大小。")
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_html(path, payload: dict, plot_name: str, video_name: str) -> Path:
    from pathlib import Path as _P

    path = _P(path)
    joints = payload["joints"]
    share = payload.get("share") or {}

    rows = []
    for column, stats in joints.items():
        span = stats["max"] / max(stats["min"], 1e-6)
        rows.append(
            "<tr>"
            f"<td>{stats['label']}</td><td class='m'>{stats['muscles']}</td>"
            f"<td>{stats['min']:.2f}</td><td>{stats['max']:.2f}</td>"
            f"<td>{stats['mean']:.2f}</td><td>{stats['peak_time']:.2f}s</td>"
            f"<td class='v'>{span:.1f}×</td>"
            "</tr>"
        )

    share_rows = "".join(
        f"<tr><td>{column}</td><td>{100 * v['min']:.1f}%</td>"
        f"<td>{100 * v['max']:.1f}%</td><td>{100 * v['mean']:.1f}%</td></tr>"
        for column, v in share.items()
    )

    html = f"""<!doctype html>
<html lang="zh"><head><meta charset="utf-8">
<title>载荷传导分析报告</title>
<style>
 body{{font-family:"Microsoft YaHei",system-ui,sans-serif;max-width:1000px;margin:40px auto;
      padding:0 20px;color:#222;line-height:1.65;background:#fff}}
 h1{{font-size:26px;border-bottom:3px solid #c62828;padding-bottom:10px}}
 h2{{font-size:19px;margin-top:34px;color:#154360}}
 table{{border-collapse:collapse;width:100%;margin:14px 0;font-size:14px}}
 th,td{{border:1px solid #ddd;padding:7px 10px;text-align:right}}
 th{{background:#f4f6f8;font-weight:600;text-align:center}}
 td:first-child,td.m{{text-align:left}}
 td.v{{font-weight:700;color:#c62828}}
 .meta{{color:#666;font-size:14px}}
 img{{max-width:100%;border:1px solid #e2e2e2;border-radius:6px;margin:10px 0}}
 .note{{background:#fff8e1;border-left:4px solid #f5a623;padding:12px 16px;font-size:14px}}
 code{{background:#f2f2f2;padding:1px 5px;border-radius:3px;font-size:13px}}
</style></head><body>
<h1>载荷传导分析报告</h1>
<p class="meta">视频 <code>{payload['video']}</code><br>
{payload['frames']} 帧 · {payload['duration_sec']:.1f} 秒 · {payload['fps']:.1f} fps<br>
标注视频 <code>{video_name}</code></p>

<h2>一、各关节相对负荷</h2>
<p>单位「躯干长」：关节到最近支撑点力线的水平距离 ÷ 躯干长度。</p>
<table><tr><th>部位</th><th>对应肌群</th><th>最小</th><th>最大</th>
<th>均值</th><th>峰值时刻</th><th>变化幅度</th></tr>
{''.join(rows)}
</table>

<h2>二、杠杆占比</h2>
<p>占比 = 该关节力臂 ÷（肘力臂 + 肩力臂）。描述的是「谁对支撑力更有杠杆」，不是力的分配。</p>
<table><tr><th>关节</th><th>最小</th><th>最大</th><th>均值</th></tr>{share_rows}</table>

<h2>三、力臂与占比曲线</h2>
<img src="{plot_name}" alt="lever arm and share">

<h2>四、怎么读</h2>
<p>变化幅度大的关节，只在动作的一部分时间里承担杠杆；变化幅度小的关节，从头到尾都在承重。
俯卧撑里前者的典型是肩，后者是躯干和腿。</p>

<h2>五、方法与局限</h2>
<div class="note">
关节力矩 = 支撑力 × 关节到支撑力线的水平距离。支撑力是常数，所以力矩的变化完全由力臂的
变化决定；只报告比值，不需要知道力有多大。<br><br>
· 假设支撑力竖直作用在手上和脚尖上，忽略惯性力——慢速动作成立，快速动作不成立。<br>
· 胸廓和腹部夹在两个支撑点之间，两个反力部分抵消，报告的是「到最近支撑点的距离」，
不是净力矩，会高估。<br>
· 远侧手臂被躯干遮挡，深度估计误差较大，左右差异不宜解读为左右不均衡。<br>
· 肌群名称表示「由哪组肌肉对抗该力矩」，不表示肌肉实际发力大小。
</div>
</body></html>"""
    path.write_text(html, encoding="utf-8")
    return path
