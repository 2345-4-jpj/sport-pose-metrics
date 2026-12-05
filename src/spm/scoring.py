"""Target-band scoring.

Each rubric dimension declares a target range and a tolerance. Inside the range
the dimension scores 100; outside it the score decays linearly to 0 over the
tolerance distance. This keeps the rubric readable and auditable — every number
in the report can be traced back to a threshold in the YAML config.
"""

from __future__ import annotations

import math
from typing import Dict, Optional


def score_value(value, target, tolerance) -> Optional[float]:
    """Score one measurement against a target band. ``None`` when unusable."""
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None

    lo, hi = float(target[0]), float(target[1])
    if lo > hi:
        lo, hi = hi, lo
    if lo <= v <= hi:
        return 100.0

    dist = lo - v if v < lo else v - hi
    tol = float(tolerance or 0.0)
    if tol <= 0:
        return 0.0
    return float(max(0.0, 100.0 * (1.0 - dist / tol)))


def score_rep(metrics: Dict[str, float], rubric: Dict[str, dict]) -> dict:
    """Score one rep. Dimensions whose metric is missing are excluded."""
    dimensions: Dict[str, dict] = {}
    weighted_sum = 0.0
    weight_total = 0.0

    for name, rule in rubric.items():
        weight = float(rule.get("weight", 1.0))
        metric_key = rule["metric"]
        value = metrics.get(metric_key)
        score = score_value(value, rule["target"], rule.get("tolerance", 0.0))
        dimensions[name] = {
            "label_zh": rule.get("label_zh", name),
            "metric": metric_key,
            "value": value,
            "target": list(rule["target"]),
            "score": score,
            "weight": weight,
        }
        if score is not None:
            weighted_sum += score * weight
            weight_total += weight

    total = weighted_sum / weight_total if weight_total > 0 else None
    return {"dimensions": dimensions, "score": total}


def score_session(rep_scores) -> Optional[float]:
    """Mean rep score across the whole clip."""
    values = [r["score"] for r in rep_scores if r.get("score") is not None]
    return sum(values) / len(values) if values else None
