"""Offline video reward calculator for H3 post-training.

The calculator scores evaluation reports that already exist after a run.
It does not train a model, emit gradients, or call a GPU.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path


class VideoRewardInputError(ValueError):
    """Raised when a reward input cannot be read or has an unsupported shape."""


# Frozen reference distribution. The project uses the M6 cell as the first
# practical reference because all frozen prompts have scores for that cell.
# Replace these values with a base-model reference when one is generated.
DEFAULT_BASELINE_STATS = {
    "clip.self_cosine": (0.3277, 0.005),
    "vbench.subject_consistency": (0.9681, 0.02),
    "vbench.background_consistency": (0.9818, 0.01),
    "vbench.motion_smoothness": (0.9836, 0.01),
    "vbench.dynamic_degree": (0.9231, 0.05),
    "vbench.aesthetic_quality": (0.6321, 0.03),
    "vbench.imaging_quality": (67.0143, 2.0),
}
DEFAULT_REWARD_WEIGHTS = {"alpha": 1.0, "beta": 0.5, "gamma": 1.0, "delta": 0.02, "eta": 1.0}
_VBENCH_KEYS = (
    "subject_consistency",
    "background_consistency",
    "motion_smoothness",
    "dynamic_degree",
    "aesthetic_quality",
    "imaging_quality",
)
_QUALITY_KEYS = (
    "subject_consistency",
    "background_consistency",
    "motion_smoothness",
    "aesthetic_quality",
    "imaging_quality",
)
_CLIP_FIELDS = ("self_cosine", "mean_self_cosine", "mean_self")


def _number(value):
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _ratio(value):
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, str) and "/" in value:
        left, _, right = value.partition("/")
        a, b = _number(left.strip()), _number(right.strip())
        return a / b if a is not None and b not in (None, 0) else None
    return _number(value)


def read_json_object(path):
    p = Path(path)
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise VideoRewardInputError(f"file not found: {p}") from exc
    except json.JSONDecodeError as exc:
        raise VideoRewardInputError(f"invalid JSON in {p}: {exc}") from exc
    if isinstance(payload, dict):
        return payload
    if isinstance(payload, list):
        return {"items": payload}
    raise VideoRewardInputError(f"expected object or array in {p}")


def select_cell(data, cell):
    if cell is None:
        return data
    for key in ("cells", "items", "results_by_cell"):
        group = data.get(key)
        if isinstance(group, dict) and cell in group and isinstance(group[cell], dict):
            return group[cell]
        if isinstance(group, list):
            for row in group:
                if isinstance(row, dict) and str(row.get("id") or row.get("cell") or row.get("name")) == cell:
                    return row
    if cell in data and isinstance(data[cell], dict):
        return data[cell]
    if "cells" not in data and "items" not in data and "results_by_cell" not in data:
        return data
    raise VideoRewardInputError(f"cell {cell!r} not found in report")


def extract_clip_metrics(data):
    clip = data.get("clip") if isinstance(data.get("clip"), dict) else data
    results = clip.get("results")
    output = {}
    if isinstance(results, list) and results:
        values = []
        best = []
        for row in results:
            if not isinstance(row, dict):
                continue
            for key in _CLIP_FIELDS:
                value = _number(row.get(key))
                if value is not None:
                    values.append(value)
                    break
            rate = _ratio(row.get("best_is_self"))
            if rate is not None:
                best.append(rate)
        if values:
            output["clip.self_cosine"] = statistics.mean(values)
        if best:
            output["clip.best_is_self_rate"] = statistics.mean(best)
        return output
    for key in _CLIP_FIELDS:
        value = _number(clip.get(key))
        if value is not None:
            output["clip.self_cosine"] = value
            break
    best = _ratio(clip.get("best_is_self"))
    if best is not None:
        output["clip.best_is_self_rate"] = best
    return output


def extract_vbench_metrics(data):
    group = data.get("vbench") if isinstance(data.get("vbench"), dict) else data
    dims = group.get("dims") if isinstance(group.get("dims"), dict) else group
    output = {}
    for key in _VBENCH_KEYS:
        raw = dims.get(key)
        if isinstance(raw, dict) and raw.get("status") == "failed":
            continue
        if isinstance(raw, dict):
            raw = raw.get("mean", raw.get("score", raw.get("value")))
        value = _number(raw)
        if value is not None:
            output[f"vbench.{key}"] = value
    return output


def z_score(name, value, *, stats=None):
    active = stats or DEFAULT_BASELINE_STATS
    base = active.get(name)
    if base is None:
        return None
    mean, std = base
    if not std:
        raise VideoRewardInputError(f"zero standard deviation for {name}")
    return max(-3.0, min(3.0, (value - mean) / std))


def compute_group_advantages(rewards, *, eps=1e-6):
    values = [_number(v) for v in rewards]
    if any(v is None for v in values):
        raise VideoRewardInputError("rewards must be numeric")
    values = [v for v in values if v is not None]
    if not values:
        return []
    mean = statistics.mean(values)
    std = statistics.pstdev(values) if len(values) > 1 else 0.0
    return [(v - mean) / (std + eps) for v in values]


def compute_video_reward(
    *,
    raw,
    weights=None,
    stats=None,
    motion_target=None,
    motion_band=0.1,
):
    active_weights = dict(weights or DEFAULT_REWARD_WEIGHTS)
    active_stats = stats or DEFAULT_BASELINE_STATS
    z = {}
    for name, value in raw.items():
        value = z_score(name, value, stats=active_stats)
        if value is not None:
            z[name] = value
    z_clip = z.get("clip.self_cosine")
    notes = []
    if z_clip is None:
        return {
            "status": "insufficient_data",
            "raw": raw,
            "z": z,
            "components": {},
            "weights": active_weights,
            "total": None,
            "notes": ["clip.self_cosine is required to compute the reward."],
        }
    quality_z = [z[f"vbench.{k}"] for k in _QUALITY_KEYS if f"vbench.{k}" in z]
    if not quality_z:
        notes.append("No VBench quality dimension was available; total uses CLIP and penalties only.")
        mean_quality = None
    else:
        mean_quality = statistics.mean(quality_z)
    alpha = active_weights.get("alpha", 1.0)
    beta = active_weights.get("beta", 0.5)
    gamma = active_weights.get("gamma", 1.0)
    delta = active_weights.get("delta", 0.02)
    eta = active_weights.get("eta", 1.0)
    clip_penalty = max(0.0, -z_clip - delta)
    quality_penalty = sum(max(0.0, -value - eta) for value in quality_z)
    penalty = clip_penalty + quality_penalty
    motion_constraint = 0.0
    if motion_target is not None and "vbench.dynamic_degree" in raw:
        gap = abs(raw["vbench.dynamic_degree"] - motion_target) - motion_band
        motion_constraint = -max(0.0, gap)
    else:
        notes.append(
            "dynamic_degree is not added as a bonus; it is used only as an interval penalty when a target is supplied.",
        )
    total = z_clip
    if mean_quality is not None:
        total += alpha * mean_quality
    total += beta * motion_constraint - gamma * penalty
    components = {
        "z_clip": z_clip,
        "mean_quality_z": mean_quality,
        "n_quality_dims": len(quality_z),
        "motion_constraint": motion_constraint,
        "penalty": penalty,
        "clip_penalty": clip_penalty,
        "quality_penalty": quality_penalty,
    }
    return {
        "status": "ok",
        "raw": raw,
        "z": z,
        "components": components,
        "weights": active_weights,
        "total": total,
        "notes": notes,
    }


def build_video_reward_report(
    *,
    inputs,
    cell,
    raw,
    weights=None,
    stats=None,
    motion_target=None,
    motion_band=0.1,
):
    computed = compute_video_reward(
        raw=raw,
        weights=weights,
        stats=stats,
        motion_target=motion_target,
        motion_band=motion_band,
    )
    return {
        "version": 2,
        "status": computed["status"],
        "inputs": inputs,
        "cell": cell,
        "raw": computed["raw"],
        "z": computed["z"],
        "components": computed["components"],
        "weights": computed["weights"],
        "total": computed["total"],
        "notes": computed["notes"],
    }


def write_video_reward_report(path, report):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parse_weights(value):
    if not value:
        return None
    try:
        payload = json.loads(value)
    except json.JSONDecodeError as exc:
        raise VideoRewardInputError(f"invalid weights JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise VideoRewardInputError("weights must be a JSON object")
    output = {}
    for key, raw in payload.items():
        number = _number(raw)
        if number is None or number < 0:
            raise VideoRewardInputError(f"invalid weight for {key}: {raw!r}")
        output[str(key)] = number
    return output


def collect_reward_inputs(*, vbench_path, clip_path=None, cell=None):
    """Read existing reports and merge their metrics for one cell.

    The VBench report may already contain a clip summary. A separate clip
    report is supported so either the stage2 results file or a run-local
    clip_scores.json can be used.
    """
    vbench = read_json_object(vbench_path)
    selected = select_cell(vbench, cell)
    raw = extract_vbench_metrics(selected)
    raw.update(extract_clip_metrics(selected))
    inputs = {"vbench": str(vbench_path)}
    if clip_path:
        clip = read_json_object(clip_path)
        raw.update(extract_clip_metrics(select_cell(clip, cell)))
        inputs["clip"] = str(clip_path)
    return {"raw": raw, "inputs": inputs}
