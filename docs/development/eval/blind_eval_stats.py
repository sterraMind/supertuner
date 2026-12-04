#!/usr/bin/env python3
"""Aggregate stage-2 H3 blind-eval scores and report statistics.

CPU only; pure stdlib. Reads round1/round2/round3 scores.csv plus blind_map.json
and (optionally) per-cell clip_scores.json for the R2 vs CLIP consistency check.
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict


CELL_DATA = {"M1": 3, "M2": 9, "M3": 30, "M4": 3, "M5": 9, "M6": 30,
             "F1": 30, "F2": 30, "F3": 30}


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def load_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def prompt_category(pid):
    parts = str(pid).split("_")
    if len(parts) > 1 and parts[-1].isdigit():
        return "_".join(parts[:-1])
    return str(pid)


# ---------- Krippendorff alpha ----------
def _dist(a, b, level):
    if level == "nominal":
        return 0.0 if a == b else 1.0
    if level == "ordinal":
        return abs(a - b)
    return (a - b) ** 2


def krippendorff_alpha(items, level):
    """items: [(unit_key, [rating,...])] pooled across raters."""
    valid = [r for _, r in items if len([v for v in r if v is not None]) >= 2]
    n_units = len(valid)
    total_obs = sum(len([v for v in r if v is not None]) for _, r in items)
    if n_units < 2:
        return None, len(items), total_obs
    do_sum = 0.0
    de_pairs = 0
    de_sum = 0.0
    for ratings in valid:
        vals = [v for v in ratings if v is not None]
        m = len(vals)
        s = 0.0
        for i in range(m):
            for j in range(i + 1, m):
                d = _dist(vals[i], vals[j], level)
                s += d
                de_sum += d
                de_pairs += 1
        do_sum += s / (m * (m - 1))
    if do_sum == 0:
        return 1.0, n_units, total_obs
    if de_pairs == 0:
        return None, n_units, total_obs
    D_o = do_sum / n_units
    D_e = de_sum / de_pairs
    alpha = 1 - (D_o / D_e) if D_e else None
    return alpha, n_units, total_obs


# ---------- Round 1: adherence A/B ----------
def r1_stats(rows, r1map):
    per_cell = defaultdict(lambda: {"lora_win": 0, "base_win": 0, "tie": 0, "invalid": 0})
    per_cat = defaultdict(lambda: {"lora_win": 0, "base_win": 0, "tie": 0})
    outcome = defaultdict(dict)
    for row in rows:
        pid = (row.get("pair_id") or "").strip()
        choice = (row.get("choice") or "").strip().lower()
        reviewer = (row.get("reviewer") or "").strip() or "reviewer"
        if pid not in r1map:
            continue
        meta = r1map[pid]
        cell = meta.get("cell", "?")
        a_is_lora = str(meta.get("A", "")).endswith("_lora")
        b_is_lora = str(meta.get("B", "")).endswith("_lora")
        if choice in ("a", "b"):
            lora_side = ("a" if a_is_lora else "b") if a_is_lora or b_is_lora else None
            result = "lora_win" if (lora_side and choice == lora_side) else "base_win"
        elif choice == "tie":
            result = "tie"
        else:
            result = "invalid"
        per_cell[cell][result] += 1
        if result != "invalid":
            per_cat[prompt_category(meta.get("prompt_id", ""))][result] += 1
            outcome[pid][reviewer] = result
    out = {}
    for cell, c in per_cell.items():
        valid = c["lora_win"] + c["base_win"] + c["tie"]
        out[cell] = {"win_rate": (c["lora_win"] / valid) if valid else None, **c}
    items = [(pid, list(v.values())) for pid, v in outcome.items()]
    alpha, nu, nt = krippendorff_alpha(items, "nominal")
    out["_alpha_nominal"] = {"alpha": alpha, "units": nu, "raters": nt}
    cats = {}
    for cat, c in per_cat.items():
        valid = c["lora_win"] + c["base_win"] + c["tie"]
        cats[cat] = {"win_rate": (c["lora_win"] / valid) if valid else None, **c}
    out["by_category"] = cats
    return out


# ---------- Round 2: quality ranking ----------
def r2_stats(rows, r2map):
    per_cell = defaultdict(lambda: {"quality": [], "motion": [], "adherence": []})
    per_item = defaultdict(dict)
    for row in rows:
        pid = (row.get("prompt_id") or "").strip()
        anon = (row.get("anon_id") or "").strip()
        reviewer = (row.get("reviewer") or "").strip() or "reviewer"
        if pid not in r2map:
            continue
        cell = (r2map[pid].get("slots") or {}).get(anon)
        if not cell:
            continue
        for dim in ("quality", "motion", "adherence"):
            v = _num(row.get(dim))
            if v is None:
                continue
            per_cell[cell][dim].append(v)
            per_item[(cell, pid, dim)][reviewer] = v
    out = {}
    for cell, d in per_cell.items():
        means = {k: (sum(v) / len(v) if v else None) for k, v in d.items()}
        total = None
        if all(means[k] is not None for k in means):
            total = means["quality"] + means["motion"] + means["adherence"]
        out[cell] = {**means, "total": total, "n_prompts": len(d["quality"])}
    ranked = sorted([c for c in out if out[c]["total"] is not None],
                    key=lambda c: out[c]["total"], reverse=True)
    out["_ranking"] = ranked
    alphas = {}
    for dim in ("quality", "motion", "adherence"):
        items = [(k, list(v.values())) for k, v in per_item.items() if k[2] == dim]
        a, nu, nt = krippendorff_alpha(items, "interval")
        alphas[dim] = {"alpha": a, "units": nu, "raters": nt}
    out["_alpha_interval"] = alphas
    return out


# ---------- Round 3: sunset recall ----------
def r3_stats(rows, r3map):
    per_cell = defaultdict(list)
    by_item = defaultdict(dict)
    for row in rows:
        pid = (row.get("prompt_id") or "").strip()
        anon = (row.get("anon_id") or "").strip()
        if pid not in r3map:
            continue
        cell = (r3map[pid].get("slots") or {}).get(anon)
        v = _num(row.get("sunset_present"))
        if cell is None or v is None:
            continue
        per_cell[cell].append(v)
        reviewer = (row.get("reviewer") or "").strip() or "reviewer"
        by_item[(cell, pid)][reviewer] = v
    out = {}
    for cell, vals in per_cell.items():
        out[cell] = {"recall": sum(vals) / len(vals), "n": len(vals)}
    high = [c for c in out if CELL_DATA.get(c, 0) >= 30]
    low = [c for c in out if CELL_DATA.get(c, 0) <= 3]
    h_mean = sum(out[c]["recall"] for c in high) / len(high) if high else None
    l_mean = sum(out[c]["recall"] for c in low) / len(low) if low else None
    out["_high_vs_low"] = {
        "high_cells": high, "low_cells": low,
        "high_mean": h_mean, "low_mean": l_mean,
        "overtraining_risk": bool(h_mean is not None and l_mean is not None and h_mean < l_mean),
    }
    items = [(k, list(v.values())) for k, v in by_item.items()]
    alpha, nu, nt = krippendorff_alpha(items, "nominal")
    out["_alpha_nominal"] = {"alpha": alpha, "units": nu, "raters": nt}
    return out


def spearman(rank_a, rank_b):
    if len(rank_a) != len(rank_b) or len(rank_a) < 2:
        return None
    pos = {k: i for i, k in enumerate(rank_a)}
    pairs = [(pos[x], rank_b.index(x)) for x in rank_a if x in pos and x in rank_b]
    n = len(pairs)
    if n < 2:
        return None
    d2 = sum((a - b) ** 2 for a, b in pairs)
    return 1 - (6 * d2) / (n * (n * n - 1))


def clip_self_cosine(clip_dir, cells):
    out = {}
    if not clip_dir:
        return out
    for c in cells:
        p = os.path.join(clip_dir, c, "clip_scores.json")
        if not os.path.exists(p):
            continue
        try:
            data = json.load(open(p, encoding="utf-8"))
        except Exception:
            continue
        val = data.get("self_cosine_mean") or data.get("mean_self_cosine")
        if val is None:
            sc = [x.get("self_cosine") for x in data.get("clips", [])
                  if isinstance(x, dict) and x.get("self_cosine") is not None]
            if sc:
                val = sum(sc) / len(sc)
        if val is not None:
            out[c] = float(val)
    return out


def fmt(x, nd=4):
    if x is None:
        return "n/a"
    return "%.4f" % x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blind-dir", required=True)
    ap.add_argument("--clip-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    bd = args.blind_dir
    mp = os.path.join(bd, "blind_map.json")
    if not os.path.exists(mp):
        print("ERROR: no blind_map.json in " + bd, file=sys.stderr)
        return 2
    mapping = json.load(open(mp, encoding="utf-8"))
    rounds = mapping.get("rounds", {})
    r1map = (rounds.get("round1") or {}).get("map") or {}
    r2map = (rounds.get("round2") or {}).get("map") or {}
    r3map = (rounds.get("round3") or {}).get("map") or {}
    r1 = r1_stats(load_csv(os.path.join(bd, "round1", "scores.csv")), r1map)
    r2 = r2_stats(load_csv(os.path.join(bd, "round2", "scores.csv")), r2map)
    r3 = r3_stats(load_csv(os.path.join(bd, "round3", "scores.csv")), r3map)
    cells = set()
    for m in r1map.values():
        if m.get("cell"):
            cells.add(m["cell"])
    for sl in r2map.values():
        for s in (sl.get("slots") or {}).values():
            cells.add(s)
    for sl in r3map.values():
        for s in (sl.get("slots") or {}).values():
            cells.add(s)
    cells = sorted(cells)
    clip = clip_self_cosine(args.clip_dir, cells) if args.clip_dir else {}
    consistency = None
    if clip and r2.get("_ranking"):
        common = [c for c in r2["_ranking"] if c in clip]
        clip_rank = sorted([c for c in clip], key=lambda c: clip[c], reverse=True)
        if len(common) >= 2:
            r2r = [c for c in r2["_ranking"] if c in common]
            clipr = [c for c in clip_rank if c in common]
            consistency = spearman(r2r, clipr)
    report = {"r1": r1, "r2": r2, "r3": r3, "clip_self_cosine": clip,
              "r2_clip_spearman": consistency, "cells": cells}
    if args.json:
        json.dump(report, open(args.json, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    md = []
    md.append("# 盲评统计汇总")
    md.append("")
    md.append("## 轮1 遵循度 A/B（LoRA 胜出率）")
    md.append("")
    md.append("| 格 | LoRA胜 | base胜 | 平 | 无效 | 胜出率 |")
    md.append("|---|---|---|---|---|---|")
    for cell in sorted([c for c in r1 if c not in ("_alpha_nominal", "by_category")]):
        v = r1[cell]
        md.append("| %s | %d | %d | %d | %d | %s |" % (cell, v["lora_win"], v["base_win"], v["tie"], v["invalid"], fmt(v["win_rate"])))
    a = r1.get("_alpha_nominal", {})
    md.append("")
    md.append("Krippendorff alpha（nominal，跨评审）：%s（n=%s 个对，%s 个评审）" % (
        a.get("alpha") if a.get("alpha") is not None else "n/a", a.get("units"), a.get("raters")))
    md.append("")
    md.append("## 轮2 质量排序")
    md.append("")
    md.append("| 格 | 画质 | 运动 | 遵循 | 总分 | prompt数 |")
    md.append("|---|---|---|---|---|---|")
    for cell in r2.get("_ranking", []):
        v = r2[cell]
        md.append("| %s | %s | %s | %s | %s | %d |" % (
            cell, fmt(v["quality"]), fmt(v["motion"]), fmt(v["adherence"]), fmt(v["total"]), v["n_prompts"]))
    if clip:
        md.append("")
        md.append("CLIP self_cosine（对照）：" + ", ".join("%s=%.4f" % (c, clip[c]) for c in sorted(clip, key=clip.get, reverse=True)))
    if consistency is not None:
        md.append("R2 总分排序与 CLIP self_cosine 排序的 Spearman rho = %.4f" % consistency)
    al = r2.get("_alpha_interval", {})
    md.append("")
    md.append("Krippendorff alpha（interval，跨评审）：" + ", ".join(
        "%s=%s" % (k, (v.get("alpha") if v.get("alpha") is not None else "n/a")) for k, v in al.items()))
    md.append("")
    md.append("## 轮3 概念召回（域内 sunset）")
    md.append("")
    md.append("| 格 | 召回率 | prompt数 |")
    md.append("|---|---|---|")
    for cell in sorted([c for c in r3 if c not in ("_high_vs_low", "_alpha_nominal")]):
        v = r3[cell]
        md.append("| %s | %.3f | %d |" % (cell, v["recall"], v["n"]))
    hv = r3.get("_high_vs_low", {})
    if hv.get("high_mean") is not None and hv.get("low_mean") is not None:
        risk = "有" if hv.get("overtraining_risk") else "无"
        md.append("")
        md.append("高数据格均值 %.3f vs 低数据格均值 %.3f，过训风险：%s" % (
            hv["high_mean"], hv["low_mean"], risk))
    else:
        # 定稿轮四格 M6/F1/F2/F3 在 CELL_DATA 里都是 30 段，没有低数据格；
        # low_mean 为 None，用 %.3f 格式化会抛 TypeError。这里明确跳过对照。
        md.append("")
        md.append("高低数据格过训对照不适用：high_mean=%s low_mean=%s（定稿轮四格均为 30 段）" % (
            hv.get("high_mean"), hv.get("low_mean")))
    a3 = r3.get("_alpha_nominal", {})
    md.append("Krippendorff alpha（nominal）：%s（n=%s）" % (
        a3.get("alpha") if a3.get("alpha") is not None else "n/a", a3.get("units")))
    if args.out:
        open(args.out, "w", encoding="utf-8").write("\n".join(md) + "\n")
        print("WROTE", args.out)
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())