from __future__ import annotations

import json

import pytest

from supertuner_engine.backends.video_reward import (
    VideoRewardInputError,
    build_video_reward_report,
    collect_reward_inputs,
    compute_group_advantages,
    compute_video_reward,
    extract_clip_metrics,
    extract_vbench_metrics,
    parse_weights,
    read_json_object,
    select_cell,
    write_video_reward_report,
    z_score,
)


def test_extractors_read_real_shapes():
    clip = {"results": [{"self_cosine": 0.30, "best_is_self": True}, {"self_cosine": 0.34, "best_is_self": False}]}
    cm = extract_clip_metrics(clip)
    assert cm["clip.self_cosine"] == pytest.approx(0.32)
    assert cm["clip.best_is_self_rate"] == pytest.approx(0.5)
    vm = extract_vbench_metrics(
        {"vbench": {"imaging_quality": 67.0, "motion_smoothness": {"status": "failed"}}}
    )
    assert vm == {"vbench.imaging_quality": 67.0}


def test_select_cell_from_list_and_map():
    row = select_cell({"cells": [{"id": "M6", "vbench": {"aesthetic_quality": 0.6}}]}, "M6")
    assert row["vbench"]["aesthetic_quality"] == 0.6
    row = select_cell({"cells": {"M6": {"vbench": {"aesthetic_quality": 0.7}}}}, "M6")
    assert row["vbench"]["aesthetic_quality"] == 0.7
    with pytest.raises(VideoRewardInputError):
        select_cell({"cells": {}}, "M6")


def test_z_score_uses_frozen_stats_and_clamps():
    assert z_score("clip.self_cosine", 0.3277) == pytest.approx(0.0)
    assert z_score("clip.self_cosine", 0.40) > 0
    assert z_score("clip.self_cosine", 0.0) == -3.0


def test_compute_video_reward_matches_research_formula():
    vm = extract_vbench_metrics({
        "vbench": {
            "subject_consistency": 0.9681,
            "background_consistency": 0.9818,
            "motion_smoothness": 0.9836,
            "dynamic_degree": 0.9231,
            "aesthetic_quality": 0.6321,
            "imaging_quality": 67.0143,
        }
    })
    vm["clip.self_cosine"] = 0.3277
    result = compute_video_reward(raw=vm)
    assert result["status"] == "ok"
    assert result["components"]["z_clip"] == pytest.approx(0.0)
    assert result["components"]["mean_quality_z"] == pytest.approx(0.0)
    assert result["components"]["n_quality_dims"] == 5
    assert result["components"]["motion_constraint"] == 0.0
    assert result["total"] == pytest.approx(0.0)
    assert any("dynamic_degree is not added as a bonus" in n for n in result["notes"])


def test_motion_interval_only_penalises_out_of_range():
    raw = {"clip.self_cosine": 0.3277, "vbench.dynamic_degree": 0.95}
    inside = compute_video_reward(raw=raw, motion_target=0.9, motion_band=0.1)
    outside = compute_video_reward(raw=raw, motion_target=0.7, motion_band=0.1)
    assert inside["components"]["motion_constraint"] == 0.0
    assert outside["components"]["motion_constraint"] == pytest.approx(-0.15)


def test_group_advantages():
    advantages = compute_group_advantages([1.0, 2.0, 3.0])
    assert advantages[0] < 0 < advantages[-1]
    assert compute_group_advantages([2.0, 2.0]) == [0.0, 0.0]


def test_compute_video_reward_insufficient_data():
    result = compute_video_reward(raw={"vbench.subject_consistency": 0.96})
    assert result["status"] == "insufficient_data"
    assert result["total"] is None


def test_parse_weights_validates_json():
    assert parse_weights(None) is None
    assert parse_weights('{"alpha": 1.2}') == {"alpha": 1.2}
    with pytest.raises(VideoRewardInputError):
        parse_weights("[]")


def test_collect_inputs_and_write_report(tmp_path):
    vbench = tmp_path / "stage2-results.json"
    clip = tmp_path / "clip_scores.json"
    vbench.write_text(
        json.dumps({"cells": [{"id": "M6", "vbench": {"aesthetic_quality": 0.6321}}]}),
        encoding="utf-8",
    )
    clip.write_text(
        json.dumps({"results": [{"self_cosine": 0.3277, "best_is_self": True}]}),
        encoding="utf-8",
    )
    collected = collect_reward_inputs(vbench_path=vbench, clip_path=clip, cell="M6")
    assert collected["raw"]["vbench.aesthetic_quality"] == 0.6321
    assert collected["raw"]["clip.self_cosine"] == 0.3277
    report = build_video_reward_report(inputs=collected["inputs"], cell="M6", raw=collected["raw"])
    out = tmp_path / "reports" / "video_reward.json"
    write_video_reward_report(out, report)
    assert json.loads(out.read_text(encoding="utf-8")) == report


def test_read_json_object_rejects_scalar(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("42", encoding="utf-8")
    with pytest.raises(VideoRewardInputError):
        read_json_object(p)
