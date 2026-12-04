from __future__ import annotations

import json

from typer.testing import CliRunner

from supertuner_engine.cli import app

runner = CliRunner()


def _fixtures(tmp_path):
    vbench = tmp_path / "stage2-results.json"
    clip = tmp_path / "clip_scores.json"
    vbench.write_text(
        json.dumps({"cells": [{"id": "M6", "vbench": {"aesthetic_quality": 0.63}}]}),
        encoding="utf-8",
    )
    clip.write_text(
        json.dumps({"results": [{"self_cosine": 0.3277, "best_is_self": True}]}),
        encoding="utf-8",
    )
    return vbench, clip


def test_video_reward_cli_json(tmp_path):
    vbench, clip = _fixtures(tmp_path)
    result = runner.invoke(app, ["video-reward", "--vbench", str(vbench), "--clip", str(clip), "--cell", "M6", "--json"])
    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["status"] == "ok"
    assert payload["cell"] == "M6"
    assert payload["raw"]["vbench.aesthetic_quality"] == 0.63
    assert -3.0 <= payload["total"] <= 3.0


def test_video_reward_cli_writes_report(tmp_path):
    vbench, clip = _fixtures(tmp_path)
    out = tmp_path / "report.json"
    result = runner.invoke(app, [
        "video-reward",
        "--vbench", str(vbench),
        "--clip", str(clip),
        "--cell", "M6",
        "--out", str(out),
    ])
    assert result.exit_code == 0, result.stdout
    assert out.exists()
    assert json.loads(out.read_text(encoding="utf-8"))["version"] == 2


def test_video_reward_cli_events(tmp_path):
    vbench, clip = _fixtures(tmp_path)
    result = runner.invoke(app, [
        "video-reward",
        "--vbench", str(vbench),
        "--clip", str(clip),
        "--cell", "M6",
        "--events-stdout",
        "--run-id", "reward-test",
    ])
    assert result.exit_code == 0, result.stdout
    events = []
    for line in result.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    assert any(e.get("type") == "eval_report" for e in events)


def test_video_reward_cli_bad_weights(tmp_path):
    vbench, clip = _fixtures(tmp_path)
    result = runner.invoke(app, [
        "video-reward",
        "--vbench", str(vbench),
        "--clip", str(clip),
        "--weights", "[]",
    ])
    assert result.exit_code == 2, result.stdout
    assert "weights must be a JSON object" in result.stdout