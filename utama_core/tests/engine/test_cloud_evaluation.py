"""`cloud.py`: an evaluation split over machines gives `evaluate.py`'s own verdict. Matches, fingerprints
and the catalog are stubbed by `_evaluate_rig.py`."""

from __future__ import annotations

import json
import zlib

import pytest

from tools.evaluation import cloud, evaluate
from utama_core.analysis import ratings
from utama_core.tests.engine import _evaluate_rig
from utama_core.tests.engine._evaluate_rig import candidate_wins

rig = _evaluate_rig.rig

MACHINES = 4


def noisy(a, b, seed):
    """A fixed but irregular score per match, a little in the candidate's favour."""
    luck = zlib.crc32(f"{a}{b}{seed}".encode())
    return luck % 4 + (a == "c"), luck // 7 % 4 + (b == "c")


@pytest.fixture
def cloud_run(rig, tmp_path, monkeypatch):
    """Play an evaluation of "c" as the workflow does. Every machine has its own fingerprints, as another
    CPU has, and its own replay folder."""
    base = {"machine": "verdict"}
    monkeypatch.setattr(_evaluate_rig.Graph, "base_fingerprint", lambda self, entries: base["machine"])
    results = tmp_path / "results"

    def on(machine, *argv):
        base["machine"] = machine
        home = tmp_path / machine
        home.mkdir(exist_ok=True)
        monkeypatch.setattr(evaluate, "REPLAY_BASE_PATH", home)
        rig.played.clear()
        cloud.main([argv[0], "c", "--players", str(tmp_path / "players.json"), *argv[1:]])
        return list(rig.played)

    def play(stage):
        played = []
        for i in range(MACHINES):
            out = ["--out", str(results / f"{stage}-{i}"), "--workers", "1"]
            played += on(
                f"{stage}-{i}", "play", "--stage", stage, "--machine", str(i), "--machines", str(MACHINES), *out
            )
        return played

    def verdict():
        replayed = on("verdict", "verdict", "--results", str(results))
        (report,) = (tmp_path / "verdict").glob("eval_*/report.json")
        return json.loads(report.read_text()), replayed, (results / "summary.md").read_text()

    def survives(capsys):
        capsys.readouterr()
        on("gate", "survives", "--results", str(results))
        return capsys.readouterr().out.strip()

    return type(
        "CloudRun", (), dict(play=staticmethod(play), verdict=staticmethod(verdict), survives=staticmethod(survives))
    )


@pytest.mark.parametrize("score", [candidate_wins, noisy, lambda a, b, seed: (1, 0)])
def test_the_verdict_is_evaluates_own_and_no_match_plays_twice(rig, cloud_run, tmp_path, monkeypatch, capsys, score):
    rig.score = score
    monkeypatch.setattr(evaluate, "REPLAY_BASE_PATH", tmp_path)
    local = json.loads((rig.run("c", "--verdict-only") / "report.json").read_text())

    cloud_run.play("screen")
    survived = cloud_run.survives(capsys)
    assert survived == str(local["candidates"]["c"]["decided_in"] == "confirm").lower()
    if survived == "true":
        cloud_run.play("confirm")
    report, replayed, summary = cloud_run.verdict()

    assert replayed == []
    assert report["candidates"] == local["candidates"]
    assert report["rounds"] == local["rounds"]
    assert f"## c: {local['candidates']['c']['verdict'].upper()}" in summary


def test_the_machines_together_play_a_stage_once_and_keep_each_pair_together(rig, cloud_run, tmp_path):
    lineup = cloud.line_up(["c", "--verdict-only", "--players", str(tmp_path / "players.json")])
    fixtures = cloud.stage_fixtures(lineup, "screen")
    shares = [cloud.share(fixtures, lineup, i, MACHINES) for i in range(MACHINES)]

    assert sorted(sum(shares, [])) == sorted(fixtures) and len(set(fixtures)) == len(fixtures)
    assert max(map(len, shares)) - min(map(len, shares)) <= 1
    machine = {(frozenset((a, b)), seed): i for i, matches in enumerate(shares) for a, b, seed in matches}
    for seed in range(1, ratings.ROUNDS + 1):
        for opponent in ("b", "d"):  # "a" is the reference
            assert machine[frozenset(("c", opponent)), seed] == machine[frozenset(("a", opponent)), seed]


def test_the_confirm_stage_is_the_fresh_seeds(rig, cloud_run, tmp_path):
    lineup = cloud.line_up(["c", "--verdict-only", "--players", str(tmp_path / "players.json")])
    seeds = {seed for *_, seed in cloud.stage_fixtures(lineup, "confirm")}
    assert seeds == set(range(evaluate.CONFIRM_SEED, evaluate.CONFIRM_SEED + ratings.ROUNDS))


def test_a_match_that_crashed_on_its_machine_is_played_by_the_verdict(rig, cloud_run):
    rig.crash = {("c", "d")}
    cloud_run.play("screen")
    rig.crash = set()
    report, replayed, _ = cloud_run.verdict()
    assert replayed and {(a, b) for a, b, _ in replayed} == {("c", "d")}
    assert report["failed"] == []


def test_no_results_at_all_is_an_error_not_a_verdict(cloud_run):
    with pytest.raises(SystemExit, match="No match results"):
        cloud_run.verdict()


def test_a_candidate_that_is_the_reference_is_refused(rig, tmp_path):
    with pytest.raises(SystemExit, match="One candidate"):
        cloud.line_up(["a", "--players", str(tmp_path / "players.json")])


def test_results_from_another_commit_are_refused(cloud_run, monkeypatch):
    monkeypatch.setenv("GITHUB_SHA", "old")
    cloud_run.play("screen")
    monkeypatch.setenv("GITHUB_SHA", "new")
    with pytest.raises(SystemExit, match="other code"):
        cloud_run.verdict()
