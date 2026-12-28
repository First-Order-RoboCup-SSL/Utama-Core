"""Runs `evaluate.py` with matches, fingerprints and the catalog stubbed (`rig`). A player's fingerprint is its
name plus a version number, so "editing" a strategy is bumping its version."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.evaluation import evaluate
from tools.evaluation.match import MatchResult
from utama_core.replay import match_results

CORE = ["a", "b", "d"]
RESERVE = ["r1", "r2", "r3"]


def candidate_wins(a, b, seed):
    """The candidate "c" wins 2-0 whatever its colour; every other match is 1-0 to config_a."""
    return (2, 0) if a == "c" else (0, 2) if b == "c" else (1, 0)


class Graph:
    def __init__(self, rig):
        self.rig = rig

    def base_fingerprint(self, entries):
        return "base"

    def strategy_fingerprint(self, name):
        if name.endswith(".strategy"):  # a frozen file: the code of the strategy it was built from, then
            base = Path(name).stem.split("@")[0]
            return f"{self.rig.frozen_version}-{base}"
        return f"{self.rig.version[name]}-{name}"  # version first: the tool keeps 16 characters


@pytest.fixture
def rig(tmp_path, monkeypatch):
    rig = type("Rig", (), {})()
    rig.played, rig.kwargs = [], []
    rig.version = {n: 0 for n in [*CORE, *RESERVE, "c"]}
    rig.stats = {}  # (a, b) -> stats of that match
    rig.on_play = None
    rig.frozen_version = 0  # a frozen file's code is its strategy at version 0
    rig.score = lambda a, b, seed: (1, 0)
    rig.crash = set()  # (a, b) pairs whose match raises

    def fake_run_match(a, b, run_dir=None, **kwargs):
        rig.played.append((a, b, kwargs["sim_noise"].seed))
        rig.kwargs.append(kwargs)
        if rig.on_play is not None:
            rig.on_play()
        if (a, b) in rig.crash:
            raise RuntimeError("rsim died")
        score_a, score_b = rig.score(a, b, kwargs["sim_noise"].seed)
        return MatchResult(
            config_a=a, config_b=b, score_a=score_a, score_b=score_b, stats=rig.stats.get((a, b), {"x": 1})
        )

    players = tmp_path / "players.json"
    players.write_text(json.dumps({"champion": "a", "core": CORE}))
    monkeypatch.setattr(evaluate, "run_match", fake_run_match)
    monkeypatch.setattr(evaluate, "REPLAY_BASE_PATH", tmp_path)
    monkeypatch.setattr(evaluate, "CodeGraph", lambda: Graph(rig))
    monkeypatch.setattr(evaluate, "_CONFIG_NAMES", [*CORE, *RESERVE, "c"])
    monkeypatch.setattr(evaluate, "WORKERS", 1)  # in this process, so the stubs apply
    monkeypatch.setattr(evaluate, "at_ref", lambda name, ref: name)  # the reference: the core's own "a"
    monkeypatch.setattr(evaluate, "latest_release", lambda: "v0")

    def run(*argv):
        rig.played.clear()
        rig.kwargs.clear()
        evaluate.main(["--players", str(players), *argv])
        (run_dir,) = sorted(tmp_path.glob("eval_*"))[-1:]
        return run_dir

    rig.run = run
    rig.store = match_results.open_store(tmp_path)
    return rig
