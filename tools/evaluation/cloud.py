"""cloud.py — one candidate's evaluation with its matches split over many machines.

Run by .github/workflows/cloud-evaluate.yml; `evaluate.py` is the tool for one machine.

    play     one machine's share of a stage's matches (the screen's 6 rounds, or the confirm stage's 6)
    survives does the candidate survive the screen? Prints `true` or `false`
    verdict  put every machine's results in this machine's store and run `evaluate.py` on them

The verdict is `evaluate.py`'s own. It asks for the matches one round at a time and stops at the round
that decides, so playing a whole stage at once only means that some matches turn out not to be needed.

A match's id names the machine it was played on (its CPU and compiled files, `replay/fingerprint.py`),
because another CPU plays a slightly different game. Here every machine counts as one: `collect` gives
each result the id it would have on this machine. To keep comparisons fair all the same, the candidate's
and the reference's match against an opponent under one seed always play on the same machine (`share`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.evaluation import (  # noqa: E402  (first: it sets one thread per match process)
    evaluate,
)
from tools.evaluation.match import _short_name  # noqa: E402
from utama_core.analysis import ratings  # noqa: E402
from utama_core.replay import match_results  # noqa: E402
from utama_core.replay.fingerprint import environment_pin  # noqa: E402

STAGES = ("screen", "confirm")
Fixture = tuple[str, str, int]


def line_up(argv: list[str]) -> evaluate.Lineup:
    lineup = evaluate.line_up(evaluate.build_parser().parse_args(argv))
    if len(lineup.candidates) != 1:
        raise SystemExit(f"One candidate whose code is not already another player's, please: {argv}")
    return lineup


def stage_fixtures(lineup: evaluate.Lineup, stage: str) -> list[Fixture]:
    """Every match `evaluate.py` could ask for in a stage."""
    first = 1 if stage == "screen" else ratings.ROUNDS + 1
    return [f for k in range(first, first + ratings.ROUNDS) for f in lineup.fixtures(k, lineup.candidates)]


def share(fixtures: list[Fixture], lineup: evaluate.Lineup, machine: int, machines: int) -> list[Fixture]:
    """The matches machine number `machine` (from 0) of `machines` plays. Every machine works out the same
    split; all matches against one opponent under one seed stay together, as the verdict compares them."""
    groups: dict[tuple, list[Fixture]] = {}
    for a, b, seed in fixtures:
        others = {a, b} - {*lineup.candidates, lineup.reference}
        if len(others) == 2:  # today's champion, compared too, against an opponent
            others -= {lineup.today}
        key = (seed, *others) if len(others) == 1 else (seed, a, b)
        groups.setdefault(key, []).append((a, b, seed))
    shares: list[list[Fixture]] = [[] for _ in range(machines)]
    for group in sorted(groups.values(), key=len, reverse=True):
        min(shares, key=len).extend(group)
    return shares[machine]


def play(lineup: evaluate.Lineup, fixtures: list[Fixture], out: Path, workers: int) -> None:
    """Play `fixtures` into `out`: records/ (what `collect` reads) and scores.md (for the run's page on
    GitHub); replays go to the replay folder. A match that crashes is reported and left out: `verdict` plays what is missing.
    """
    store = match_results.MatchResults(out / "records")
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    source = os.environ.get("GITHUB_RUN_ID", "cloud")
    todo, scores = [], []
    for a, b, seed in fixtures:
        run_dir = Path(evaluate.REPLAY_BASE_PATH) / "cloud" / f"seed_{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        todo.append((a, b, dict(source=source, run_dir=run_dir, **lineup.match_kwargs(a, b, seed))))

    def done(a: str, b: str, seed: int, result) -> None:
        name = f"{evaluate.tag(a, b)} seed {seed}"
        try:
            rec = result()
        except Exception as err:  # noqa: BLE001 -- one bad match must not lose the others
            print(f"::warning title=Match crashed::{name}: {err!r}", flush=True)
            scores.append(f"| {name} | crashed |")
            return
        store.put(rec)
        scores.append(f"| {name} | {rec['score_a']} - {rec['score_b']} |")
        print(f"{name}: {rec['score_a']} - {rec['score_b']} ({time.monotonic() - start:.0f} s)", flush=True)

    if workers == 1:  # in this process (tests)
        for a, b, kw in todo:
            done(a, b, kw["seed"], lambda a=a, b=b, kw=kw: evaluate.play_and_record(a, b, **kw))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(evaluate.play_and_record, a, b, **kw): (a, b, kw["seed"]) for a, b, kw in todo}
            for future in as_completed(futures):
                done(*futures[future], future.result)
    (out / "scores.md").write_text("\n".join(["| Match | Score |", "|---|---|", *sorted(scores)]) + "\n")
    machine = {
        "cpu": environment_pin()["cpu"],
        "seconds": round(time.monotonic() - start),
        "commit": os.environ.get("GITHUB_SHA"),
    }
    (out / "machine.json").write_text(json.dumps(machine))


def collect(lineup: evaluate.Lineup, results: Path) -> int:
    """Store every machine's records under this machine's ids. The players' names say who is who: every
    machine must have run this machine's commit, or this stops. Returns how many there were."""
    store = match_results.open_store(evaluate.REPLAY_BASE_PATH)
    paths = sorted(results.rglob("records/*/*.json"))
    if not paths:
        raise SystemExit(f"No match results in {results}: did every machine fail?")
    mine = os.environ.get("GITHUB_SHA")
    commits = {json.loads(p.read_text())["commit"] for p in results.rglob("machine.json")}
    if commits != {mine}:
        raise SystemExit(f"These results are from other code: played at {commits}, this machine is at {mine}")
    for path in paths:
        rec = json.loads(path.read_text())
        a_fp, b_fp = lineup.fps[rec["a"]], lineup.fps[rec["b"]]
        fixture = match_results.fixture_id(lineup.env, a_fp, b_fp, rec["seed"])
        store.put({**rec, "env": lineup.env, "a_fp": a_fp, "b_fp": b_fp, "fixture": fixture})
    return len(paths)


def survives_screen(lineup: evaluate.Lineup) -> bool:
    """`evaluate.py`'s decision after each round of the stored screen, up to the first that settles it."""
    ledger = match_results.open_store(evaluate.REPLAY_BASE_PATH).load(lineup.env, fps=lineup.fps)
    decisions = (lineup.judge(ledger, lineup.candidates[0], k)[1] for k in range(1, ratings.ROUNDS + 1))
    return next(d for d in decisions if d is not None) == "confirm"


def summary_markdown(report: dict, results: Path) -> str:
    """The run's page on GitHub: the verdict, the per-opponent table, and the machines."""
    ((candidate, r),) = report["candidates"].items()
    test = r[r["decided_in"]]
    name, reference = _short_name(candidate), _short_name(report["reference"])
    meaning = {
        "better": f"it beats `{reference}`",
        "dropped": f"not promising against `{reference}`",
        "undecided": f"not clearly better than `{reference}`: treat it as not better",
    }[r["verdict"]]
    lines = [
        f"## {name}: {r['verdict'].upper()}",
        "",
        f"{meaning[0].upper()}{meaning[1:]}. Decided in the {r['decided_in']} after {r['rounds']} round(s): "
        f"{evaluate.describe_test(ratings.PairedTest(**test))}.",
        "",
        f"| Goal difference against | {name} | {reference} | Matches each |",
        "|---|---|---|---|",
    ]
    for opponent, row in r["per_opponent"].items():
        label = opponent if opponent == "head-to-head" else _short_name(opponent)
        lines.append(f"| {label} | {row['candidate']:+d} | {row['champion']:+d} | {row['matches']} |")
    machines = [json.loads(p.read_text()) for p in sorted(results.rglob("machine.json"))]
    cpus = ", ".join(f"{n} x {cpu}" for cpu, n in Counter(m["cpu"] for m in machines).most_common())
    slowest = max((m["seconds"] for m in machines), default=0)
    lines += ["", f"Machines: {cpus}. The slowest played for {slowest / 60:.1f} min."]
    if report["failed"]:
        lines += ["", f"**{len(report['failed'])} match(es) crashed** and are missing from the verdict."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("play", "survives", "verdict"):
        sub = commands.add_parser(command)
        sub.add_argument("candidate")
        sub.add_argument("--players", help=argparse.SUPPRESS)  # tests: another players.json
        if command == "play":
            sub.add_argument("--stage", choices=STAGES, required=True)
            sub.add_argument("--machine", type=int, required=True, help="this machine's number, from 0")
            sub.add_argument("--machines", type=int, required=True)
            sub.add_argument("--workers", type=int, default=os.cpu_count(), help="matches at once")
            sub.add_argument("--out", type=Path, required=True)
        else:
            sub.add_argument("--results", type=Path, required=True, help="folder with every machine's --out")
    args = parser.parse_args(argv)
    evaluate_argv = [args.candidate, "--verdict-only", *(["--players", args.players] if args.players else [])]
    lineup = line_up(evaluate_argv)

    if args.command == "play":
        fixtures = share(stage_fixtures(lineup, args.stage), lineup, args.machine, args.machines)
        print(f"{len(fixtures)} matches, {args.workers} at once", flush=True)
        play(lineup, fixtures, args.out, args.workers)
        return
    collect(lineup, args.results)
    if args.command == "survives":
        print(str(survives_screen(lineup)).lower())
        return
    report = evaluate.main(evaluate_argv)
    (args.results / "summary.md").write_text(summary_markdown(json.loads(report.read_text()), args.results))


if __name__ == "__main__":
    main()
