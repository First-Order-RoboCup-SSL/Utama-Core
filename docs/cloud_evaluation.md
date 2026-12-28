# Evaluating on GitHub's machines

`.github/workflows/cloud-evaluate.yml` evaluates one candidate as `evaluate.py` does
([strategy.md](strategy.md#evaluating-a-strategy)), but plays all
matches of a stage at once, split over many machines. The verdict and the per-opponent table are on the
run's page in the repo's Actions tab, the report and the replays under its artifacts. All of it is
public, like the repo.

## Run one

1. Have the strategy on a branch, as `utama_core/strategy/<name>.py`: push it, or on GitHub's website
   *Add file > Upload files* into that folder, onto a new branch. A branch made before this workflow existed
   needs `main` merged in.
2. *Actions > Cloud evaluation > Run workflow*: choose the branch, type `<name>`. You need write access to the repo.
3. About 15 minutes later the verdict is at the bottom of the run's page; twice that for a candidate that
   survives the screen.

The machines are shared by the whole organisation: a second evaluation at the same time mostly waits.

## What to know

- **Same rule, same verdict.** The last job runs `evaluate.py` itself, on the results of all machines.
  A stage that is decided early has played matches it did not need.
- **Different CPUs.** GitHub's machines are not all alike, and a match plays out slightly differently on
  another CPU. The candidate's and the reference's match against an opponent under one seed always play
  on the same machine, so a diff never mixes two CPUs; still, a rerun can give another result.
  Don't compare its scores with those from your laptop.
- **No health check.** Matches between two opponents are skipped (`evaluate.py --verdict-only`): no verdict
  uses them. For the health check run `pixi run evaluate` without a name.
- Every run plays every match it needs: results are not kept between runs.

## TODO

- **More useful display at the end of a run**, and progress in one place while it plays. Today each machine
  shows its scores in its own log, and on the run's page only when it has finished.
- **More opponents or rounds.** Moving from one laptop to many machines means we can play more matches:
  `--all`, or a larger core.
- **Our own server (AWS or another VM)** with a web page: sign in, upload a strategy, see the queue, the
  estimated time and past evaluations. More evaluations could run at once: on GitHub's free plan the whole
  organisation shares 20 jobs, and one evaluation takes 14, so a second one mostly waits. It costs money and
  upkeep; reasons to do it are matches too slow here, regular waiting for free machines, verdicts that
  change with the CPU, or the repo going private.
- **To confirm: how necessary are health checks?** Evaluations here skip them. Should one always run, and
  should it be a CI step of its own (for example when shared code changes) instead of part of an evaluation?
