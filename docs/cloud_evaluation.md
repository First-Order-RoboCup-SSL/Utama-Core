# Evaluating on GitHub's machines

`.github/workflows/cloud-evaluate.yml` evaluates one candidate as `evaluate.py` does
([strategy.md](strategy.md#evaluating-a-strategy)), but plays all
matches of a stage at once, split over many machines. The verdict and the per-opponent table are on the
run's page in the repo's Actions tab, the report and the replays under its artifacts. All of it is
public, like the repo.

- **Same rule, same verdict.** The last job runs `evaluate.py` itself, on the results of all machines.
  A stage that is decided early has played matches it did not need.
- **Different CPUs.** GitHub's machines are not all alike, and a match plays out slightly differently on
  another CPU. The candidate's and the reference's match against an opponent under one seed always play
  on the same machine, so a diff never mixes two CPUs; still, a rerun can give another result.
  Don't compare its scores with those from your laptop.
- **No health check.** Matches between two opponents are skipped (`evaluate.py --verdict-only`): no verdict
  uses them. For the health check run `pixi run evaluate` without a name.
- Every run plays every match it needs: results are not kept between runs.
