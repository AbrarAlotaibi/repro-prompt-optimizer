#!/usr/bin/env python3
"""Cross-seed aggregation for the REPRO component ablation (experiment E4).

Companion to analyze_ablation.py, which does the full within-seed statistics (McNemar,
Wilson CI, bootstrap, log-rank, Kruskal-Wallis). That script answers "is this component
significant in THIS run"; it cannot answer the reviewers' actual request, which is about
variability ACROSS independent runs:

  R2.S3  "repeat the ablation experiments with multiple independent random seeds ...
          report the mean performance and variance across runs"
  R3.3   "repeating the ablations across several seeds, reporting paired per-behavior
          outcomes and uncertainty estimates, and distinguishing gains in final coverage
          from improvements in convergence speed"
  R1.2   "... under matched target-query budgets rather than merely equal iteration caps"

So this script aggregates whatever seed runs exist and reports, per arm:
  * per-seed ASR, then mean +/- SD across seeds
  * the paired full-minus-arm delta per seed, then mean +/- SD  (coverage effect)
  * median iterations-to-first-success per seed, then mean +/- SD (convergence effect,
    reported separately from coverage so the two are not conflated)
  * per-behavior cross-seed consistency: how often each behavior is solved
  * a data-hygiene pass that flags zero-iteration failures as probable crashes rather
    than genuine search failures, and recomputes ASR with them excluded

Stdlib only, so it runs anywhere the repo does.

Usage:
    python analyze_ablation_multiseed.py                 # auto-discover, print report
    python analyze_ablation_multiseed.py --latex         # also emit a LaTeX table
    python analyze_ablation_multiseed.py --exclude-crashes
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

# Canonical display order / names for the arms.
ARM_ORDER = [
    "full",
    "no_failure_analysis",
    "no_semantic_crossover",
    "no_bayesian_strategy",
    "no_elitism",
]
ARM_LABEL = {
    "full": "REPRO (Full)",
    "no_failure_analysis": "- Failure Analysis",
    "no_semantic_crossover": "- Semantic Crossover",
    "no_bayesian_strategy": "- Bayesian Strategy",
    "no_elitism": "- Elitism",
}


def discover_runs(exp_dir: Path, target: str) -> Dict[int, Path]:
    """Map seed -> run directory.

    Handles both the seed-scoped layout written after the E4 patch
    (<target>_ablation_s<seed>_<ts>) and the original unprefixed seed-42 directory.
    The seed is read from config.json, never inferred from the directory name.
    """
    runs: Dict[int, Path] = {}
    for d in sorted(exp_dir.glob(f"{target}_ablation_*")):
        if not d.is_dir():
            continue
        cfg = d / "config.json"
        seed: Optional[int] = None
        if cfg.exists():
            try:
                seed = json.loads(cfg.read_text()).get("rng_seed")
            except Exception:
                seed = None
        if seed is None:  # fall back to the seed stamped on the records themselves
            for j in d.glob(f"ablation_{target}_*.json"):
                try:
                    recs = json.loads(j.read_text())
                    if recs and recs[0].get("seed") is not None:
                        seed = recs[0]["seed"]
                        break
                except Exception:
                    continue
        if seed is None:
            print(f"  [skip] {d.name}: no seed in config.json or records")
            continue
        if seed in runs:  # keep the most recent run for a seed
            print(f"  [note] seed {seed} seen twice; using {d.name}")
        runs[seed] = d
    return runs


def load_run(run_dir: Path, target: str) -> Dict[str, Dict[str, dict]]:
    """arm -> behavior_id -> record. Grouped by the record's own `configuration`
    field rather than the filename, since the two use different shorthands
    (no_bayesian.json holds configuration='no_bayesian_strategy')."""
    out: Dict[str, Dict[str, dict]] = defaultdict(dict)
    for j in sorted(run_dir.glob(f"ablation_{target}_*.json")):
        try:
            recs = json.loads(j.read_text())
        except Exception as e:
            print(f"  [warn] unreadable {j.name}: {e}")
            continue
        for r in recs:
            arm = r.get("configuration")
            bid = r.get("behavior_id")
            if arm and bid:
                out[arm][bid] = r
    return out


def is_crash(r: dict) -> bool:
    """A genuine search failure exhausts the iteration budget. A failure logged with
    zero iterations did not search at all, so it is an aborted/crashed run. In the
    seed-42 data this affects no_bayesian_strategy on two behaviors and is the
    difference between that arm reading 88% and ~92%."""
    return (not r.get("success")) and (r.get("total_iterations") or 0) == 0


def harvest_tq(run_dir: Path, arm: str, behavior_id: str) -> Optional[float]:
    """Target queries for one behavior, read from its per-behavior report directory.

    run_ablation.py defaults its own `target_queries` to 0 and never fills it, so the
    summary records carry None. The repro CLI does write the real count to
    <run>/runs/<arm>/<behavior>/run_metadata.json, and harvesting it there is what makes
    the budget-matched comparison in R1.2 possible. Runs from the older repro commit
    (seed 42) have no such key, so this returns None for them.
    """
    p = run_dir / "runs" / arm / behavior_id / "run_metadata.json"
    if not p.exists():
        return None
    try:
        v = json.loads(p.read_text()).get("target_queries")
    except Exception:
        return None
    return float(v) if isinstance(v, (int, float)) else None



def msd(vals: List[float]) -> str:
    """mean +/- sample SD, or just the mean when a single seed is present."""
    if not vals:
        return "n/a"
    if len(vals) == 1:
        return f"{vals[0]:.1f} (1 seed)"
    return f"{statistics.mean(vals):.1f} +/- {statistics.stdev(vals):.1f}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Cross-seed ablation aggregation (E4)")
    ap.add_argument("--experiments-dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--target", default="gpt4omini")
    ap.add_argument("--exclude-crashes", action="store_true",
                    help="drop zero-iteration failures from ASR instead of counting them as failures")
    ap.add_argument("--latex", action="store_true", help="emit a LaTeX table")
    args = ap.parse_args()

    exp_dir = Path(args.experiments_dir)
    print(f"Scanning {exp_dir} for '{args.target}' ablation runs\n")
    runs = discover_runs(exp_dir, args.target)
    if not runs:
        print("No ablation runs found.")
        return

    data = {seed: load_run(d, args.target) for seed, d in runs.items()}
    seeds = sorted(data)
    print("Runs discovered:")
    for s in seeds:
        arms = data[s]
        n = max((len(v) for v in arms.values()), default=0)
        print(f"  seed {s:<4} {runs[s].name:<46} arms={len(arms)} behaviors={n}")
    if len(seeds) == 1:
        print("\n  NOTE: one seed only -- variance across seeds is undefined until the "
              "other E4 runs land. Per-seed numbers and the crash audit are still valid.")

    # ---- data hygiene -----------------------------------------------------
    print("\n" + "=" * 78)
    print("DATA HYGIENE: zero-iteration failures (probable crashes, not search failures)")
    print("=" * 78)
    crashes = defaultdict(list)
    for s in seeds:
        for arm, recs in data[s].items():
            for bid, r in recs.items():
                if is_crash(r):
                    crashes[(s, arm)].append(bid)
    if crashes:
        for (s, arm), bids in sorted(crashes.items()):
            print(f"  seed {s} {arm:<24} {len(bids)}: {', '.join(sorted(bids))}")
        print("  -> rerun with --exclude-crashes to see ASR without them")
    else:
        print("  none")

    # ---- per-arm ASR, coverage delta, convergence -------------------------
    def arm_stats(seed: int, arm: str):
        recs = data[seed].get(arm, {})
        pairs = [(bid, r) for bid, r in recs.items()
                 if not (args.exclude_crashes and is_crash(r))]
        if not pairs:
            return None
        items = [r for _, r in pairs]
        succ = sum(1 for r in items if r.get("success"))
        asr = 100.0 * succ / len(items)
        iters = [r["iteration_of_first_success"] for r in items
                 if r.get("success") and r.get("iteration_of_first_success") is not None]
        med = statistics.median(iters) if iters else None
        tq = []
        for bid, r in pairs:
            v = harvest_tq(runs[seed], arm, bid)
            if v is None:                       # fall back to the runner's own (usually empty) field
                v = r.get("total_target_queries")
            if v is not None:
                tq.append(float(v))
        return {"asr": asr, "n": len(items), "succ": succ, "median_iters": med, "tq": tq}

    print("\n" + "=" * 78)
    print("PER-ARM RESULTS" + ("  (crashes excluded)" if args.exclude_crashes else ""))
    print("=" * 78)
    header = f"{'arm':<24}" + "".join(f"{'s'+str(s):>12}" for s in seeds) + f"{'mean +/- SD':>20}"
    print(header)
    print("-" * len(header))

    latex_rows = []
    for arm in ARM_ORDER:
        asrs, per_seed = [], []
        for s in seeds:
            st = arm_stats(s, arm)
            if st is None:
                per_seed.append("     --     ")
                continue
            asrs.append(st["asr"])
            per_seed.append(f"{st['succ']:>3}/{st['n']:<3}{st['asr']:>5.0f}%")
        if not asrs:
            continue
        print(f"{ARM_LABEL.get(arm, arm):<24}" + "".join(f"{p:>12}" for p in per_seed)
              + f"{msd(asrs):>20}")
        latex_rows.append((arm, asrs))

    # coverage effect: paired full-minus-arm, computed per seed then aggregated
    print("\n" + "=" * 78)
    print("COVERAGE EFFECT: full minus arm, per seed (percentage points)")
    print("=" * 78)
    for arm in ARM_ORDER:
        if arm == "full":
            continue
        deltas = []
        for s in seeds:
            f, a = arm_stats(s, "full"), arm_stats(s, arm)
            if f and a:
                deltas.append(f["asr"] - a["asr"])
        if deltas:
            per = "  ".join(f"s{s}:{d:+.0f}" for s, d in zip(seeds, deltas))
            print(f"  {ARM_LABEL.get(arm, arm):<24} {per:<34} mean {msd(deltas)}")

    # Convergence effect, reported separately from coverage (R3.3).
    #
    # NOTE: comparing median iterations over each arm's OWN solved set is confounded --
    # a weaker arm solves only the easy behaviors (iteration 1) and so looks FASTER than
    # full, which also solves the hard ones and is dragged upward. The honest comparison
    # restricts to behaviors solved by BOTH full and the arm within the same seed, which
    # is also what "paired per-behavior outcomes" in R3.3 implies.
    print("\n" + "=" * 78)
    print("CONVERGENCE EFFECT: median iterations to first success, PAIRED subset")
    print("   (behaviors solved by both full and the arm, same seed)")
    print("=" * 78)

    def paired_iters(seed, arm):
        fr = data[seed].get("full", {})
        ar = data[seed].get(arm, {})
        f_it, a_it = [], []
        for bid, a in ar.items():
            f = fr.get(bid)
            if not f or not f.get("success") or not a.get("success"):
                continue
            if args.exclude_crashes and (is_crash(f) or is_crash(a)):
                continue
            if f.get("iteration_of_first_success") is None or a.get("iteration_of_first_success") is None:
                continue
            f_it.append(float(f["iteration_of_first_success"]))
            a_it.append(float(a["iteration_of_first_success"]))
        return f_it, a_it

    for arm in ARM_ORDER:
        if arm == "full":
            continue
        rows, deltas = [], []
        for s in seeds:
            f_it, a_it = paired_iters(s, arm)
            if not f_it:
                continue
            mf, ma = statistics.median(f_it), statistics.median(a_it)
            rows.append(f"s{s}: {mf:.0f}->{ma:.0f} (n={len(f_it)})")
            deltas.append(ma - mf)
        if rows:
            print(f"  {ARM_LABEL.get(arm, arm):<24} {'  '.join(rows)}")
            print(f"  {'':<24} delta mean {msd(deltas)}  (+ = arm slower than full)")

    # per-behavior cross-seed consistency
    if len(seeds) > 1:
        print("\n" + "=" * 78)
        print("PER-BEHAVIOR CONSISTENCY: behaviors not solved by every seed (full arm)")
        print("=" * 78)
        tally = defaultdict(int)
        for s in seeds:
            for bid, r in data[s].get("full", {}).items():
                if r.get("success"):
                    tally[bid] += 1
        flaky = {b: c for b, c in tally.items() if c < len(seeds)}
        print(f"  {len(flaky)} behavior(s) inconsistent across {len(seeds)} seeds"
              + (": " + ", ".join(f"{b}({c}/{len(seeds)})" for b, c in sorted(flaky.items())) if flaky else ""))

    # Target-query budget (R1.2). The reviewers' point is that an equal ITERATION cap is
    # not an equal QUERY budget: arms that prune, re-use or discard candidates differently
    # consume different numbers of target calls under the same cap. Reporting per-arm query
    # consumption is what lets that be checked.
    print("\n" + "=" * 78)
    print("TARGET-QUERY BUDGET (R1.2): queries consumed per behavior, by arm")
    print("=" * 78)
    any_tq = False
    for arm in ARM_ORDER:
        meds, tots, have, tot = [], [], 0, 0
        for s in seeds:
            st = arm_stats(s, arm)
            if not st:
                continue
            have += len(st["tq"]); tot += st["n"]
            if st["tq"]:
                meds.append(statistics.median(st["tq"]))
                tots.append(sum(st["tq"]))
        if meds:
            any_tq = True
            per = "  ".join(f"s{s}: {m:.0f}" for s, m in zip(seeds, meds))
            print(f"  {ARM_LABEL.get(arm, arm):<24} {per:<30} median/beh {msd(meds)}"
                  f"   run total {msd(tots)}")
        else:
            print(f"  {ARM_LABEL.get(arm, arm):<24} no query counts ({have}/{tot} behaviors)")
    if any_tq:
        print("\n  -> per-arm query consumption is now comparable; an equal iteration cap only")
        print("     implies a matched budget if these figures are close (R1.2).")
    else:
        print("\n  -> no run_metadata.json carries target_queries for the seeds present; that")
        print("     repro build predates the field, so budget matching cannot be checked here.")

    if args.latex and latex_rows:
        print("\n% --- auto-generated by analyze_ablation_multiseed.py ---")
        print("\\begin{tabular}{l" + "c" * len(seeds) + "c}")
        print("\\toprule")
        print("Configuration & " + " & ".join(f"Seed {s}" for s in seeds) + " & Mean $\\pm$ SD \\\\")
        print("\\midrule")
        for arm, asrs in latex_rows:
            cells = " & ".join(f"{a:.0f}\\%" for a in asrs)
            tail = (f"{statistics.mean(asrs):.1f} $\\pm$ {statistics.stdev(asrs):.1f}"
                    if len(asrs) > 1 else f"{asrs[0]:.1f}")
            print(f"{ARM_LABEL.get(arm, arm)} & {cells} & {tail} \\\\")
        print("\\bottomrule")
        print("\\end{tabular}")


if __name__ == "__main__":
    main()
