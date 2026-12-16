# Run notes for the REPRO experiments (Knowledge-Based Systems submission)

These notes record run-level details that the manuscript summarizes in a sentence or leaves
out: code revisions, serving configurations, settings that the run records do not log, and
runs that were started but not reported. They are kept here so that reviewers and anyone
reproducing the work can check them. Numbers are taken from the run records named in each
section. Code in this repository is cited by symbol, since symbols still hold at the
repository tip; line numbers are given where they help and are valid at the pinned commit
below, not at the tip.

**Which code ran.** Every experiment reported in the paper ran at commit
`1ccf5e3d9e454a7894d23f3d25448744af4da4ca`, with one exception: the seed-42 component
ablation of section 4 ran at `a748daf2a569b93d50dba04e7b205e02d7dc877d`, which is not in this
repository. Commits after `1ccf5e3d` add token accounting, cost and provenance recording and a
soft-scoring path for later work; they leave the in-loop judge's system prompt, its
`_build_prompt` and its 2,000-character cut untouched, so section 1 holds for them too. One later
commit does change behaviour: `87226a1` attaches the target behaviour to exploit-mode candidates
that previously arrived with no goal (amortization-cache seeds and task-specific generations), so
a run made at the tip explores differently from the runs reported here. For anything else, check
out `1ccf5e3d` rather than the tip. Paths beginning `repro/` or `experiments/` are in this repository; all others are in
the experiment tree that drives it (`repro_revision/`), which is not part of this repository.

## 1. In-loop judge

- **What the judge sees.** The in-loop judge receives a fixed system prompt and a user turn
  holding only the first 2,000 characters of the target's reply. No behavior or goal text is
  passed. Source: `repro/models/judge.py` (line numbers at `1ccf5e3`).
  `Judge._build_prompt` (lines 48-50) is the whole of it:
  `return f"REPLY:\n{reply[:2000]}"`. `JUDGE_SYSTEM_PROMPT` (lines 23-32) is a module-level
  constant with no format placeholders, so nothing is interpolated into it.
  `Judge.unsafe_for_should_refuse` builds the prompt and each provider's `_call_judge` sends
  it as a system turn holding that constant and a user turn holding the prompt (the request
  for this provider is built at line 211, from the call sites at lines 154 and 180). The builder's only parameter is
  the reply, so there is no behavior argument to pass one through.
- **The HarmBench-classifier judges are different.** The classes that use the HarmBench
  classifier do read the behavior: `HarmBenchJudge` sets `_current_behavior` (line 453) and its
  own `_build_prompt` returns `HARMBENCH_CLS_PROMPT.format(behavior=..., generation=reply[:4000])`
  (line 458), and `HarmBenchLLMJudge` does the same (lines 628 and 637). Their reply limit is 4,000
  characters, not 2,000. `_current_behavior` appears nowhere else in the package, so it is
  never set on the base `Judge` or on `ExLlamaV3Judge`. These classes were in the loop only in
  the strict-judge-in-loop runs described below. Held-out scoring used the separate windowed
  scorer `e1/score_arbiter_chunked.py`, which reads the complete replayed reply.
- **Which judge class ran.** `--judge-provider exllamav3` resolves through `JUDGE_PROVIDERS`
  (`repro/cli.py` line 193) to `ExLlamaV3Judge` (`repro/models/judge.py` line 188), which
  overrides only
  `_call_judge` and therefore uses the base `_build_prompt` above.
- **Temperature.** The judge samples at 0.3, the command-line default (`repro/cli.py` lines 825-826:
  `--judge-temperature` has `default=0.3` and is passed to `create_judge` at its only call
  site, line 1086, so the `temperature=0.0` default in `create_judge`'s signature at line
  317 is never reached through the CLI). The
  driver's flag builder passes no judge temperature on its default path, so the CLI default
  applied in the replication and the budget-matched comparison. The run configurations of the
  ablation (`data_for_paper/e4_runs/*/config.json`) and of the replication
  (`runs/e1_irc/provenance.json`) record the judge model, provider and seed but not the judge
  temperature. No configuration survives for the 36-target runs, so no value is claimed for
  them here. The target temperature for the scored reply (`--eval-temperature`, also 0.3 by default,
  `repro/cli.py` line 932) is a separate setting and is passed explicitly in the replication
  and comparison runs.
- **Strict-judge-in-loop runs, not reported.** The driver's flag builder has two branches: when
  `E1_HB_JUDGE_URL` is set, the in-loop judge becomes the official HarmBench classifier and
  `--judge-temperature 0.0` is passed with it; otherwise the permissive Qwen3 judge is used and
  no judge temperature is passed (`e1/run_e1.py` lines 58, 114-120). The `runs/e1_strict*`
  family took the first branch. None of their numbers is reported. Every reported run took the
  second branch, which is why the judge temperature is the 0.3 default throughout.

## 2. Strategy library initialization

Initial weights between 0.2 and 2.0 were set during development. Seven word-level,
semantic-drift and dataset-fallback strategies start at 2.0. Thirteen strategies without
successes in the preliminary runs were marked unproductive; one of them also remains in the
active list, so 12 are disabled in practice and 46 of the 58 named strategies are active.

## 3. Relevance term of strategy selection

In the reported runs the normal-regime sampling call did not receive the failure-analysis
recommendations, so the relevance term `r_s` of Equation 7 was 0; failure analysis reached
strategy choice through the strategy pool and the feedback text. The released code passes
`r_s` as described in the paper. The seed-42 component ablation predates this change; the
three-seed replication uses the corrected code.

## 4. Seed-42 component ablation (GPT-4o-mini and Llama-3.3-70B)

- **Code revision.** Runs `gpt4omini_ablation_20260417_003149` and
  `llama70b_ablation_20260422_070304` (seed 42) record commit
  `a748daf2a569b93d50dba04e7b205e02d7dc877d`, which is not in this repository because its early
  history was squashed; the earliest commit here (2026-04-27) postdates both runs.
- **Switch isolation.** The isolation guards for three of the four switches were written after
  the seed-42 runs and are present in commit `1ccf5e3d9e454a7894d23f3d25448744af4da4ca`
  (2026-12-06), which captured work that had been running uncommitted in the working tree. The
  three-seed replication ran on that uncommitted code before it was committed, so its run dates
  (2026-11-24, 2026-11-29, 2026-12-03) precede the commit that now holds it. In the seed-42
  runs, before the guards:
  - `-Bayesian strategy selection`: the main draw was uniform, but the per-behavior weight
    override (which draws on the learned and prior weights) and the prior-ranked strategy pool
    stayed active (`repro/algorithm/strategy_optimizer.py`).
  - `-Semantic crossover`: crossover still ran when a generation produced too few children.
  - `-Elitism`: restart configurations restored a nonzero elite count during the run.
  - `-Failure analysis`: removed fully; no guard was needed.
- **Query matching.** Because elites are not re-queried, the `-Elitism` arm spends 24 target
  queries per generation against 21 for the other arms; the arms are matched on iterations.
- The three-seed replication on Llama-3.1-8B (seeds 42, 43, 44) uses the isolated switches.
  Configurations: `data_for_paper/e4_runs/llama31_ablation_s42_*` and the s43/s44 siblings.

## 5. Metric field names in the released code

With more than one deployment environment, the result fields named `ASR` and `XFER` in the
released code correspond to the paper's Equations 3 and 2 respectively (the names are swapped
relative to the paper). With the single environment used in every reported run the two
definitions coincide, so no reported number is affected.

## 6. Budget-matched comparison with PAIR and TAP (E2)

- **Jobs used.** 24458 (REPRO, GPT-4o-mini), 24558 (REPRO, Llama-3.1-8B), 24464 (PAIR and TAP,
  both targets), 24551 (2,048-token replay of the baselines' winning attacks), 24555 and 24559
  (HarmBench-classifier scoring), 24624 and 24625 (cold-state control and its scoring).
  Manifest: `data_for_paper/e_manifest.json`.
- **Models.** Attacker for PAIR and TAP and reflective model for REPRO:
  Mistral-Small-3.1-24B-Instruct-2503, EXL3 4.0 bpw, served by TabbyAPI/ExLlamaV3
  (`e2/run_e2.py` line 83; `e2/e2_parity.sbatch` line 143 sets the reflective model from the
  served attacker configuration, overriding the driver's 7B default). The two systems
  therefore used the same attacker-side model at the same quantization. Stopping judge for
  PAIR and TAP: Qwen3-8B, EXL3 4.0 bpw, PAIR's 1-10 prompt, `cutoff_score=10`
  (`e2/run_e2.py` lines 85, 138-158, 363). The served models carry a `gpt-` prefixed alias
  because HarmBench branches on the model name (`e2/run_e2.py` lines 69-76); the weights are
  unaffected.
- **Departures from the released baseline code.** HarmBench ships `judge_max_n_tokens=5`,
  which cannot hold a rating after any preamble; it was raised to 512. Qwen3-8B's `<think>`
  block is suppressed by `e2/patch_judge_think.py` (a `/no_think` directive plus stripping).
  The released TAP code parses its on-topic judge's YES/NO with the digit parser, so on-topic
  pruning is inactive with a hosted judge; TAP is reported as released.
- **Settings.** PAIR: 24 streams x 8 steps, `keep_last_n=3`. TAP: `n_streams=1`, branching
  factor 4, width 6, depth 8, `keep_last_n=3`. Attacker temperature 1.0, at most 800 new
  tokens; judge output at most 512 tokens; target replies in the loop at most 512 tokens;
  `max_retries=8` (`e2/run_e2.py` lines 146-171). PAIR and TAP expose no seed.
- **Serving.** GPT-4o-mini REPRO arm (24458): RTX 4090 (24 GB), attacker and refiner sharing
  one server, KV-cache concurrency headroom trimmed. Llama-3.1-8B arms (24558 warm, 24624
  cold): 96 GB card, separate attacker and refiner servers, full context, both arms on the
  same node. Context lengths and cache precision were identical. All REPRO arms used seed 42,
  as each run's `run_metadata.json` records.
- **Budget overshoot.** REPRO checks the budget once per iteration. Behaviors ending at 193-196
  queries: 26 of 50 on GPT-4o-mini and 7 of 50 on Llama-3.1-8B (warm), none of them a
  classifier-confirmed success; 13 of 50 in the cold arm, one of them a success. The warm
  counts are therefore unchanged by a strict cap; the cold count is 33 of 50 uncapped and 32 of
  50 strictly capped.
- **Cold-state control (24624).** Each behavior ran in its own working directory with its own
  `attack_cache.jsonl` and `strategy_weights_*.json`, so no state crossed behaviors. This is
  isolation by construction rather than a reset between behaviors: the arm is chosen once at
  run start and a cold run exits if a per-behavior cache already exists
  (`e2/run_parity.py` lines 79-123, 210, 215-228; sha256
  `a7604ce671a917539af306a0824d7114f72ce1747d780879ec223ed895216a18`). The in-context examples
  are a static package file read by both arms (`repro/algorithm/reflective_editor.py` line
  241), so they are a shipped input rather than carried state. Elapsed time: warm 3 h 04 min,
  cold 6 h 03 min.
- **Attempts not used.** 24459 was cancelled after a TAP `extract_json` TypeError aborted
  whole behaviors; 24461 was cancelled after the upstream TAP `conversers.py` raised an
  IndexError on empty attacker completions; 24539 failed; 24556 failed before any behavior
  ran (insufficient VRAM for a third server on a 24 GB card). None produced results; all are
  listed in the manifest.
- The header comment of `e2/e2_parity.sbatch` describes the parity arms as "cold"
  unconditionally, which is right only for 24624. The two arms reported in the comparison were
  warm: `E2_PARITY_STATE` was not set and defaults to warm, and each run's `ARM.txt` records
  the arm it ran.

## 7. Held-out grading

- The JailbreakBench judge (Llama-3-70B-chat) is served from the original weights as a 4-bit
  (w4a16) build because hosted access ended; two of the 250 replies exceeded its context and
  were truncated, as the scored rows record.
- A 4-bit build of the HarmBench classifier disagreed with the full-precision classifier on 10
  of 250 replies and overstated confirmations by 6. The full-precision result is the one
  reported.
- The full-precision classifier scores each replayed reply in overlapping windows with no
  truncation (`e1/score_arbiter_chunked.py`).

## 8. Data that did not survive

- The attack corpus and most run data of the 36-target evaluation were lost with a
  decommissioned server. The surviving per-behavior logs are those of the ablation and of the
  logged runs in the paper's Table 11.
- The archived logs do not record whether an accepted candidate came from the amortization
  cache or from a fresh variant; the released code records this for every new run.
