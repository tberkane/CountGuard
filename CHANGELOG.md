# Changelog

All notable changes to CountGuard are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/). Before 1.0, minor versions may change the API.

## [Unreleased]

### Added

- **Recipes** (`countguard.recipe`): a composed release (variables dropped, race levels grouped,
  DP noise, suppression threshold) as plain data, with `score` (median over seeded noise draws)
  and `moves` (every one-step change). `countguard protect --recipe FILE`
  reads one from JSON or YAML.
- `metrics.distance_to_target`.
- Demo: **Build your own** mode. Compose a release and see its risk and loss live, with every
  next move previewed on the frontier. Results are cached on disk; `python -m demo.warm`
  precomputes the likely recipes so the mode answers instantly during a demo.

### Changed

- **Accuracy loss** is the floored error: the mean over the feasibility queries of
  min(1, |released − true| / max(true, 10)). `accuracy_loss` returns it as `loss`; the median and
  mean relative error and the share withheld are removed.
- Demo frontier recomputed with the new loss and seeded DP draws (same 21 rules).

## [0.1.1] - 2026-12-04

### Changed

- **Re-identification risk** is the share of all patients in groups of 1–9 whose exact count the
  attacker recovers, since an exact small count is a step toward re-identifying those patients.
  `Privacy` reports it as `risk`; the `luck_floor` function and the `raw`, `floor` and
  `floor_value` fields are removed.
- Demo frontier and documented results updated to this definition. On the synthetic n = 20,000
  cohort, DP ρ = 0.05 and 0.1 meet both UH3 targets.

## [0.1.0] - 2026-11-16

First public, early release. All results in the repository are on synthetic cohorts.

### Added

- **Count cubes** (`Cube`, `Schema`): atomic cells, every GROUP BY CUBE row, and the row-by-cell matrix.
- **Mechanisms**: `Suppress` (below *k*, rows omitted or shown as "1-(k-1)"), `Round`
  (including round-to-*k*), `Generalize` (merge levels, drop variables), `DiscreteGaussian`
  (discrete Gaussian noise via OpenDP on all marginals up to a chosen order, zCDP accounting,
  consistent non-negative least-squares cube), and `Pipeline` to compose them as
  generalize → DP → suppress/round.
- **Reconstruction attack** (`run_attack`): interval propagation, then LP and MIP bounds with HiGHS,
  for two threat models (`known_support`, `table_only`); generalized releases supported.
- **Bayesian reconstruction** (`countguard.bayes`, optional `[bayes]` extra): port of the original
  research code's Stan model and integer-constrained sampler.
- **Metrics**: re-identification risk, certain recoveries, median and mean relative error over
  fixed feasibility queries.
- **Privacy-utility frontier** (`countguard.frontier.sweep`): default grid, seeded DP repetitions,
  Pareto set, recommendation against the UH3 targets (risk < 1%, loss < 5%).
- **Cumulus I/O** (`countguard.cumulus`): the cumulus-library count-table SQL (run in DuckDB),
  reading and writing count tables as CSV, Parquet or pandas DataFrames.
- **External mode prototype** (`countguard.external`): per-user zCDP ledger, cached answers,
  differencing-attack planner.
- **CLI** `countguard synth | audit | protect | frontier`, with JSON or YAML reports that carry a
  provenance block (version, command, timestamp, input SHA-256, parameters).
- **Reproduction** of the original research code on a synthetic cohort (`reproduction/`), with a
  regression test: identical bounds for every cell.
- Tests (unit, Hypothesis property tests, CLI, regression), ruff, mypy, GitHub Actions CI,
  documentation site, Apache-2.0 license, NOTICE, CITATION.cff, codemeta.json, security policy.

[0.1.1]: https://github.com/tberkane/CountGuard/releases/tag/v0.1.1
[0.1.0]: https://github.com/tberkane/CountGuard/releases/tag/v0.1.0
