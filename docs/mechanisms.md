# Mechanisms

Every mechanism turns a true `Cube` into a `Release`. For each released row, the release records
the value a reader sees (`shown`, NaN if withheld) and the range `[lo, hi]` an attacker can deduce
from it. One attack engine therefore covers every exact mechanism.

| Mechanism | Reader sees | Attacker's range for a row with true count *c* |
|---|---|---|
| `Suppress(k)` | *c* if *c* ≥ *k*; otherwise the row is absent | [*c*, *c*] or [0, *k*−1] |
| `Suppress(k, display="range")` | *c* if *c* ≥ *k*; "1-(k−1)" if 1 ≤ *c* < *k*; 0 rows absent | [*c*, *c*], [1, *k*−1] or [0, 0] |
| `Round(base, k)` | suppress below *k*, then round to a multiple of `base` | [max(*k*, *r*−⌊b/2⌋), *r*+⌈b/2⌉−1] |
| `Generalize(merge, drop, k)` | a coarser table (levels merged, variables dropped), suppressed below *k* | as `Suppress`, on the coarse rows |
| `DiscreteGaussian(rho)` | a noisy, consistent, non-negative cube | no hard range (scored by the DP attacker) |

## Suppression

`Suppress(k)` is the Cumulus default (*k* = 10): rows below *k* are left out. With
`display="range"`, suppressed rows are printed as "1-9". This is common in dashboards, but it
also tells the reader which rows are truly zero. The attack takes that into account, and on the
same cube a "1-9" table never reveals less than an omitted one.

## Rounding

`Round(base, k)` suppresses below *k* and rounds the rest half-up to a multiple of `base`.
`Round(k, k=k)` rounds every returned count to a multiple of the threshold. A rounded value can
fall below *k* (e.g. 1 rounded to base 3 gives 0), but the underlying true count never does.

## Generalization

`Generalize(merge={"race": {"Asian": "Other race", ...}}, drop=("sex",), k=10)` merges levels
and drops variables before suppressing. `countguard.frontier.generalization_ladder()` gives the
four-step ladder used in the sweep: race in 4 groups, race in 2 groups, no race, then no race and no sex.

## Differential privacy

`DiscreteGaussian(rho, max_order=3)`:

1. Adds discrete Gaussian noise, drawn by [OpenDP](https://opendp.org), to every marginal
   with up to `max_order` grouping variables (all one-, two- and three-way tables, plus the
   grand total). One patient changes each marginal by 1 in one cell. With $|W|$ marginals at
   scale $\sigma$, the release satisfies $\rho$-zCDP with $\rho = |W| / (2\sigma^2)$. The
   accounting uses OpenDP's measurement map, and a release that would spend more than `rho`
   raises `PrivacyBudgetError`.
2. Fits the non-negative atomic counts that best match the noisy marginals (least squares,
   L-BFGS-B), rounded to integers. Every published row is a sum of those cells, so all subtotals
   add up and no count is negative. This step is post-processing and costs no budget.

!!! warning "Seeds are for benchmarks only"
    OpenDP's sampler is cryptographically secure and cannot be seeded. `DiscreteGaussian(seed=…)`
    (CLI: `--seed`) draws from NumPy instead (Canonne, Kamath & Steinke's rejection sampler) so
    that sweeps and tests are reproducible. Don't use a seed for a real release.

## Composition

`Pipeline(generalize, noise, threshold)` applies the steps in that order, and each step is optional:

```python
Pipeline(Generalize(merge=RACE_COARSE), DiscreteGaussian(1.0), Round(10, k=10))
```

When noise is present, suppression and rounding act on the noisy counts. They are post-processing,
so the zCDP guarantee is unchanged. The attacker is credited with a fresh consistent estimate
fitted to the published rows only. Without noise the release is exact, and the reconstruction
attack applies.

## Recipes: composing a release as data

A `Recipe` describes one composed release (generalize → DP noise → suppress) as plain data, so it
can be saved, shared, scored and changed one step at a time:

```python
from countguard import Recipe, make_queries, moves, score

r = Recipe(
    groups={
        "race": [
            ["White"],
            ["Black or African American"],
            ["Asian", "American Indian or Alaska Native", "Native Hawaiian or Other Pacific Islander"],
            ["cumulus__none"],
        ]
    },
    drop=("sex",),
    k=10,
    rho=1.0,
)
score(r, cube, make_queries(cube))  # risk, loss, meets targets?
for m in moves(r, cube.schema):
    print(m.label)  # drop cni, restore sex, merge White + Black ..., k=15, less noise ρ=2, ...
```

- `groups` partitions a variable's levels; levels in one group are released as one level.
- `drop` removes variables; `k` withholds counts below *k* (`None` = publish every count); `rho`
  adds DP noise (`None` = exact).
- `score` reports the median over 5 noise draws for a noisy recipe. Every recipe uses the same
  seeded draws, so two recipes differ by their settings, not by luck.
- `moves` lists every one-step change: drop or restore a variable, merge two groups or split one,
  move *k* or the noise level one step.

The same recipe file (JSON or YAML) drives the CLI: `countguard protect cohort.csv -o out.csv --recipe recipe.yaml`.
The demo's **Build your own** mode is a front end on `score` and `moves`: it scores your recipe
live and previews where every next move would land on the frontier.

## What the sweep shows on synthetic cohorts

From the frontier shipped with the demo (`demo/data/`, synthetic seed 2, `known_support`
attacker; DP figures are medians over 20 noise draws):

| | n = 285 | n = 20,000 |
|---|---|---|
| Suppression, k = 10 | risk 57.9%, loss 10.9%; 72 of 82 small groups forced | risk 5.9%, loss 0.9%; all 436 forced |
| Suppression, k = 5 … 50 | risk 60% → 38%, loss 2.9% → 61% | risk 5.9% for every k (subtraction recovers every small group), loss 0.1% → 7.2% |
| Generalization, no race and no sex | risk 23.5%, loss 24.5% | risk 1.09%, loss 25.4% |
| DP, ρ = 1 | risk 18.8%, loss 10.8% | risk 1.12%, loss 3.0% |
| Closest to both targets | DP ρ = 0.5 (risk 17.2%, loss 13.8%) | DP ρ = 0.25 (risk 1.03%, loss 4.7%) |
| Settings meeting both targets | none | none: DP risk stays near 1% even with heavy noise |
