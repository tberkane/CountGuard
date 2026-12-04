"""Release recipes: one composed release rule (generalize -> DP noise -> suppress), as plain data.

A recipe says which variables are dropped, how the levels of each kept variable are grouped,
whether DP noise is added (and how much), and the suppression threshold k. It round-trips
through a dict (JSON/YAML), turns into a `Pipeline`, and can be scored against a cohort.
`moves` lists every one-step change to a recipe, so a user (or a search) can walk toward the
target zone one change at a time.

    r = Recipe(groups={"race": [["White"], ["Black or African American"], ["Asian", "cumulus__none"]]},
               drop=("sex",), k=10, rho=1.0)
    score(r, cube, make_queries(cube))   # risk, loss, meets targets?
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import combinations
from typing import Any

import numpy as np

from .cube import Cube, Schema
from .mechanisms import DiscreteGaussian, Generalize, Pipeline, Suppress
from .metrics import Queries, accuracy_loss, assess, distance_to_target, in_box

K_STEPS = (5, 10, 15, 20, 30, 50)
K_OPTIONS = (None, *K_STEPS)  # None: no threshold, every count is published
RHO_STEPS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0)  # zCDP budget; smaller = more noise
DP_ORDER = 3  # DP noise is added to every marginal up to this order
NOISE_REPS = 5  # noise draws per noisy recipe; the median is reported


@dataclass(frozen=True)
class Recipe:
    """One composed release rule. See the module docstring.

    groups: {variable: [[level, ...], ...]}, a partition of that variable's levels; levels in
        one inner list are released as a single level. Variables not listed keep every level.
    drop: variables removed from the release.
    k: counts below k are withheld (after noise, if any); None publishes every count.
    rho: zCDP budget of the DP noise, or None for an exact release.
    """

    groups: dict[str, list[list[str]]] = field(default_factory=dict)
    drop: tuple[str, ...] = ()
    k: int | None = 10
    rho: float | None = None

    # ------------------------------------------------------------ data form
    def to_dict(self) -> dict[str, Any]:
        return {"groups": self.groups, "drop": list(self.drop), "k": self.k, "rho": self.rho}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Recipe:
        groups = {v: [list(map(str, g)) for g in gs] for v, gs in (d.get("groups") or {}).items()}
        rho = d.get("rho")
        k = d.get("k", 10)
        return cls(
            groups, tuple(d.get("drop") or ()), None if k is None else int(k), None if rho is None else float(rho)
        )

    def normalized(self, schema: Schema) -> Recipe:
        """Canonical form: groups in schema level order, trivial partitions and dropped variables removed."""
        groups = {}
        for v, gs in self.groups.items():
            if v in self.drop:
                continue
            levels = schema.levels[schema.names.index(v)]
            order = {lv: i for i, lv in enumerate(levels)}
            gs2 = sorted((sorted(g, key=order.__getitem__) for g in gs if g), key=lambda g: order[g[0]])
            if any(len(g) > 1 for g in gs2):
                groups[v] = gs2
        drop = tuple(n for n in schema.names if n in self.drop)
        k = None if self.k is None else int(self.k)
        return Recipe(groups, drop, k, None if self.rho is None else float(self.rho))

    def key(self, schema: Schema) -> str:
        """Stable identifier of the normalized recipe (for caching)."""
        import json

        return json.dumps(self.normalized(schema).to_dict(), sort_keys=True)

    def validate(self, schema: Schema) -> None:
        for v in self.drop:
            if v not in schema.names:
                raise ValueError(f"unknown variable to drop: {v!r}")
        for v, gs in self.groups.items():
            if v not in schema.names:
                raise ValueError(f"unknown variable to group: {v!r}")
            levels = schema.levels[schema.names.index(v)]
            flat = [lv for g in gs for lv in g]
            if sorted(flat) != sorted(levels):
                raise ValueError(f"groups for {v!r} must partition its levels {levels}")
        if self.k is not None and self.k < 1:
            raise ValueError("k must be at least 1")
        if self.rho is not None and self.rho <= 0:
            raise ValueError("rho must be positive")

    # ------------------------------------------------------------ mechanism
    def generalize(self) -> Generalize | None:
        merge = {
            v: {lv: group_name(g) for g in gs if len(g) > 1 for lv in g}
            for v, gs in self.groups.items()
            if v not in self.drop and any(len(g) > 1 for g in gs)
        }
        if not merge and not self.drop:
            return None
        return Generalize(merge=merge, drop=self.drop)  # inside a Pipeline only merge and drop are used

    def pipeline(self, seed: int | None = None) -> Pipeline:
        noise = None if self.rho is None else DiscreteGaussian(self.rho, DP_ORDER, seed=seed)
        return Pipeline(self.generalize(), noise, None if self.k is None else Suppress(self.k))

    def label(self, schema: Schema | None = None) -> str:
        r = self.normalized(schema) if schema is not None else self
        bits = [f"drop {v}" for v in r.drop]
        for gs in r.groups.values():
            bits += [f"merge {group_name(g)}" for g in gs if len(g) > 1]
        if r.rho is not None:
            bits.append(f"DP ρ={r.rho:g}")
        bits.append("no threshold" if r.k is None else f"k={r.k}")
        return ", ".join(bits)


def group_name(levels: list[str]) -> str:
    return " + ".join(levels)


# ---------------------------------------------------------------- scoring


def score_once(recipe: Recipe, cube: Cube, q: Queries, seed: int | None = None, threat: str = "known_support") -> dict:
    """Risk and loss of one release of `recipe` (one noise draw if it is noisy)."""
    rel = recipe.pipeline(seed).apply(cube)
    p, _ = assess(cube, rel, threat, workers=1)
    a = accuracy_loss(cube, rel, q)
    return {
        "risk": p.risk,
        "loss": a["loss"],
        "certain": p.certain,
        "small_groups": p.small_groups,
    }


def noise_seeds(seed: int = 0, reps: int = NOISE_REPS) -> list[int]:
    """The noise draws used for every noisy recipe. The same draws are used for every recipe
    (common random numbers), so two recipes differ by their settings, not by luck."""
    return [int(s) for s in np.random.SeedSequence(seed).generate_state(reps)]


def summarize(recipe: Recipe, runs: list[dict]) -> dict:
    """Median over noise draws (a single run for an exact recipe), plus the target check."""
    out: dict[str, Any] = {k: float(np.median([r[k] for r in runs])) for k in ("risk", "loss")}
    out["certain"] = int(np.median([r["certain"] for r in runs]))
    out["small_groups"] = int(runs[0]["small_groups"])
    out["in_box"] = in_box(out["risk"], out["loss"])
    out["distance"] = distance_to_target(out["risk"], out["loss"])
    out["draws"] = len(runs)
    out["label"] = recipe.label()
    return out


def score(
    recipe: Recipe, cube: Cube, q: Queries, seed: int = 0, reps: int = NOISE_REPS, threat: str = "known_support"
) -> dict:
    """Risk and loss of a recipe on a cohort: the median over `reps` noise draws if it is noisy."""
    recipe.validate(cube.schema)
    if recipe.rho is None:
        return summarize(recipe, [score_once(recipe, cube, q, None, threat)])
    return summarize(recipe, [score_once(recipe, cube, q, s, threat) for s in noise_seeds(seed, reps)])


# ---------------------------------------------------------------- moves


@dataclass(frozen=True)
class Move:
    kind: str  # drop | restore | merge | split | k | noise
    label: str
    recipe: Recipe


def moves(recipe: Recipe, schema: Schema, mergeable: tuple[str, ...] = ("race",)) -> list[Move]:
    """Every one-step change to `recipe`.

    mergeable: variables whose levels may be grouped (others can only be kept or dropped).
    """
    r = recipe.normalized(schema)
    out: list[Move] = []
    for v in schema.names:
        if v in r.drop:
            out.append(Move("restore", f"restore {v}", replace(r, drop=tuple(d for d in r.drop if d != v))))
        else:
            out.append(Move("drop", f"drop {v}", replace(r, drop=(*r.drop, v))))
    for v in mergeable:
        if v in r.drop or v not in schema.names:
            continue
        gs = r.groups.get(v) or [[lv] for lv in schema.levels[schema.names.index(v)]]
        if len(gs) > 2:  # merging the last two groups is the same as dropping the variable
            for a, b in combinations(range(len(gs)), 2):
                new = [g for i, g in enumerate(gs) if i not in (a, b)] + [gs[a] + gs[b]]
                out.append(Move("merge", f"merge {group_name(gs[a])} + {group_name(gs[b])}", _with_groups(r, v, new)))
        for i, g in enumerate(gs):
            if len(g) > 1:
                new = [h for j, h in enumerate(gs) if j != i] + [[lv] for lv in g]
                out.append(Move("split", f"split {group_name(g)}", _with_groups(r, v, new)))
    ki = K_OPTIONS.index(r.k) if r.k in K_OPTIONS else None
    for j in (-1, 1):
        if ki is not None and 0 <= ki + j < len(K_OPTIONS):
            k = K_OPTIONS[ki + j]
            out.append(Move("k", "no threshold" if k is None else f"k={k}", replace(r, k=k)))
    if r.rho is None:
        out.append(Move("noise", "add noise ρ=1", replace(r, rho=1.0)))
    else:
        out.append(Move("noise", "no noise", replace(r, rho=None)))
        ri = RHO_STEPS.index(r.rho) if r.rho in RHO_STEPS else None
        if ri is not None and ri > 0:
            out.append(Move("noise", f"more noise ρ={RHO_STEPS[ri - 1]:g}", replace(r, rho=RHO_STEPS[ri - 1])))
        if ri is not None and ri < len(RHO_STEPS) - 1:
            out.append(Move("noise", f"less noise ρ={RHO_STEPS[ri + 1]:g}", replace(r, rho=RHO_STEPS[ri + 1])))
    return [replace(m, recipe=m.recipe.normalized(schema)) for m in out]


def _with_groups(r: Recipe, v: str, groups: list[list[str]]) -> Recipe:
    return replace(r, groups={**r.groups, v: groups})
