"""Fill the demo's recipe cache ahead of a demo, so "Build your own" answers instantly.

    python -m demo.warm                # both cohorts
    python -m demo.warm 20000          # one cohort
    python -m demo.warm --depth 2      # also every move from each of those (much longer)

Scores the starting recipe (every variable kept) at every k (and none) and every noise level,
plus every one-step move from each of them, and appends the results to demo/.cache/, which
the server reads at startup. Recipes already cached are skipped, so it can be rerun.
Uses every CPU; stop the demo server first or it will be slow for both.
"""

from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from countguard.recipe import K_OPTIONS, RHO_STEPS, Recipe, moves, noise_seeds, summarize

from .server import COHORTS, MERGEABLE, _cache, _cohort, _init_worker, _job, load_cache, save_result


def targets(n: int, depth: int) -> list[Recipe]:
    schema = _cohort(n)[0].schema
    level = [Recipe(k=k, rho=rho).normalized(schema) for rho in (None, *RHO_STEPS) for k in K_OPTIONS]
    seen = {r.key(schema): r for r in level}
    for _ in range(depth):
        nxt = []
        for r in level:
            for m in moves(r, schema, MERGEABLE):
                if m.recipe.key(schema) not in seen:
                    seen[m.recipe.key(schema)] = m.recipe
                    nxt.append(m.recipe)
        level = nxt
    return [r for r in seen.values() if (n, r.key(schema)) not in _cache]


def warm(n: int, depth: int, pool: ProcessPoolExecutor) -> None:
    schema = _cohort(n)[0].schema
    todo = targets(n, depth)
    print(f"n = {n}: {len(todo)} recipes to score", flush=True)
    t0 = time.time()
    futs = {}
    for r in todo:
        for s in [None] if r.rho is None else noise_seeds():
            futs[pool.submit(_job, n, r.to_dict(), s)] = r
    runs: dict[str, list[dict]] = {}
    done = 0
    for f in as_completed(futs):
        r = futs[f]
        key = r.key(schema)
        runs.setdefault(key, []).append(f.result())
        if len(runs[key]) == (1 if r.rho is None else len(noise_seeds())):
            save_result(n, key, summarize(r, runs.pop(key)))
            done += 1
            if done % 25 == 0 or done == len(todo):
                print(f"  {done}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


def main() -> None:
    args = sys.argv[1:]
    depth = 1
    if "--depth" in args:
        i = args.index("--depth")
        depth = int(args[i + 1])
        del args[i : i + 2]
    load_cache()
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1), initializer=_init_worker) as pool:
        for n in map(int, args or COHORTS):
            warm(n, depth, pool)


if __name__ == "__main__":
    main()
