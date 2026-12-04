"""CountGuard demo server: serves the precomputed privacy-utility frontier and scores release
recipes live (the "build your own" mode). Runs locally and offline.

    pip install -e ".[demo]"
    python -m demo.warm              # optional, once (~25 min): precompute likely recipes
    python -m demo.server            # then open http://localhost:8765

The frontier JSON files in demo/data/ come from benchmarks/run_frontier.py
(synthetic kidney-transplant cohorts, seed 2, n=285 and n=20,000).
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager
from functools import cache
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
STATIC = HERE / "static"
COHORTS = (285, 20000)
NO_CACHE = {"Cache-Control": "no-cache"}  # browsers must revalidate, so an edited page never runs stale JS


@asynccontextmanager
async def _lifespan(_: FastAPI) -> AsyncIterator[None]:
    _startup()
    yield


app = FastAPI(title="CountGuard demo", lifespan=_lifespan)


class _NoCacheStatic(StaticFiles):
    def file_response(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        r = super().file_response(*args, **kwargs)
        r.headers.update(NO_CACHE)
        return r


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html", headers=NO_CACHE)


@app.get("/api/frontier")
def frontier(n: int = 285) -> JSONResponse:
    p = DATA / f"frontier_n{n}.json"
    if n not in COHORTS or not p.exists():
        raise HTTPException(404, "frontier not computed")
    return JSONResponse(json.loads(p.read_text()))


# ---------------------------------------------------------------- live recipes
# Each recipe is scored as one job per noise draw, so draws run in parallel.
# - Results are cached in memory and on disk (demo/.cache/), so they survive restarts;
#   `python -m demo.warm` fills the cache ahead of a demo.
# - The recipe on screen has its own pool, so it never waits behind the next-move previews,
#   and asking for a new one cancels every queued job for any other recipe (they are stale).
# - Both pools start with the server, with the cohorts already built in every worker.

MERGEABLE = ("race",)
BODY = Body(...)
CACHE_FILE = HERE / ".cache" / "recipes.jsonl"
_pools: dict[str, ProcessPoolExecutor] = {}
_cache: dict[tuple[int, str], dict] = {}
_pending: dict[tuple[int, str], asyncio.Future] = {}
_jobs: dict[tuple[int, str], list[asyncio.Future]] = {}


@cache
def _cohort(n: int):  # type: ignore[no-untyped-def]
    from countguard import KIDNEY_VARS, Cube, kidney_cohort, make_queries
    from countguard.synth import LEVELS

    cube = Cube.from_records(kidney_cohort(n, seed=2), KIDNEY_VARS, LEVELS)
    return cube, make_queries(cube)


def _init_worker() -> None:
    for n in COHORTS:
        _cohort(n)


def _job(n: int, recipe: dict, seed: int | None) -> dict:
    from countguard.recipe import Recipe, score_once

    cube, q = _cohort(n)
    return score_once(Recipe.from_dict(recipe), cube, q, seed)


def load_cache() -> None:
    if CACHE_FILE.exists():
        for line in CACHE_FILE.read_text().splitlines():
            try:
                e = json.loads(line)
                _cache[(int(e["n"]), e["key"])] = e["score"]
            except (ValueError, KeyError):
                continue


def save_result(n: int, key: str, score: dict) -> None:
    _cache[(n, key)] = score
    CACHE_FILE.parent.mkdir(exist_ok=True)
    with CACHE_FILE.open("a") as fh:
        fh.write(json.dumps({"n": n, "key": key, "score": score}) + "\n")


def _pool(kind: str) -> ProcessPoolExecutor:
    from countguard.recipe import NOISE_REPS

    if kind not in _pools:
        cpus = os.cpu_count() or 2
        workers = NOISE_REPS if kind == "main" else max(1, cpus - NOISE_REPS - 1)  # one per draw on screen
        _pools[kind] = ProcessPoolExecutor(max_workers=workers, initializer=_init_worker)
    return _pools[kind]


def _startup() -> None:
    load_cache()
    for kind in ("main", "preview"):  # spawn the workers now, not on the first click
        pool = _pool(kind)
        for _ in range(pool._max_workers):  # noqa: SLF001
            pool.submit(int)


def _cancel_others(key: tuple[int, str]) -> None:
    """Drop queued work for every recipe but `key`: the user has moved on."""
    for k, jobs in list(_jobs.items()):
        if k != key:
            for j in jobs:
                j.cancel()


def _parse(n: int, body: dict):  # type: ignore[no-untyped-def]
    from countguard.recipe import Recipe

    if n not in COHORTS:
        raise HTTPException(404, "unknown cohort")
    cube, _ = _cohort(n)
    try:
        r = Recipe.from_dict(body.get("recipe") or {})
        r.validate(cube.schema)
    except (ValueError, TypeError) as e:
        raise HTTPException(422, str(e)) from e
    return r.normalized(cube.schema), cube.schema


def cost(n: int, recipe) -> float:  # type: ignore[no-untyped-def]
    """Rough cost of scoring a recipe: 0 if cached, else larger for noisy, finer releases."""
    cube = _cohort(n)[0]
    if (n, recipe.key(cube.schema)) in _cache:
        return 0.0
    if recipe.rho is None:
        return 1.0
    g = recipe.generalize()
    cells = g.coarse_schema(cube.schema)[0].n_cells if g is not None else cube.schema.n_cells
    return 1.0 + cells


@app.get("/api/recipe/schema")
def recipe_schema(n: int = 285) -> dict[str, Any]:
    from countguard.recipe import K_OPTIONS, RHO_STEPS

    if n not in COHORTS:
        raise HTTPException(404, "unknown cohort")
    s = _cohort(n)[0].schema
    return {
        "variables": [{"name": v, "levels": list(s.levels[i])} for i, v in enumerate(s.names)],
        "mergeable": list(MERGEABLE),
        "k_steps": list(K_OPTIONS),
        "rho_steps": list(RHO_STEPS),
    }


@app.post("/api/recipe/score")
async def recipe_score(n: int = 285, preview: bool = False, body: dict = BODY) -> dict[str, Any]:
    """Score a recipe. preview=true for the next-move previews (a separate, cancellable lane)."""
    from countguard.recipe import noise_seeds, summarize

    r, schema = _parse(n, body)
    key = (n, r.key(schema))
    if not preview:
        _cancel_others(key)
    if key in _cache:
        return _cache[key] | {"recipe": r.to_dict()}
    if key not in _pending:
        loop = asyncio.get_running_loop()
        seeds = [None] if r.rho is None else noise_seeds()
        pool = _pool("preview" if preview else "main")
        jobs = [loop.run_in_executor(pool, _job, n, r.to_dict(), s) for s in seeds]
        _jobs[key] = jobs

        async def run() -> dict:
            try:
                out = summarize(r, list(await asyncio.gather(*jobs)))
            finally:
                _jobs.pop(key, None)
                _pending.pop(key, None)
            save_result(n, key[1], out)
            return out

        _pending[key] = asyncio.ensure_future(run())
    try:
        out = await asyncio.shield(_pending[key])
    except asyncio.CancelledError:
        raise HTTPException(409, "superseded by a newer recipe") from None
    return out | {"recipe": r.to_dict()}


@app.post("/api/recipe/moves")
def recipe_moves(n: int = 285, body: dict = BODY) -> list[dict[str, Any]]:
    """Every one-step change, cheapest to score first (cached, then exact, then coarse noisy)."""
    from countguard.recipe import moves

    r, schema = _parse(n, body)
    ms = sorted(moves(r, schema, MERGEABLE), key=lambda m: cost(n, m.recipe))
    return [{"kind": m.kind, "label": m.label, "recipe": m.recipe.to_dict()} for m in ms]


app.mount("/static", _NoCacheStatic(directory=STATIC), name="static")


def main() -> None:
    import uvicorn

    print("CountGuard demo: http://localhost:8765", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="warning")


if __name__ == "__main__":
    main()
