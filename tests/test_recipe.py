"""Release recipes: data form, composition, scoring, next moves, CLI."""

import json

import numpy as np
import pytest

from countguard import SUBCUBE_6, Cube, DiscreteGaussian, Generalize, Pipeline, Recipe, Suppress, kidney_cohort, moves
from countguard.cli import main
from countguard.mechanisms import RACE_COARSE
from countguard.metrics import make_queries
from countguard.recipe import K_STEPS, noise_seeds, score
from countguard.synth import LEVELS

RACES = LEVELS["race"]
OTHER = ["Asian", "American Indian or Alaska Native", "Native Hawaiian or Other Pacific Islander"]


@pytest.fixture(scope="module")
def cube6():
    return Cube.from_records(kidney_cohort(285, seed=2), SUBCUBE_6, LEVELS)


def _same(a, b):
    return (
        np.array_equal(a.lo, b.lo)
        and np.array_equal(a.hi, b.hi)
        and np.array_equal(np.nan_to_num(a.shown), np.nan_to_num(b.shown))
    )


def coarse_race():
    return [["White"], ["Black or African American"], OTHER, ["cumulus__none"]]


def test_round_trip_and_normalization(cube6):
    r = Recipe(
        groups={"race": [["cumulus__none"], OTHER[::-1], ["Black or African American"], ["White"]]},
        drop=("sex",),
        k=15,
        rho=1,
    )
    assert Recipe.from_dict(json.loads(json.dumps(r.to_dict()))) == Recipe.from_dict(r.to_dict())
    n = r.normalized(cube6.schema)
    assert n.groups["race"] == coarse_race()
    assert n.key(cube6.schema) == Recipe(groups={"race": coarse_race()}, drop=("sex",), k=15, rho=1.0).key(cube6.schema)
    # trivial partitions and groups of dropped variables are not part of the recipe
    assert Recipe(groups={"race": [[x] for x in RACES]}).normalized(cube6.schema).groups == {}
    assert Recipe(groups={"race": coarse_race()}, drop=("race",)).normalized(cube6.schema).groups == {}


@pytest.mark.parametrize(
    "bad",
    [
        Recipe(drop=("height",)),
        Recipe(groups={"race": [["White"]]}),  # not a partition
        Recipe(groups={"race": [*coarse_race(), ["White"]]}),  # level twice
        Recipe(k=0),
        Recipe(rho=-1.0),
    ],
)
def test_validate_rejects(cube6, bad):
    with pytest.raises(ValueError):
        bad.validate(cube6.schema)


def test_pipeline_matches_hand_built(cube6):
    exact = Recipe(groups={"race": coarse_race()}, k=10).pipeline().apply(cube6)
    assert _same(exact, Pipeline(Generalize(merge=RACE_COARSE), threshold=Suppress(10)).apply(cube6))
    noisy = Recipe(groups={"race": coarse_race()}, drop=("sex",), k=10, rho=1.0).pipeline(seed=4).apply(cube6)
    hand = Pipeline(Generalize(merge=RACE_COARSE, drop=("sex",)), DiscreteGaussian(1.0, 3, seed=4), Suppress(10)).apply(
        cube6
    )
    assert np.array_equal(np.nan_to_num(noisy.shown), np.nan_to_num(hand.shown))
    assert Recipe(k=10).pipeline().generalize is None
    # no threshold: every count published; exact without noise, noisy (all rows shown) with it
    bare = Recipe(k=None).pipeline().apply(cube6)
    assert bare.exact and np.array_equal(bare.lo, cube6.rows) and Recipe(k=None).label() == "no threshold"
    assert not np.isnan(Recipe(k=None, rho=1.0).pipeline(seed=1).apply(cube6).shown).any()
    assert Recipe.from_dict(Recipe(k=None).to_dict()).k is None


def test_score(cube6):
    q = make_queries(cube6)
    base = score(Recipe(k=10), cube6, q)
    assert base["draws"] == 1 and 0 < base["loss"] < 0.5 and base["certain"] > 0 and base["distance"] > 0
    noisy = score(Recipe(k=10, rho=1.0), cube6, q, reps=3)
    assert noisy["draws"] == 3 and noisy["certain"] == 0
    assert score(Recipe(k=10, rho=1.0), cube6, q, reps=3) == noisy  # seeded: reproducible
    assert len(set(noise_seeds(0, 5))) == 5


def test_moves(cube6):
    s = cube6.schema
    ms = moves(Recipe(k=10), s)
    labels = {m.label for m in ms}
    assert {"drop sex", "drop rejection"} <= labels
    assert sum(m.kind == "merge" for m in ms) == 15  # every pair of the 6 race levels
    assert {"k=5", "k=15", "add noise ρ=1"} <= labels
    assert {m.label for m in moves(Recipe(k=5), s) if m.kind == "k"} == {"no threshold", "k=10"}
    assert {m.label for m in moves(Recipe(k=None), s) if m.kind == "k"} == {"k=5"}
    # every move is one valid change away, already normalized
    for m in ms:
        m.recipe.validate(s)
        assert m.recipe == m.recipe.normalized(s) != Recipe(k=10)
    # merged groups can be split; the last two groups are never merged (that is dropping race)
    r = Recipe(groups={"race": [["White"], [x for x in RACES if x != "White"]]}, drop=("sex",), k=K_STEPS[-1], rho=0.05)
    labels = {m.label for m in moves(r, s)}
    assert "restore sex" in labels and any(lab.startswith("split ") for lab in labels)
    assert not any(m.kind == "merge" for m in moves(r, s))
    assert "less noise ρ=0.1" in labels and "no noise" in labels and f"k={K_STEPS[-2]}" in labels
    assert not any(m.kind == "merge" for m in moves(Recipe(), s, mergeable=()))


def test_cli_protect_recipe(tmp_path, capsys):
    cohort = tmp_path / "cohort.csv"
    main(["synth", "-n", "285", "--seed", "2", "--vars", "6", "-o", str(cohort), "--report", str(tmp_path / "s.json")])
    capsys.readouterr()
    rfile = tmp_path / "recipe.yaml"
    rfile.write_text(
        "groups:\n  race:\n    - [White]\n    - [Black or African American]\n"
        "    - [Asian, American Indian or Alaska Native, Native Hawaiian or Other Pacific Islander]\n"
        "    - [cumulus__none]\ndrop: [sex]\nk: 10\nrho: 1.0\n"
    )
    main(["protect", str(cohort), "-o", str(tmp_path / "out.csv"), "--recipe", str(rfile), "--seed", "1", "--audit"])
    rep = json.loads(capsys.readouterr().out)
    assert rep["provenance"]["parameters"]["drop"] == ["sex"] and rep["audit"]["threat"] == "dp"
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"drop": ["height"]}))
    with pytest.raises(SystemExit):
        main(["protect", str(cohort), "-o", str(tmp_path / "x.csv"), "--recipe", str(bad)])
    with pytest.raises(SystemExit):
        main(["protect", str(cohort), "-o", str(tmp_path / "x.csv"), "--recipe", str(rfile), "--k", "5"])
