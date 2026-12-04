import numpy as np
import pytest

from countguard import SUBCUBE_8, Cube, Generalize, Pipeline, Suppress, kidney_cohort
from countguard.mechanisms import DiscreteGaussian, workload
from countguard.metrics import accuracy_loss, answer, make_queries, privacy
from countguard.synth import LEVELS


@pytest.fixture(scope="module")
def cube8():
    return Cube.from_records(kidney_cohort(2000, seed=7), SUBCUBE_8, LEVELS)


@pytest.mark.parametrize("rho,order", [(0.1, 3), (1.0, 2), (10.0, 3)])
def test_dp_nonnegative_consistent_and_within_budget(cube8, rho, order):
    rel = DiscreteGaussian(rho, order).apply(cube8)
    assert np.all(rel.shown >= 0) and np.all(rel.cells_est >= 0)
    assert np.array_equal(cube8.A @ rel.cells_est, rel.shown)  # every row = sum of its cells
    assert np.all(np.equal(np.mod(rel.shown, 1), 0))  # integer counts
    assert rel.params["rho_spent"] <= rho * (1 + 1e-9)
    assert rel.params["marginals"] == len(workload(cube8.schema, order))
    assert not rel.exact


def test_risk_definition():
    x = np.array([1, 1, 1, 2, 2, 5, 40, 0, 0])  # n = 52; the six groups of 1-9 hold 12 patients
    p = privacy(x, guess=x.copy(), exact=np.ones_like(x, dtype=bool))
    assert p.risk == pytest.approx(12 / 52) and p.certain == 6  # every small count recovered
    p5 = privacy(x, guess=np.full_like(x, 5))
    assert p5.risk == pytest.approx(5 / 52) and p5.certain == 0  # only the 5-patient group is right; 40 is not small


def test_floored_loss_definition(cube8):
    q = make_queries(cube8)
    assert accuracy_loss(cube8, Pipeline().apply(cube8), q)["loss"] == 0.0  # exact release
    rel = Suppress(10).apply(cube8)
    truth = cube8.rows[q.rows].astype(float)
    err = np.minimum(1, np.abs(answer(rel, q, cube8.schema) - truth) / np.maximum(truth, 10))
    assert accuracy_loss(cube8, rel, q)["loss"] == pytest.approx(err.mean())
    small = truth < 10
    assert small.any() and np.all(err[small] <= 0.4)  # a withheld count (read as 5) costs at most 4/10
    assert np.all(err[~small] == 0)  # counts of 10 or more are published exactly
    worst = Pipeline(Generalize(drop=("sex",))).apply(cube8)  # every sex query answered by an even split
    assert 0 < accuracy_loss(cube8, worst, q)["loss"] <= 1  # each answer costs at most 1
