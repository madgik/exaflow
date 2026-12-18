import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest

from exaflow.algorithms.fedloom.exceptions import FedErrorReason
from exaflow.algorithms.fedloom.exceptions import FedObservationError
from exaflow.algorithms.fedloom.exceptions import FedStateError
from exaflow.algorithms.fedloom.exceptions import FedTypeError
from exaflow.algorithms.fedloom.exceptions import FedValueError
from exaflow.algorithms.fedloom.statistics.percentile import Percentile
from exaflow.algorithms.fedloom.utils.aggregators.numpy_aggregator import (
    NumpyAggregator,
)
from tests.standalone_tests.fedloom.utils.federated_algorithm_test import (
    FederatedAlgorithmTest,
)
from tests.standalone_tests.fedloom.utils.simulated_agg_client import (
    AggregationCoordinator,
)
from tests.standalone_tests.fedloom.utils.simulated_agg_client import SimulatedAggClient

rng = np.random.default_rng(42)
rng_int = np.random.default_rng(123)

TEST_CASES = [
    {
        "name": "uniform_q10",
        "x": rng.uniform(0, 100, 200).tolist(),
        "q": 0.10,
    },
    {
        "name": "uniform_q50",
        "x": rng.uniform(0, 100, 200).tolist(),
        "q": 0.50,
    },
    {
        "name": "uniform_q90",
        "x": rng.uniform(0, 100, 200).tolist(),
        "q": 0.90,
    },
    {
        "name": "normal_q25",
        "x": rng.normal(50, 15, 300).tolist(),
        "q": 0.25,
    },
    {
        "name": "normal_q75",
        "x": rng.normal(50, 15, 300).tolist(),
        "q": 0.75,
    },
    {
        "name": "exponential_q50",
        "x": rng.exponential(scale=10, size=250).tolist(),
        "q": 0.50,
    },
    {
        "name": "exponential_q95",
        "x": rng.exponential(scale=10, size=250).tolist(),
        "q": 0.95,
    },
    {
        "name": "skewed_right_q75",
        "x": ([1] * 150 + rng.uniform(2, 50, 50).tolist()),
        "q": 0.75,
    },
    {
        "name": "negative_range_q50",
        "x": rng.uniform(-100, -10, 200).tolist(),
        "q": 0.50,
    },
    {
        "name": "mixed_negative_positive_q25",
        "x": rng.uniform(-50, 50, 300).tolist(),
        "q": 0.25,
    },
    {
        "name": "large_range_q90",
        "x": rng.uniform(0, 10000, 500).tolist(),
        "q": 0.90,
    },
    {
        "name": "small_dataset_q50",
        "x": rng.uniform(0, 10, 20).tolist(),
        "q": 0.50,
    },
    {
        "name": "with_nans_q50",
        "x": rng.uniform(0, 100, 100).tolist() + [float("nan")] * 20,
        "q": 0.50,
    },
    {
        "name": "integers_q33",
        "x": list(range(1, 101)),
        "q": 0.33,
    },
    {
        "name": "bimodal_q25",
        "x": rng.normal(20, 5, 150).tolist() + rng.normal(80, 5, 150).tolist(),
        "q": 0.25,
    },
    {
        "name": "bimodal_q75",
        "x": rng.normal(20, 5, 150).tolist() + rng.normal(80, 5, 150).tolist(),
        "q": 0.75,
    },
]

INTEGER_TEST_CASES = [
    {
        "name": "consecutive_q33",
        "x": list(range(1, 101)),
        "q": 0.33,
    },
    {
        "name": "consecutive_q50",
        "x": list(range(1, 101)),
        "q": 0.50,
    },
    {
        "name": "consecutive_q90",
        "x": list(range(1, 101)),
        "q": 0.90,
    },
    {
        "name": "dice_rolls_q50",
        "x": rng_int.integers(1, 7, size=300).tolist(),
        "q": 0.50,
    },
    {
        "name": "ratings_1_5_q25",
        "x": rng_int.integers(1, 6, size=200).tolist(),
        "q": 0.25,
    },
    {
        "name": "ratings_1_5_q75",
        "x": rng_int.integers(1, 6, size=200).tolist(),
        "q": 0.75,
    },
    {
        "name": "age_like_q50",
        "x": rng_int.integers(18, 91, size=500).tolist(),
        "q": 0.50,
    },
    {
        "name": "negative_integers_q50",
        "x": rng_int.integers(-50, 1, size=200).tolist(),
        "q": 0.50,
    },
    {
        "name": "large_range_q75",
        "x": rng_int.integers(0, 10001, size=1000).tolist(),
        "q": 0.75,
    },
    {
        "name": "skewed_count_q90",
        "x": ([1] * 150 + list(range(2, 51))),
        "q": 0.90,
    },
]


@pytest.fixture
def percentile():
    client = SimulatedAggClient(
        worker_id=0, coordinator=AggregationCoordinator(n_workers=1)
    )
    return Percentile(NumpyAggregator(client))


@pytest.mark.parametrize("q", [0.25, 0.5, 0.75])
@pytest.mark.parametrize("partitioned", [False, True])
def test_narrow_refinement_uses_shared_representable_bins(q, partitioned):
    values = np.r_[0.0, 1e12 + np.arange(101) * 0.000125]
    data = pd.Series(np.r_[values, np.nan])
    original = data.copy(deep=True)
    parts = (
        [
            data.iloc[:0].astype(np.float32),
            data.iloc[-1:].astype(np.float32),
            data.iloc[:1].astype(np.float32),
            data.iloc[1:-1],
        ]
        if partitioned
        else [data]
    )
    coordinator = AggregationCoordinator(len(parts))

    def run(worker_id, part):
        algo = Percentile(
            NumpyAggregator(
                SimulatedAggClient(worker_id=worker_id, coordinator=coordinator)
            )
        )
        histogram = algo.simple_hist.compute
        calls = []

        def compute(x, num_bins, *, bounds):
            calls.append((num_bins, bounds))
            return histogram(x, num_bins, bounds=bounds)

        algo.simple_hist.compute = compute
        try:
            return algo.compute(part, q), calls
        except Exception as exc:
            coordinator.abort(exc)
            raise

    with ThreadPoolExecutor(max_workers=len(parts)) as executor:
        futures = [executor.submit(run, i, part) for i, part in enumerate(parts)]
        results = [future.result(timeout=30) for future in futures]

    expected = np.quantile(values, q, method="inverted_cdf")
    for result, calls in results:
        assert result == results[0][0]
        assert calls == results[0][1]
        assert result[0] == pytest.approx(expected, abs=np.spacing(1e12), rel=0)
        assert calls[0][0] == 20
        if q != 0.5:
            assert any(num_bins < 20 for num_bins, _ in calls)
        for num_bins, bounds in calls:
            assert 1 <= num_bins <= 20
            assert np.all(np.diff(np.linspace(*bounds, num_bins + 1)) > 0)
            if np.all(np.diff(np.linspace(*bounds, 21)) > 0):
                assert num_bins == 20
    pd.testing.assert_series_equal(data, original)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("lower", [1e12, -1e12, 0.0])
def test_adjacent_values_preserve_bounds_and_terminal_cdf(percentile, lower, dtype):
    lower = dtype(lower)
    upper = np.nextafter(lower, dtype(np.inf))
    data = pd.Series([lower, upper], dtype=dtype)
    result = percentile.compute(data, 0.75)
    assert result == (upper, 1.0)
    assert percentile.compute(data, 0.0) == (lower, None)
    assert percentile.compute(data, 1.0) == (upper, None)


@pytest.mark.parametrize("dtype, is_integer", [("Int32", True), ("Float64", False)])
def test_percentile_excludes_nullable_missing_values(percentile, dtype, is_integer):
    values = pd.Series([1, 2, pd.NA], dtype=dtype)
    observed = pd.Series([1, 2])

    expected = percentile.compute(observed, 0.75, is_integer=is_integer)

    assert expected is not None
    assert percentile.compute(values, 0.75, is_integer=is_integer) == expected
    assert percentile.compute(values.iloc[[-1]], 0.75, is_integer=is_integer) is None


@pytest.mark.parametrize("phase", ["floating", "integer_initial", "integer_refinement"])
@pytest.mark.parametrize(
    "error",
    [
        FedValueError(FedErrorReason.HISTOGRAM_ARRAY_DIMENSIONS_INVALID),
        FedTypeError(FedErrorReason.NUMPY_ARRAY_REQUIRED),
        FedStateError(FedErrorReason.MODEL_NOT_FITTED),
        FedObservationError(FedErrorReason.DATA_ARRAY_EMPTY),
    ],
    ids=["value", "type", "state", "unrelated_observation"],
)
def test_unrelated_histogram_errors_propagate(percentile, monkeypatch, phase, error):
    histogram = (
        percentile.simple_hist if phase == "floating" else percentile.wilkinson_hist
    )
    original_compute = histogram.compute
    calls = 0

    def compute(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == (2 if phase == "integer_refinement" else 1):
            raise error
        return original_compute(*args, **kwargs)

    monkeypatch.setattr(histogram, "compute", compute)
    with pytest.raises(type(error)) as exc_info:
        percentile.compute(
            pd.Series([0.0, 100.0]),
            0.75,
            num_bins=2,
            is_integer=phase != "floating",
        )
    assert exc_info.value is error


def test_integer_refinement_bounds_failure_retains_approximation(
    percentile, monkeypatch
):
    original_compute = percentile.wilkinson_hist.compute
    calls = 0

    def compute(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise FedValueError(FedErrorReason.HISTOGRAM_FINITE_VALUES_REQUIRED)
        return original_compute(*args, **kwargs)

    monkeypatch.setattr(percentile.wilkinson_hist, "compute", compute)
    result = percentile.compute(
        pd.Series([0.0, 100.0]), 0.75, num_bins=2, is_integer=True
    )
    assert result == (50.0, 0.5)


class TestPercentile(FederatedAlgorithmTest):
    def compute_centralized_result(self, X, y, **kwargs):
        x = np.asarray(X, dtype=float)
        x_clean = x[~np.isnan(x)]
        if len(x_clean) == 0:
            return None
        return float(np.percentile(x_clean, kwargs["q"] * 100))

    def compute_federated_result(self, X, y, *, agg_client, **kwargs):
        aggregator = NumpyAggregator(agg_client)
        algo = Percentile(aggregator)
        return algo.compute(
            pd.Series(X),
            kwargs["q"],
            is_integer=kwargs.get("is_integer", False),
        )

    def compare(self, federated_output, centralized_output, **kwargs):
        value, actual_q = federated_output
        x = np.asarray(kwargs.get("x", []), dtype=float)
        x_clean = x[~np.isnan(x)]
        data_range = float(np.max(x_clean) - np.min(x_clean))
        atol = data_range / 10

        print(
            f"\n[percentile] n={len(x_clean)} atol={atol}\n"
            f"  ({value}, {actual_q}) vs ({centralized_output}, {kwargs['q']})"
        )

        assert value is not None
        assert abs(value - centralized_output) <= atol

    @pytest.mark.parametrize("case", TEST_CASES, ids=[c["name"] for c in TEST_CASES])
    def test_federated_algorithm_with_one_worker(self, case):
        x = np.array(case["x"], dtype=float)
        self.run_comparison(X=x, y=np.zeros(len(x)), n_workers=1, q=case["q"], x=x)

    @pytest.mark.parametrize("case", TEST_CASES, ids=[c["name"] for c in TEST_CASES])
    def test_federated_algorithm_with_multiple_workers(self, case):
        x = np.array(case["x"], dtype=float)
        self.run_comparison(X=x, y=np.zeros(len(x)), n_workers=3, q=case["q"], x=x)

    @pytest.mark.parametrize(
        "case", INTEGER_TEST_CASES, ids=[c["name"] for c in INTEGER_TEST_CASES]
    )
    def test_integer_with_one_worker(self, case):
        x = np.array(case["x"], dtype=int)
        self.run_comparison(
            X=x, y=np.zeros(len(x)), n_workers=1, q=case["q"], x=x, is_integer=True
        )

    @pytest.mark.parametrize(
        "case", INTEGER_TEST_CASES, ids=[c["name"] for c in INTEGER_TEST_CASES]
    )
    def test_integer_with_multiple_workers(self, case):
        x = np.array(case["x"], dtype=int)
        self.run_comparison(
            X=x, y=np.zeros(len(x)), n_workers=3, q=case["q"], x=x, is_integer=True
        )

    @pytest.mark.parametrize("is_integer", [False, True])
    @pytest.mark.parametrize(
        "values",
        [[], [np.nan] * 5, [1.0, 2.0, np.inf], [1.0, 2.0, -np.inf]],
        ids=["empty", "all_nan", "positive_infinity", "negative_infinity"],
    )
    def test_nonfinite_global_bounds_return_none(self, values, is_integer):
        coordinator = AggregationCoordinator(n_workers=1)
        results = [None]
        errors = [None]

        def run(agg_client):
            try:
                aggregator = NumpyAggregator(agg_client)
                algo = Percentile(aggregator)
                results[0] = algo.compute(
                    pd.Series(values, dtype=float), 0.5, is_integer=is_integer
                )
            except Exception as exc:
                errors[0] = exc

        t = threading.Thread(
            target=run,
            args=(SimulatedAggClient(worker_id=0, coordinator=coordinator),),
        )
        t.start()
        t.join()

        if errors[0]:
            raise errors[0]

        assert results[0] is None
