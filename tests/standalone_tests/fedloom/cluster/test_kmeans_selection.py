from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from exaflow.algorithms.fedloom.cluster.kmeans import KMeans
from exaflow.algorithms.fedloom.cluster.kmeans import KMeansResults
from exaflow.algorithms.fedloom.cluster.kmeans import NoEligibleKMeansModelError
from exaflow.algorithms.fedloom.exceptions import FedError
from tests.standalone_tests.fedloom.utils.simulated_agg_client import (
    AggregationCoordinator,
)
from tests.standalone_tests.fedloom.utils.simulated_agg_client import SimulatedAggClient


def _agg_client():
    coordinator = AggregationCoordinator(n_workers=1)
    return SimulatedAggClient(worker_id=0, coordinator=coordinator)


def test_kmeans_select_k_fits_models_for_k_range_and_keeps_best_model():
    X = np.vstack(
        [
            np.tile(np.array([0.0, 0.0]), (5, 1)),
            np.tile(np.array([5.0, 5.0]), (5, 1)),
            np.tile(np.array([10.0, 10.0]), (5, 1)),
        ]
    )

    selection = KMeans.select_k(
        X,
        k_min=2,
        k_max=4,
        agg_client=_agg_client(),
        random_state=4,
        maxiter=100,
        tol=1e-8,
        feature_names=["age", "crp"],
    )

    assert set(selection.models_by_k) == {2, 3, 4}
    assert set(selection.inertia_by_k) == {2, 3, 4}
    assert selection.selected_k in {2, 3, 4}
    assert isinstance(selection.best_model, KMeansResults)
    assert selection.best_model is selection.models_by_k[selection.selected_k]
    assert selection.best_model.feature_names_ == ["age", "crp"]


def test_kmeans_select_k_inertia_does_not_increase_across_k_range():
    X = np.array([[0.0], [0.1], [5.0], [5.1], [10.0], [10.1]])

    selection = KMeans.select_k(
        X,
        k_min=1,
        k_max=3,
        agg_client=_agg_client(),
        random_state=5,
        maxiter=100,
    )

    inertias = list(selection.inertia_by_k.values())
    assert inertias == sorted(inertias, reverse=True)


def test_kmeans_select_k_rejects_invalid_k_range():
    with pytest.raises(FedError, match="k_min"):
        KMeans.select_k(
            np.array([[1.0]]),
            k_min=0,
            k_max=3,
            agg_client=_agg_client(),
        )

    with pytest.raises(FedError, match="k_max"):
        KMeans.select_k(
            np.array([[1.0]]),
            k_min=3,
            k_max=2,
            agg_client=_agg_client(),
        )


def test_kmeans_select_k_warns_when_elbow_is_ambiguous_with_two_values():
    selection = KMeans.select_k(
        np.array([[0.0], [1.0], [2.0]]),
        k_min=1,
        k_max=2,
        agg_client=_agg_client(),
    )

    assert selection.selected_k == 1
    assert selection.warning == "Elbow selection is ambiguous with two k values."


@pytest.fixture
def three_initializations(monkeypatch):
    # Controlled fits isolate the selection policy from numerical convergence.
    candidates = []
    for init_idx, (counts, inertia) in enumerate(
        [([79, 20, 1], 100.0), ([60, 25, 15], 120.0), ([50, 30, 20], 130.0)]
    ):
        candidates.append(
            {
                "centers": np.array([[0.0], [5.0], [10.0]]),
                "labels": np.repeat(np.arange(3), counts),
                "counts": np.asarray(counts),
                "center_support_counts": np.asarray(counts),
                "cluster_inertia": np.array([inertia, 0.0, 0.0]),
                "inertia": inertia,
                "n_iter": 1,
                "converged": True,
                "init_idx": init_idx,
            }
        )
    monkeypatch.setattr(
        KMeans,
        "_fit_one_initialization",
        lambda self, **kwargs: candidates[kwargs["init_idx"]],
    )
    return candidates


def test_multi_start_keeps_lowest_inertia_eligible_fit(three_initializations):
    result = KMeans(n_clusters=3, init_method="multi_start_random_range", n_init=3).fit(
        np.arange(100).reshape(-1, 1), agg_client=_agg_client(), minimum_cluster_size=10
    )

    assert result.best_init_ == 1
    assert result.inertia_ == 120.0
    assert result.cluster_counts_ == [60, 25, 15]


def test_unfiltered_multi_start_preserves_manual_selection(three_initializations):
    result = KMeans(n_clusters=3, init_method="multi_start_random_range", n_init=3).fit(
        np.arange(100).reshape(-1, 1), agg_client=_agg_client()
    )

    assert result.best_init_ == 0
    assert result.inertia_ == 100.0
    assert not result.meets_minimum_cluster_size(10)


def test_multi_start_rejects_when_all_initializations_are_ineligible(
    three_initializations,
):
    with pytest.raises(NoEligibleKMeansModelError, match="minimum cluster size"):
        KMeans(n_clusters=3, init_method="multi_start_random_range", n_init=3).fit(
            np.arange(100).reshape(-1, 1),
            agg_client=_agg_client(),
            minimum_cluster_size=31,
        )


def test_privacy_uses_centroid_contributors_after_early_stopping(monkeypatch):
    monkeypatch.setattr(
        KMeans,
        "_initialize_centers",
        lambda self, **kwargs: np.array([[0.0], [0.1]]),
    )
    X = np.arange(5, dtype=float).reshape(-1, 1)
    model = KMeans(n_clusters=2, maxiter=1, tol=0)
    result = model.fit(X, agg_client=_agg_client())

    assert result.cluster_counts_ == [2, 3]
    assert result.center_support_counts_ == [1, 4]
    assert not result.meets_minimum_cluster_size(2)
    assert result.n_iter_ == 1

    with pytest.raises(NoEligibleKMeansModelError):
        model.fit(X, agg_client=_agg_client(), minimum_cluster_size=2)


@pytest.mark.parametrize("threshold", [0, -1, 1.5, True])
def test_privacy_threshold_must_be_a_positive_integer(threshold):
    with pytest.raises(FedError, match="minimum_cluster_size"):
        KMeans(n_clusters=1).fit(
            np.array([[0.0], [1.0]]),
            agg_client=_agg_client(),
            minimum_cluster_size=threshold,
        )


def test_privacy_filter_rejects_empty_input():
    with pytest.raises(NoEligibleKMeansModelError):
        KMeans(n_clusters=1).fit(
            np.empty((0, 1)), agg_client=_agg_client(), minimum_cluster_size=2
        )


def test_elbow_omits_ineligible_models_and_their_inertias():
    X = np.array([[0.0], [0.1], [0.2], [10.0], [10.1], [10.2]])
    selection = KMeans.select_k(
        X, k_min=1, k_max=2, agg_client=_agg_client(), minimum_cluster_size=4
    )

    assert selection.selected_k == 1
    assert set(selection.models_by_k) == {1}
    assert set(selection.inertia_by_k) == {1}
    assert "excluded" in selection.warning
    assert selection.best_model.meets_minimum_cluster_size(4)


def test_elbow_fails_when_no_k_is_eligible():
    with pytest.raises(NoEligibleKMeansModelError, match="requested k range"):
        KMeans.select_k(
            np.array([[0.0], [0.1], [10.0], [10.1]]),
            k_min=2,
            k_max=3,
            agg_client=_agg_client(),
            minimum_cluster_size=5,
        )


def test_elbow_does_not_swallow_unrelated_fit_errors():
    with pytest.raises(FedError, match="maxiter"):
        KMeans.select_k(
            np.array([[0.0], [1.0]]),
            k_min=1,
            k_max=2,
            agg_client=_agg_client(),
            minimum_cluster_size=2,
            maxiter=0,
        )


@pytest.fixture
def rounding_boundary_data(monkeypatch):
    centers = np.array([[0.00000045], [0.0000014]])
    monkeypatch.setattr(
        KMeans,
        "_initialize_centers",
        lambda self, **kwargs: (
            centers.copy() if self.n_clusters == 2 else np.array([[0.0000009]])
        ),
    )
    return np.array([0.0000004] * 9 + [0.0000009] + [0.0000014] * 10).reshape(-1, 1)


def test_output_rounding_recomputes_counts_labels_and_inertia(rounding_boundary_data):
    data = rounding_boundary_data
    original = KMeans(n_clusters=2, maxiter=1, tol=0).fit(
        data, agg_client=_agg_client()
    )
    rounded = KMeans(n_clusters=2, maxiter=1, tol=0).fit(
        data, agg_client=_agg_client(), center_decimals=6
    )

    assert original.cluster_counts_ == [10, 10]
    assert original.meets_minimum_cluster_size(10)
    assert rounded.cluster_centers_ == [[0.0], [0.000001]]
    assert rounded.cluster_counts_ == [9, 11]
    assert rounded.center_support_counts_ == original.center_support_counts_ == [10, 10]
    assert not rounded.meets_minimum_cluster_size(10)
    np.testing.assert_array_equal(rounded.labels_, rounded.predict(data))
    centers = np.asarray(rounded.cluster_centers_)
    expected = float(np.sum((data - centers[rounded.labels_]) ** 2))
    np.testing.assert_allclose(rounded.inertia_, expected, rtol=1e-12, atol=0)
    assert rounded.inertia_ == pytest.approx(sum(rounded.cluster_inertia_), abs=0)
    assert rounded.n_iter_ == original.n_iter_ == 1


def test_elbow_omits_models_that_only_fail_after_rounding(rounding_boundary_data):
    selection = KMeans.select_k(
        rounding_boundary_data,
        k_min=1,
        k_max=2,
        agg_client=_agg_client(),
        minimum_cluster_size=10,
        center_decimals=6,
        maxiter=1,
        tol=0,
    )

    assert set(selection.models_by_k) == {1}
    assert set(selection.inertia_by_k) == {1}
    assert selection.selected_k == 1
    assert "excluded" in selection.warning


@pytest.mark.parametrize("decimals", [-1, 16, 1.5, True, np.nan, "6"])
def test_output_rounding_rejects_invalid_precision(decimals):
    with pytest.raises(FedError, match="center_decimals"):
        KMeans(n_clusters=1).fit(
            np.ones((2, 1)), agg_client=_agg_client(), center_decimals=decimals
        )


@pytest.mark.parametrize("data", [np.empty((0, 1)), np.array([[0.0], [10.0]])])
def test_ineligible_fit_retains_the_runtime_owned_client(data):
    client = _agg_client()
    model = KMeans(n_clusters=2)
    with pytest.raises(NoEligibleKMeansModelError):
        model.fit(data, agg_client=client, minimum_cluster_size=3)

    assert model._agg_client is client


def test_rounding_preserves_full_precision_initialization_ranking(monkeypatch):
    data = np.full((20, 1), 0.000000499)

    def fitted_candidate(self, *, X, init_idx, **kwargs):
        center = np.array([[0.00000049 if init_idx == 0 else 0.0000005001]])
        inertia = float(np.sum((X - center) ** 2))
        return {
            "centers": center,
            "labels": np.zeros(len(X), dtype=int),
            "counts": np.array([len(X)]),
            "center_support_counts": np.array([len(X)]),
            "cluster_inertia": np.array([inertia]),
            "inertia": inertia,
            "n_iter": 1,
            "converged": True,
            "init_idx": init_idx,
        }

    monkeypatch.setattr(KMeans, "_fit_one_initialization", fitted_candidate)
    result = KMeans(n_clusters=1, init_method="multi_start_random_range", n_init=2).fit(
        data, agg_client=_agg_client(), center_decimals=6, minimum_cluster_size=10
    )

    assert result.best_init_ == 1
    assert result.cluster_centers_ == [[0.000001]]
    np.testing.assert_allclose(
        result.inertia_, np.sum((data - 0.000001) ** 2), rtol=1e-12, atol=0
    )


def test_rounding_uses_the_same_scalar_rule_as_exported_coordinates():
    # NumPy's vectorized rounding differs from Python's scalar round here.
    data = np.full((2, 1), 16.055)
    result = KMeans(n_clusters=1).fit(data, agg_client=_agg_client(), center_decimals=2)

    assert result.cluster_centers_ == [[round(16.055, 2)]]


def test_rounded_counts_include_all_participants_with_an_empty_partition(
    rounding_boundary_data,
):
    partitions = [
        rounding_boundary_data[:10],
        rounding_boundary_data[10:],
        np.empty((0, 1)),
    ]
    coordinator = AggregationCoordinator(len(partitions))

    def run(worker_id):
        try:
            return KMeans(n_clusters=2, maxiter=1, tol=0).fit(
                partitions[worker_id],
                agg_client=SimulatedAggClient(
                    worker_id=worker_id, coordinator=coordinator
                ),
                center_decimals=6,
            )
        except Exception as exc:
            coordinator.abort(exc)
            raise

    with ThreadPoolExecutor(max_workers=len(partitions)) as executor:
        futures = [
            executor.submit(run, worker_id) for worker_id in range(len(partitions))
        ]
        results = [future.result(timeout=10) for future in futures]

    for data, result in zip(partitions, results):
        assert result.cluster_counts_ == [9, 11]
        assert result.center_support_counts_ == [10, 10]
        np.testing.assert_array_equal(result.labels_, result.predict(data))
    assert results[-1].labels_.size == 0
    assert all(result.inertia_ == results[0].inertia_ for result in results)
