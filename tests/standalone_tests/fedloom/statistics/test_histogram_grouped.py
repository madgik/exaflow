import numpy as np
import pandas as pd
import pytest

from exaflow.algorithms.fedloom.sql.sql import SQL
from exaflow.algorithms.fedloom.statistics.histogram import SimpleHistogram
from exaflow.algorithms.fedloom.utils.aggregators.numpy_aggregator import (
    NumpyAggregator,
)
from tests.standalone_tests.fedloom.utils.federated_algorithm_test import (
    FederatedAlgorithmTest,
)

HIST_DATASETS = [
    {
        "name": "complex_10_elements_3_groups",
        "df": pd.DataFrame(
            {
                "group": ["A", "A", "A", "A", "B", "B", "B", "C", "C", "C"],
                "val": [
                    1.0,
                    1.5,
                    2.0,
                    2.5,  # Group A
                    10.0,
                    15.0,
                    20.0,  # Group B
                    100.0,
                    200.0,
                    300.0,  # Group C
                ],
            }
        ),
        "num_bins": 3,
    }
]


class TestFederatedSQLHistogram(FederatedAlgorithmTest):
    """Test suite for Histogram with Group By, following the TestFederatedSQL pattern."""

    def _split_inputs(self, X, y, n_workers: int):
        """Split dataframe into n_workers parts."""
        parts = np.array_split(np.arange(len(X)), n_workers)
        x_parts = [X.iloc[idx].reset_index(drop=True) for idx in parts]
        y_array = np.asarray(y)
        y_parts = [y_array[idx] for idx in parts]
        return x_parts, y_parts, X, y_array

    def compute_centralized_result(self, X, y, **kwargs):
        """Compute ground truth histograms per group."""
        num_bins = kwargs["num_bins"]
        results = {}
        for group_key, sub in X.groupby("group", sort=True):
            vals = sub["val"].to_numpy(dtype=float)
            min_val = np.nanmin(vals)
            max_val = np.nanmax(vals)
            if min_val == max_val:
                max_val = min_val + 1.0
            counts, edges = np.histogram(vals, bins=num_bins, range=(min_val, max_val))
            results[group_key] = (counts.astype(float), edges)
        return results

    def compute_federated_result(self, X, y, *, agg_client, **kwargs):
        """Compute federated histograms per group using SQL."""
        num_bins = kwargs["num_bins"]
        aggregator = NumpyAggregator(agg_client)
        hist_algo = SimpleHistogram(aggregator)

        def hist_func(x):
            return hist_algo.compute(x, num_bins=num_bins)

        results = (
            SQL(X, aggregator)
            .group_by("group")
            .aggregate("hist", hist_func, "val")
            .run()
        )
        # Convert dataframe to dict {group: (counts, edges)}
        return results.dataframe["hist"].to_dict()

    def compare(self, federated_output, centralized_output, **kwargs):
        """Compare dict of histograms."""
        assert set(federated_output.keys()) == set(centralized_output.keys())
        for key in centralized_output:
            fed_counts, fed_edges = federated_output[key]
            cnt_counts, cnt_edges = centralized_output[key]

            assert np.array_equal(fed_counts, cnt_counts)
            assert np.allclose(fed_edges, cnt_edges, atol=1e-7)

    @pytest.mark.parametrize(
        "dataset", HIST_DATASETS, ids=[d["name"] for d in HIST_DATASETS]
    )
    def test_federated_algorithm_with_one_worker(self, dataset):
        df = dataset["df"]
        self.run_comparison(
            X=df,
            y=np.zeros(len(df), dtype=float),
            n_workers=1,
            num_bins=dataset["num_bins"],
        )

    @pytest.mark.parametrize(
        "dataset", HIST_DATASETS, ids=[d["name"] for d in HIST_DATASETS]
    )
    def test_federated_algorithm_with_multiple_workers(self, dataset):
        df = dataset["df"]
        self.run_comparison(
            X=df,
            y=np.zeros(len(df), dtype=float),
            n_workers=3,
            num_bins=dataset["num_bins"],
        )


def test_histogram_type_dispatch_accepts_cde_type_enum_members():
    """StatType enum members dispatch identically to their string values."""
    from exaflow.algorithms.fedloom.statistics.histogram import GroupedHistogram
    from exaflow.datatypes import StatType
    from tests.standalone_tests.fedloom.utils.dummy_agg_client import DummyAggClient

    data = pd.DataFrame({"y": ["a", "b", "a", "b"], "x": [1.0, 2.0, 3.0, 4.0]})
    enum_metadata = {
        "y": {"type": StatType.NOMINAL},
        "x": {"type": StatType.CONTINUOUS},
    }
    string_metadata = {"y": {"type": "nominal"}, "x": {"type": "continuous"}}
    enum_result = GroupedHistogram(DummyAggClient()).histogram(
        data=data, y_var="y", x_vars=["x"], metadata=enum_metadata, min_row_count=0
    )
    string_result = GroupedHistogram(DummyAggClient()).histogram(
        data=data, y_var="y", x_vars=["x"], metadata=string_metadata, min_row_count=0
    )
    assert enum_result.bins == string_result.bins
    assert enum_result.counts == string_result.counts

    numeric = pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0], "x": [1.0, 2.0, 3.0, 4.0]})
    discrete_metadata = {
        "y": {"type": StatType.DISCRETE},
        "x": {"type": StatType.CONTINUOUS},
    }
    continuous_metadata = {
        "y": {"type": StatType.CONTINUOUS},
        "x": {"type": StatType.CONTINUOUS},
    }
    discrete_result = GroupedHistogram(DummyAggClient()).histogram(
        data=numeric,
        y_var="y",
        x_vars=["x"],
        metadata=discrete_metadata,
        min_row_count=0,
    )
    integer_flag_result = GroupedHistogram(DummyAggClient()).histogram(
        data=numeric,
        y_var="y",
        x_vars=["x"],
        metadata=continuous_metadata,
        min_row_count=0,
        is_integer=True,
    )
    assert discrete_result.bins == integer_flag_result.bins
