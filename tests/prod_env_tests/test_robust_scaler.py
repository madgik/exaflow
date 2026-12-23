"""RabbitMQ regression tests of robust scaling and downstream derived columns."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests
from sklearn.preprocessing import RobustScaler as ReferenceScaler

from tests.prod_env_tests import preprocessing_specifications_url
from tests.prod_env_tests.analysis_client import assert_failure
from tests.prod_env_tests.analysis_client import parse_response
from tests.prod_env_tests.analysis_client import submit_analysis

SOURCE = "lefthippocampus"
OUTPUT = "hippocampus_robust"


def step(sources=None, names=None, **extra):
    return {
        "name": "robust_scaler",
        "variables": [SOURCE] if sources is None else sources,
        "parameters": {
            "new_column_names": [OUTPUT] if names is None else names,
            **extra,
        },
    }


def payload(steps, sources, outputs, datasets):
    return {
        "inputdata": {
            "data_model": "dementia:0.1",
            "datasets": datasets,
            "filters": None,
            "variables": sources,
        },
        "preprocessing": [
            {
                "name": "missing_values_handler",
                "variables": sources,
                "parameters": {"strategies": {source: "drop" for source in sources}},
            },
            *steps,
        ],
        "algorithm": {"name": "describe", "x": [], "y": outputs, "parameters": {}},
    }


def post(request):
    return submit_analysis(request)


def global_stats(result, variable):
    records = [
        r
        for r in result["featurewise"]
        if r["variable"] == variable and r["dataset"] == "all datasets"
    ]
    assert len(records) == 1 and records[0]["data"] is not None
    return records[0]["data"]


def _dataset_csv_name(dataset: str) -> str:
    if dataset.startswith("EDSD_"):
        return f"edsd{dataset.removeprefix('EDSD_')}"
    return dataset


@lru_cache(maxsize=None)
def fixture_values(datasets, variable):
    root = Path(__file__).parents[1] / "test_data" / "dementia_v_0_1"
    return np.concatenate(
        [
            pd.read_csv(root / f"{_dataset_csv_name(name)}.csv", usecols=[variable])[
                variable
            ].to_numpy(dtype=float)
            for name in datasets
        ]
    )


def test_robust_scaler_public_specification():
    response = requests.get(preprocessing_specifications_url, timeout=10)
    response.raise_for_status()
    spec = next(item for item in response.json() if item["name"] == "robust_scaler")
    assert spec["required_preprocessing"] == ["missing_values_handler"]
    assert spec["variables"]["required"]
    assert spec["variables"]["min_count"] == 1
    assert set(spec["parameters"]) == {"new_column_names"}
    assert spec["outputs"]["columns"][0]["column_count_from_variables"]
    assert spec["outputs"]["columns"][0]["type"] == "continuous"


@pytest.mark.parametrize(
    "datasets", [["EDSD_0"], ["EDSD_0", "EDSD_1", "EDSD_2", "EDSD_3"]]
)
@pytest.mark.parametrize(
    "sources",
    [
        [SOURCE],
        ["righthippocampus", SOURCE],
        ["leftamygdala", SOURCE, "righthippocampus"],
    ],
)
def test_reference_accuracy_sources_preserved_and_outputs_visible(datasets, sources):
    # One-dataset requests can skip workers with no selected rows.
    names = [f"robust_{i}" for i in range(len(sources))]
    baseline = post(payload([], sources, sources, datasets))
    baseline = parse_response(baseline)
    response = post(payload([step(sources, names)], sources, sources + names, datasets))
    response = parse_response(response)
    fixture = np.column_stack(
        [fixture_values(tuple(datasets), source) for source in sources]
    )
    complete_rows = ~np.isnan(fixture).any(axis=1)
    for source, name, valid in zip(sources, names, fixture[complete_rows].T):
        before = global_stats(baseline, source)
        original = global_stats(response, source)
        output = global_stats(response, name)
        for key in ["num_dtps", "num_na", "num_total", "mean", "std", "min", "max"]:
            assert original[key] == pytest.approx(before[key])
        assert output["num_dtps"] == len(valid)
        assert output["num_na"] == 0
        # On these fixtures refinement reaches observed order statistics exactly.
        # Use an independent empirical-CDF reference, not the production scaler.
        q25, median, q75 = np.quantile(valid, [0.25, 0.5, 0.75], method="inverted_cdf")
        reference = (valid - median) / (q75 - q25 if q75 > q25 else 1.0)
        for key, expected in {
            "mean": np.mean(reference),
            "std": np.std(reference, ddof=1),
            "min": np.min(reference),
            "max": np.max(reference),
        }.items():
            assert output[key] == pytest.approx(expected, rel=1e-8, abs=1e-8)
        if len(datasets) > 1:
            # Compare linear-interpolated sklearn quantiles separately on the
            # larger pooled fixture. The 15-row fixture has appreciable rank gaps.
            linear = ReferenceScaler().fit_transform(valid.reshape(-1, 1))[:, 0]
            for key, expected in {
                "mean": np.mean(linear),
                "std": np.std(linear, ddof=1),
                "min": np.min(linear),
                "max": np.max(linear),
            }.items():
                assert output[key] == pytest.approx(expected, rel=0.04, abs=0.04)


@pytest.mark.parametrize(
    "sources,names,extra",
    [
        ([SOURCE], ["one", "two"], {}),
        ([SOURCE, "righthippocampus"], ["one"], {}),
        ([SOURCE, "righthippocampus"], ["one", "two", "three"], {}),
        ([SOURCE, "righthippocampus"], ["same", "same"], {}),
        ([SOURCE], [SOURCE], {}),
        ([SOURCE], [" "], {}),
        ([SOURCE, SOURCE], ["one", "two"], {}),
        ([SOURCE], [OUTPUT], {"recipe": {}}),
        ([SOURCE], [OUTPUT], {"n_variables": 1}),
    ],
)
def test_invalid_public_contract_rejected(sources, names, extra):
    request = payload(
        [step(sources, names, **extra)],
        list(dict.fromkeys(sources)),
        [SOURCE],
        ["EDSD_0"],
    )
    response = post(request)
    assert_failure(response, "BadUserInput")


def test_categorical_reference_is_rejected():
    response = post(
        payload([step(["gender"], [OUTPUT])], ["gender"], ["gender"], ["EDSD_0"])
    )
    message = assert_failure(response, "BadUserInput")
    assert "preprocessing input" in message


def test_empty_population_failure_releases_aggregation_for_next_request():
    values = fixture_values(("EDSD_0",), SOURCE)
    upper = float(np.nanmax(values)) + 1
    request = payload([step()], [SOURCE], [SOURCE, OUTPUT], ["EDSD_0"])
    request["inputdata"]["filters"] = {
        "condition": "AND",
        "rules": [
            {
                "id": SOURCE,
                "field": SOURCE,
                "type": "real",
                "input": "number",
                "operator": "between",
                "value": [upper, upper + 1],
            }
        ],
    }
    response = post(request)
    message = assert_failure(response, "insufficient_data")
    assert "Insufficient data" in message
    following = post(payload([step()], [SOURCE], [SOURCE, OUTPUT], ["EDSD_0"]))
    following = parse_response(following)
    assert global_stats(following, OUTPUT)["num_dtps"] > 1


def test_request_chain_can_use_previous_derived_output():
    request = payload(
        [step(), step([OUTPUT], ["second_robust"])],
        [SOURCE],
        [SOURCE, OUTPUT, "second_robust"],
        ["EDSD_0"],
    )
    response = post(request)
    response = parse_response(response)
    first = global_stats(response, OUTPUT)
    second = global_stats(response, "second_robust")
    for key in ["mean", "std", "min", "max"]:
        assert second[key] == pytest.approx(first[key], rel=0.02, abs=0.02)
