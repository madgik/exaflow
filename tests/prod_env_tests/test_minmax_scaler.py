"""RabbitMQ integration of min-max derived outputs with downstream Describe."""

import pytest
import requests

from tests.prod_env_tests import preprocessing_specifications_url
from tests.prod_env_tests.analysis_client import assert_failure
from tests.prod_env_tests.analysis_client import parse_response
from tests.prod_env_tests.analysis_client import submit_analysis


def payload(sources, *, steps=None, outputs=None, datasets=None):
    return {
        "inputdata": {
            "data_model": "dementia:0.1",
            "datasets": datasets
            if datasets is not None
            else ["EDSD_0", "EDSD_1", "EDSD_2", "EDSD_3"],
            "filters": None,
            "variables": sources,
        },
        "preprocessing": [
            {
                "name": "missing_values_handler",
                "variables": sources,
                "parameters": {"strategies": {source: "drop" for source in sources}},
            },
            *(steps or []),
        ],
        "algorithm": {
            "name": "describe",
            "x": [],
            "y": sources + ([] if outputs is None else outputs),
            "parameters": {},
        },
    }


def step(variables, new_column_names, **parameters):
    return {
        "name": "minmax_scaler",
        "variables": variables,
        "parameters": {
            "new_column_names": new_column_names,
            **parameters,
        },
    }


def stats(result, variable):
    records = [
        record
        for record in result["featurewise"]
        if record["variable"] == variable and record["dataset"] == "all datasets"
    ]
    assert len(records) == 1 and records[0]["data"] is not None
    return records[0]["data"]


def test_minmax_scaler_public_specification():
    response = requests.get(preprocessing_specifications_url, timeout=10)
    response.raise_for_status()
    spec = next(item for item in response.json() if item["name"] == "minmax_scaler")
    assert spec["required_preprocessing"] == ["missing_values_handler"]
    assert set(spec["parameters"]) == {
        "new_column_names",
        "feature_range",
    }
    assert spec["variables"]["required"]
    assert spec["variables"]["requires_all"] is False
    assert spec["variables"]["min_count"] == 1
    assert spec["parameters"]["feature_range"]["default"] == [0, 1]
    assert spec["outputs"]["columns"][0]["column_count_from_variables"]
    assert spec["outputs"]["columns"][0]["type"] == "continuous"


@pytest.mark.parametrize(
    "datasets", [["EDSD_0"], ["EDSD_0", "EDSD_1", "EDSD_2", "EDSD_3"]]
)
@pytest.mark.parametrize(
    "sources",
    [
        ["lefthippocampus"],
        ["righthippocampus", "lefthippocampus"],
        ["leftamygdala", "lefthippocampus", "righthippocampus"],
    ],
)
@pytest.mark.parametrize("bounds", [None, [-2, 3]])
def test_minmax_scaler_preserves_sources_and_exposes_pooled_outputs(
    datasets, sources, bounds
):
    names = [f"minmax_{index}" for index in range(len(sources))]
    baseline = submit_analysis(payload(sources, datasets=datasets))
    baseline = parse_response(baseline)
    options = {} if bounds is None else {"feature_range": bounds}
    response = submit_analysis(
        payload(
            sources,
            steps=[step(sources, names, **options)],
            outputs=names,
            datasets=datasets,
        )
    )
    response = parse_response(response)
    lower, upper = [0, 1] if bounds is None else bounds
    for source, name in zip(sources, names):
        expected = stats(baseline, source)
        original = stats(response, source)
        derived = stats(response, name)
        for key in ("num_dtps", "num_na", "num_total", "mean", "std", "min", "max"):
            assert original[key] == pytest.approx(expected[key])
        scale = (upper - lower) / (expected["max"] - expected["min"] or 1)
        for key in ("mean", "min", "max"):
            assert derived[key] == pytest.approx(
                (expected[key] - expected["min"]) * scale + lower, abs=1e-10
            )
        assert derived["std"] == pytest.approx(expected["std"] * scale)
        assert derived["num_na"] == expected["num_na"]
        assert derived["num_dtps"] == expected["num_dtps"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"new_column_names": ["lefthippocampus"]},
        {"variables": ["lefthippocampus", "righthippocampus"]},
        {
            "variables": ["lefthippocampus", "lefthippocampus"],
            "new_column_names": ["a", "b"],
        },
        {"feature_range": [1, 0]},
        {"feature_range": [0]},
    ],
)
def test_minmax_scaler_invalid_request_then_valid_request_succeeds(overrides):
    sources = ["lefthippocampus", "righthippocampus"]
    entry = step(
        **{
            "variables": [sources[0]],
            "new_column_names": ["minmax_output"],
            **overrides,
        }
    )
    response = submit_analysis(payload(sources, steps=[entry]))
    assert_failure(response, "BadUserInput")
    valid = submit_analysis(
        payload(
            sources,
            steps=[step([sources[0]], ["minmax_output"])],
            outputs=["minmax_output"],
        )
    )
    parse_response(valid)


def test_minmax_scaler_numerical_failure_then_valid_request_succeeds():
    sources = ["lefthippocampus"]
    invalid = step(sources, ["scaled"], feature_range=[-1e308, 1e308])
    response = submit_analysis(payload(sources, steps=[invalid], outputs=["scaled"]))
    message = assert_failure(response, "AnalysisExecutionError")
    assert "finite scaling parameters" in message
    valid = submit_analysis(
        payload(sources, steps=[step(sources, ["scaled"])], outputs=["scaled"])
    )
    parse_response(valid)
