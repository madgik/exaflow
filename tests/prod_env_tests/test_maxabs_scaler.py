"""HTTP integration of max-absolute derived outputs with downstream Describe."""

import pytest
import requests

from tests.prod_env_tests import analysis_url
from tests.prod_env_tests import preprocessing_specifications_url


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
        "name": "maxabs_scaler",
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


def test_maxabs_scaler_public_specification():
    response = requests.get(preprocessing_specifications_url, timeout=10)
    response.raise_for_status()
    spec = next(item for item in response.json() if item["name"] == "maxabs_scaler")
    assert spec["required_preprocessing"] == ["missing_values_handler"]
    assert set(spec["parameters"]) == {"new_column_names"}
    assert spec["variables"]["required"]
    assert spec["variables"]["requires_all"] is False
    assert spec["variables"]["min_count"] == 1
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
def test_maxabs_scaler_preserves_sources_and_exposes_pooled_outputs(datasets, sources):
    names = [f"maxabs_{index}" for index in range(len(sources))]
    baseline = requests.post(
        analysis_url, json=payload(sources, datasets=datasets), timeout=(5, 120)
    )
    assert baseline.status_code == 200, baseline.text
    response = requests.post(
        analysis_url,
        json=payload(
            sources, steps=[step(sources, names)], outputs=names, datasets=datasets
        ),
        timeout=(5, 120),
    )
    assert response.status_code == 200, response.text
    for source, name in zip(sources, names):
        expected = stats(baseline.json(), source)
        original = stats(response.json(), source)
        derived = stats(response.json(), name)
        for key in ("num_dtps", "num_na", "num_total", "mean", "std", "min", "max"):
            assert original[key] == pytest.approx(expected[key])
        scale = max(abs(expected["min"]), abs(expected["max"])) or 1
        for key in ("mean", "std", "min", "max"):
            assert derived[key] == pytest.approx(expected[key] / scale, abs=1e-10)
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
        {"feature_range": [0, 1]},
    ],
)
def test_maxabs_scaler_invalid_request_then_valid_request_succeeds(overrides):
    sources = ["lefthippocampus", "righthippocampus"]
    entry = step(
        **{
            "variables": [sources[0]],
            "new_column_names": ["maxabs_output"],
            **overrides,
        }
    )
    response = requests.post(
        analysis_url, json=payload(sources, steps=[entry]), timeout=(5, 60)
    )
    assert response.status_code == 460, response.text
    valid = requests.post(
        analysis_url,
        json=payload(
            sources,
            steps=[step([sources[0]], ["maxabs_output"])],
            outputs=["maxabs_output"],
        ),
        timeout=(5, 120),
    )
    assert valid.status_code == 200, valid.text
