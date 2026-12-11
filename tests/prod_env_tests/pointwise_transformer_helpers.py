"""Fixture-based references shared by the three pointwise HTTP test modules."""

import csv
from pathlib import Path

import numpy as np
import pytest
import requests

from tests.algorithm_validation_tests.exareme3.helpers import (
    build_analysis_request_payload,
)
from tests.prod_env_tests import analysis_url
from tests.prod_env_tests import preprocessing_specifications_url

SOURCE = "lefthippocampus"


def step(name, sources, outputs):
    return {
        "name": name,
        "parameters": {"source_variables": sources, "new_column_names": outputs},
    }


def payload(sources, steps, outputs, datasets):
    request = {
        "inputdata": {
            "data_model": "dementia:0.1",
            "datasets": datasets,
            "variables": sources,
            "filters": None,
        },
        "preprocessing": [
            {
                "name": "missing_values_handler",
                "parameters": {"strategies": {source: "drop" for source in sources}},
            },
            *steps,
        ],
        "algorithm": {
            "x": [],
            "y": sources + outputs,
            "parameters": {},
        },
    }
    return build_analysis_request_payload("describe", request, drop_na=False)


def stats(result, variable):
    records = [
        record
        for record in result["featurewise"]
        if record["variable"] == variable and record["dataset"] == "all datasets"
    ]
    assert len(records) == 1 and records[0]["data"] is not None
    return records[0]["data"]


def fixture_values(sources, datasets):
    rows = []
    directory = Path(__file__).parents[1] / "test_data" / "dementia_v_0_1"
    for dataset in datasets:
        with (directory / f"{dataset}.csv").open(
            newline="", encoding="utf-8"
        ) as stream:
            rows.extend(
                [
                    [
                        float(row[source]) if row[source] else np.nan
                        for source in sources
                    ]
                    for row in csv.DictReader(stream)
                ]
            )
    return np.asarray(rows, dtype=float)


def assert_public_specification(name):
    response = requests.get(preprocessing_specifications_url, timeout=10)
    response.raise_for_status()
    spec = next(item for item in response.json() if item["name"] == name)
    assert set(spec["parameters"]) == {"source_variables", "new_column_names"}
    assert spec["parameters"]["source_variables"]["multiple"]
    assert spec["required_preprocessing"] == ["missing_values_handler"]
    assert spec["outputs"]["columns"][0]["column_count_param"] == "source_variables"
    assert spec["outputs"]["columns"][0]["type"] == "real"


def assert_transformed_outputs(name, operation, sources, datasets, *, centered=False):
    names = [f"pointwise_{index}" for index in range(len(sources))]
    raw = fixture_values(sources, datasets)
    raw = raw[~np.isnan(raw).any(axis=1)]
    values = raw
    steps = []
    selected = sources
    if centered:
        selected = [f"centered_{index}" for index in range(len(sources))]
        steps.append(step("standard_scaler", sources, selected))
        values = (raw - raw.mean(axis=0)) / raw.std(axis=0)
    steps.append(step(name, selected, names))
    expected = operation(values)
    baseline = requests.post(
        analysis_url, json=payload(sources, [], [], datasets), timeout=(5, 120)
    )
    assert baseline.status_code == 200, baseline.text
    response = requests.post(
        analysis_url, json=payload(sources, steps, names, datasets), timeout=(5, 120)
    )
    assert response.status_code == 200, response.text
    for index, (source, output) in enumerate(zip(sources, names)):
        original = stats(response.json(), source)
        before = stats(baseline.json(), source)
        actual = stats(response.json(), output)
        for key in ("num_dtps", "num_na", "num_total", "mean", "std", "min", "max"):
            assert original[key] == pytest.approx(before[key])
        observed = expected[:, index][~np.isnan(expected[:, index])]
        assert actual["num_dtps"] == len(observed)
        assert actual["num_na"] == np.isnan(expected[:, index]).sum()
        assert actual["num_total"] == len(expected)
        for key, value in [
            ("mean", observed.mean()),
            ("std", observed.std(ddof=1)),
            ("min", observed.min()),
            ("max", observed.max()),
        ]:
            assert actual[key] == pytest.approx(value, rel=1e-9, abs=1e-10)


def assert_invalid_contract_then_valid(name, selected, overrides):
    sources = [SOURCE, "righthippocampus"]
    entry = step(name, selected, ["derived"])
    entry["parameters"].update(overrides)
    response = requests.post(
        analysis_url, json=payload(sources, [entry], [], ["edsd0"]), timeout=(5, 60)
    )
    assert response.status_code == 460, response.text
    valid = requests.post(
        analysis_url,
        json=payload(
            sources, [step(name, [SOURCE], ["derived"])], ["derived"], ["edsd0"]
        ),
        timeout=(5, 120),
    )
    assert valid.status_code == 200, valid.text


def assert_negative_domain_failure_then_valid(name, datasets):
    entries = [
        step("standard_scaler", [SOURCE], ["centered"]),
        step(name, ["centered"], ["derived"]),
    ]
    response = requests.post(
        analysis_url,
        json=payload([SOURCE], entries, ["derived"], datasets),
        timeout=(5, 120),
    )
    assert response.status_code == 460, response.text
    assert "nonnegative" in response.text
    valid = requests.post(
        analysis_url,
        json=payload(
            [SOURCE], [step(name, [SOURCE], ["derived"])], ["derived"], datasets
        ),
        timeout=(5, 120),
    )
    assert valid.status_code == 200, valid.text
