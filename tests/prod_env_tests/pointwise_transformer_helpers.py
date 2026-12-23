"""Fixture-based references shared by the three pointwise production test modules."""

import csv
from pathlib import Path

import numpy as np
import pytest
import requests

from tests.algorithm_validation_tests.exareme3.helpers import (
    build_analysis_request_payload,
)
from tests.prod_env_tests import preprocessing_specifications_url
from tests.prod_env_tests.analysis_client import assert_failure
from tests.prod_env_tests.analysis_client import parse_response
from tests.prod_env_tests.analysis_client import submit_analysis

SOURCE = "lefthippocampus"


def step(name, sources, outputs):
    return {
        "name": name,
        "variables": sources,
        "parameters": {"new_column_names": outputs},
    }


def payload(sources, steps, outputs, datasets):
    request = {
        "inputdata": {
            "data_model": "dementia:0.1",
            "datasets": datasets,
            "variables": sources,
            "filters": None,
        },
        "preprocessing": steps,
        "algorithm": {
            "x": [],
            "y": sources + outputs,
            "parameters": {},
        },
    }
    return build_analysis_request_payload("describe", request)


def stats(result, variable):
    records = [
        record
        for record in result["featurewise"]
        if record["variable"] == variable and record["dataset"] == "all datasets"
    ]
    assert len(records) == 1 and records[0]["data"] is not None
    return records[0]["data"]


def _dataset_csv_name(dataset: str) -> str:
    if dataset.startswith("EDSD_"):
        return f"edsd{dataset.removeprefix('EDSD_')}"
    return dataset


def fixture_values(sources, datasets):
    rows = []
    directory = Path(__file__).parents[1] / "test_data" / "dementia_v_0_1"
    for dataset in datasets:
        csv_name = _dataset_csv_name(dataset)
        with (directory / f"{csv_name}.csv").open(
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
    assert set(spec["parameters"]) == {"new_column_names"}
    assert spec["variables"]["required"]
    assert spec["required_preprocessing"] == ["missing_values_handler"]
    assert spec["outputs"]["columns"][0]["column_count_from_variables"]
    assert spec["outputs"]["columns"][0]["type"] == "continuous"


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
    baseline = submit_analysis(payload(sources, [], [], datasets))
    baseline = parse_response(baseline)
    response = submit_analysis(payload(sources, steps, names, datasets))
    response = parse_response(response)
    for index, (source, output) in enumerate(zip(sources, names)):
        original = stats(response, source)
        before = stats(baseline, source)
        actual = stats(response, output)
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
    response = submit_analysis(payload(sources, [entry], [], ["EDSD_0"]))
    assert_failure(response, "BadUserInput")
    valid = submit_analysis(
        payload(sources, [step(name, [SOURCE], ["derived"])], ["derived"], ["EDSD_0"])
    )
    parse_response(valid)


def assert_negative_domain_failure_then_valid(name, datasets):
    entries = [
        step("standard_scaler", [SOURCE], ["centered"]),
        step(name, ["centered"], ["derived"]),
    ]
    response = submit_analysis(payload([SOURCE], entries, ["derived"], datasets))
    message = assert_failure(response, "BadUserInput")
    assert "nonnegative" in message
    valid = submit_analysis(
        payload([SOURCE], [step(name, [SOURCE], ["derived"])], ["derived"], datasets)
    )
    parse_response(valid)
