"""Pooled numerical/categorical imputation and source-preserving HTTP outputs."""

from collections import Counter

import numpy as np
import pytest
import requests

from tests.prod_env_tests import preprocessing_specifications_url
from tests.prod_env_tests.missing_value_helpers import enum_codes
from tests.prod_env_tests.missing_value_helpers import payload
from tests.prod_env_tests.missing_value_helpers import post
from tests.prod_env_tests.missing_value_helpers import stats
from tests.prod_env_tests.missing_value_helpers import step
from tests.prod_env_tests.missing_value_helpers import values


def test_simple_imputer_public_specification():
    response = requests.get(preprocessing_specifications_url, timeout=10)
    response.raise_for_status()
    spec = next(item for item in response.json() if item["name"] == "simple_imputer")
    assert set(spec["parameters"]) == {
        "source_variables",
        "new_column_names",
        "strategy",
        "fill_values",
    }
    assert spec["outputs"]["columns"][0]["source_variables_param"] == "source_variables"
    assert spec["outputs"]["columns"][0]["numerical_type"] == "real"


@pytest.mark.parametrize("strategy", ["mean", "median", "constant"])
@pytest.mark.parametrize("datasets", [["edsd0"], ["edsd0", "edsd1", "edsd2", "edsd3"]])
@pytest.mark.parametrize(
    "sources",
    [
        ["subjectageyears"],
        ["lefthippocampus", "subjectageyears"],
        ["rightpallidum", "subjectageyears", "lefthippocampus"],
    ],
)
def test_numerical_references_and_ordered_sources(strategy, datasets, sources):
    names = [f"imputed_{i}" for i in range(len(sources))]
    baseline = post(payload([], sources, sources, datasets))
    assert baseline.status_code == 200, baseline.text
    response = post(
        payload(
            [step("simple_imputer", sources, names, strategy=strategy)],
            sources,
            sources + names,
            datasets,
        )
    )
    assert response.status_code == 200, response.text
    for source, output in zip(sources, names):
        original = stats(baseline.json(), source)
        preserved = stats(response.json(), source)
        actual = stats(response.json(), output)
        for key in ["num_dtps", "num_na", "num_total", "mean", "std", "min", "max"]:
            assert preserved[key] == pytest.approx(original[key])
        data = values(tuple(datasets), source)
        missing = np.isnan(data)
        fill = 0.0 if strategy == "constant" else np.nanmean(data)
        if strategy == "median" and missing.any():
            # A refined histogram estimates an empirical median, not necessarily
            # the midpoint chosen by sklearn on an even-sized sample.
            fill = (actual["mean"] * len(data) - np.nansum(data)) / missing.sum()
            lo, hi = (
                np.nanquantile(data, 0.5, method="lower"),
                np.nanquantile(data, 0.5, method="higher"),
            )
            assert lo - 1e-7 <= fill <= hi + 1e-7
        expected = np.where(missing, fill, data)
        assert actual["num_dtps"] == len(data) and actual["num_na"] == 0
        for key, expected_value in {
            "mean": np.mean(expected),
            "std": np.std(expected, ddof=1),
            "min": np.min(expected),
            "max": np.max(expected),
        }.items():
            assert actual[key] == pytest.approx(expected_value, rel=1e-8, abs=1e-8)


def test_categorical_mode_fills_an_all_missing_site_from_the_other_sites():
    source, output, datasets = "ppmicategory", "category_imputed", ["edsd0", "ppmi0"]
    baseline = post(payload([], [source], [source], datasets))
    assert baseline.status_code == 200, baseline.text
    response = post(
        payload(
            [step("simple_imputer", [source], [output], strategy="most_frequent")],
            [source],
            [source, output],
            datasets,
        )
    )
    assert response.status_code == 200, response.text
    data = values(tuple(datasets), source, True)
    counts = Counter(data.dropna())
    mode = max(enum_codes(source), key=lambda code: counts[code])
    assert data.isna().any() and data.notna().any()
    expected = Counter(data.fillna(mode))
    actual = stats(response.json(), output)
    assert actual["counts"] == dict(expected)
    assert actual["num_na"] == 0 and actual["num_dtps"] == len(data)
    # Existing nominal reporting excludes entirely masked source groups. Compare
    # against the unchanged baseline, not an unsuppressed CSV-level NA count.
    assert stats(response.json(), source) == stats(baseline.json(), source)


def test_mixed_constant_outputs_keep_nominal_enums_and_numeric_default_zero():
    sources, outputs = ["subjectageyears", "apoe4"], ["age_filled", "apoe_filled"]
    datasets = ["edsd0", "edsd1", "edsd2", "edsd3"]
    response = post(
        payload(
            [
                step(
                    "simple_imputer",
                    sources,
                    outputs,
                    strategy="constant",
                    fill_values={"apoe4": "0"},
                )
            ],
            sources,
            sources + outputs,
            datasets,
        )
    )
    assert response.status_code == 200, response.text
    age = values(tuple(datasets), sources[0])
    expected = np.nan_to_num(age, nan=0.0)
    assert stats(response.json(), outputs[0])["mean"] == pytest.approx(
        np.mean(expected)
    )
    categorical = stats(response.json(), outputs[1])
    assert categorical["counts"] == {"0": len(age)} and categorical["num_na"] == 0
    assert stats(response.json(), sources[1]) is None


def test_globally_missing_categorical_fit_failure_releases_next_request():
    response = post(
        payload(
            [
                step(
                    "simple_imputer",
                    ["apoe4"],
                    ["apoe_imputed"],
                    strategy="most_frequent",
                )
            ],
            ["apoe4"],
            ["apoe_imputed"],
            ["edsd0"],
        )
    )
    assert response.status_code == 460, response.text
    assert "no valid observations" in response.text
    following = post(
        payload(
            [
                step(
                    "simple_imputer",
                    ["ppmicategory"],
                    ["category_imputed"],
                    strategy="most_frequent",
                )
            ],
            ["ppmicategory"],
            ["category_imputed"],
            ["edsd0", "ppmi0"],
        )
    )
    assert following.status_code == 200, following.text


@pytest.mark.parametrize(
    "settings",
    [
        {"source_variables": ["gender"], "strategy": "mean"},
        {"strategy": "most_frequent"},
        {"strategy": "unknown"},
        {"new_column_names": ["one", "two"]},
        {"new_column_names": ["subjectageyears"]},
        {"fill_values": {"subjectageyears": 0}},
        {"recipe": {}},
        {"n_variables": 1},
    ],
)
def test_invalid_public_contract(settings):
    params = {
        "source_variables": ["subjectageyears"],
        "new_column_names": ["new_age"],
        **settings,
    }
    response = post(
        payload(
            [{"name": "simple_imputer", "parameters": params}],
            ["subjectageyears", "gender"],
            ["subjectageyears"],
            ["edsd0"],
        )
    )
    assert response.status_code == 460, response.text
