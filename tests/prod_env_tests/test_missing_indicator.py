"""HTTP visibility and fixed output width for numerical/categorical indicators."""

import numpy as np
import pytest
import requests

from tests.prod_env_tests import preprocessing_specifications_url
from tests.prod_env_tests.missing_value_helpers import payload
from tests.prod_env_tests.missing_value_helpers import post
from tests.prod_env_tests.missing_value_helpers import stats
from tests.prod_env_tests.missing_value_helpers import step
from tests.prod_env_tests.missing_value_helpers import values


def test_missing_indicator_public_specification():
    response = requests.get(preprocessing_specifications_url, timeout=10)
    response.raise_for_status()
    spec = next(item for item in response.json() if item["name"] == "missing_indicator")
    assert set(spec["parameters"]) == {"source_variables", "new_column_names"}
    column = spec["outputs"]["columns"][0]
    assert column["type"] == "int" and column["stattype"] == "numerical"
    assert column["column_count_param"] == "source_variables"


@pytest.mark.parametrize(
    "datasets", [["edsd0"], ["edsd0", "edsd1", "edsd2", "edsd3"], ["edsd0", "ppmi0"]]
)
@pytest.mark.parametrize(
    "sources",
    [
        ["subjectageyears"],
        ["ppmicategory", "subjectageyears"],
        ["apoe4", "subjectageyears", "gender"],
    ],
)
def test_all_sources_have_ordered_integer_indicators(datasets, sources):
    outputs = [f"missing_{i}" for i in range(len(sources))]
    response = post(
        payload(
            [step("missing_indicator", sources, outputs)],
            sources,
            sources + outputs,
            datasets,
        )
    )
    assert response.status_code == 200, response.text
    for source, output in zip(sources, outputs):
        data = values(tuple(datasets), source, True)
        expected = data.isna().to_numpy(dtype=int)
        actual = stats(response.json(), output)
        assert actual["num_dtps"] == len(data) and actual["num_na"] == 0
        assert actual["mean"] == pytest.approx(np.mean(expected))
        assert actual["min"] == int(expected.min()) and actual["max"] == int(
            expected.max()
        )
        assert actual["std"] == pytest.approx(np.std(expected, ddof=1))


def test_indicator_can_precede_imputation_and_refer_to_derived_outputs():
    sources = ["subjectageyears"]
    steps = [
        step("missing_indicator", sources, ["age_was_missing"]),
        step("simple_imputer", sources, ["age_filled"]),
        step("missing_indicator", ["age_filled"], ["age_is_missing"]),
    ]
    response = post(
        payload(
            steps,
            sources,
            [*sources, "age_was_missing", "age_filled", "age_is_missing"],
            ["edsd0", "edsd1", "edsd2", "edsd3"],
        )
    )
    assert response.status_code == 200, response.text
    assert stats(response.json(), "age_was_missing")["mean"] > 0
    assert stats(response.json(), "age_is_missing")["max"] == 0
    assert stats(response.json(), "age_filled")["num_na"] == 0


@pytest.mark.parametrize(
    "settings",
    [
        {"new_column_names": ["a", "b"]},
        {"new_column_names": [" "]},
        {
            "source_variables": ["gender", "subjectageyears"],
            "new_column_names": ["same", "same"],
        },
        {"recipe": {}},
    ],
)
def test_invalid_indicator_contract_is_rejected(settings):
    params = {
        "source_variables": ["subjectageyears"],
        "new_column_names": ["missing_age"],
        **settings,
    }
    response = post(
        payload(
            [{"name": "missing_indicator", "parameters": params}],
            ["subjectageyears", "gender"],
            ["subjectageyears"],
            ["edsd0"],
        )
    )
    assert response.status_code == 460, response.text


def test_globally_empty_input_has_declared_outputs_without_fitting_failure():
    request = payload(
        [step("missing_indicator", ["subjectageyears"], ["missing_age"])],
        ["subjectageyears"],
        ["subjectageyears", "missing_age"],
        ["edsd0"],
    )
    request["inputdata"]["filters"] = {
        "condition": "AND",
        "rules": [
            {
                "id": "subjectageyears",
                "field": "subjectageyears",
                "type": "int",
                "input": "number",
                "operator": "between",
                "value": [1000000, 1000001],
            }
        ],
    }
    response = post(request)
    assert response.status_code == 200, response.text
    assert stats(response.json(), "subjectageyears") is None
    assert stats(response.json(), "missing_age") is None
