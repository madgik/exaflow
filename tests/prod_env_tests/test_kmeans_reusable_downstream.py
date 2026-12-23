import json
import math
from copy import deepcopy

import pytest

from exaflow.algorithms.exareme3.cluster.kmeans import KMeansReusablePreprocessing
from exaflow.algorithms.exareme3.cluster.kmeans import (
    build_kmeans_preprocessing_parameters,
)
from exaflow.algorithms.exareme3.cluster.kmeans import make_kmeans_input_fingerprint
from tests.prod_env_tests.analysis_client import analysis_request
from tests.prod_env_tests.analysis_client import assert_failure
from tests.prod_env_tests.analysis_client import parse_response

DATA_MODEL = "dementia:0.1"
DATASETS = [f"EDSD_{index}" for index in range(10)]
KMEANS_VARIABLES = ["leftamygdala", "rightamygdala"]
GENERATED_CODE = "kmeans_cluster"


def _inputdata(variables):
    return {
        "data_model": DATA_MODEL,
        "datasets": DATASETS,
        "filters": None,
        "variables": list(dict.fromkeys(variables)),
    }


def _missing_values_step(variables):
    return {
        "name": "missing_values_handler",
        "variables": variables,
        "parameters": {"strategies": {variable: "drop" for variable in variables}},
    }


@pytest.fixture(scope="module")
def creator_parameters():
    # Keep three replay categories using a cohort whose clusters meet the floor.
    reporter_payload = {
        "inputdata": _inputdata(KMEANS_VARIABLES),
        "preprocessing": [_missing_values_step(KMEANS_VARIABLES)],
        "algorithm": {
            "x": None,
            "y": KMEANS_VARIABLES,
            "parameters": {
                "k_selection": "manual",
                "k": 3,
                "tol": 0.0001,
                "maxiter": 100,
            },
        },
    }
    report = parse_response(analysis_request("kmeans", reporter_payload, drop_na=False))
    reusable = KMeansReusablePreprocessing.model_validate(
        json.loads(json.dumps(report["reusable_preprocessing"]))
    )
    assert list(reusable.centers) == ["cluster_1", "cluster_2", "cluster_3"]
    assert len(reusable.signature) == 64
    assert [output.output_mode for output in reusable.available_outputs] == ["full"]
    return build_kmeans_preprocessing_parameters(
        reusable, new_column_names=[GENERATED_CODE]
    )


def test_saved_centers_replay_into_logistic_regression(creator_parameters):
    variables = KMEANS_VARIABLES + ["gender"]
    payload = {
        "inputdata": _inputdata(variables),
        "preprocessing": [
            _missing_values_step(variables),
            {
                "name": "kmeans_cluster_creator",
                "variables": KMEANS_VARIABLES,
                "parameters": creator_parameters,
            },
        ],
        "algorithm": {
            "x": [GENERATED_CODE],
            "y": ["gender"],
            "parameters": {"positive_class": 1},
        },
    }

    result = parse_response(
        analysis_request("logistic_regression", payload, drop_na=False)
    )

    assert result["dependent_var"] == "gender"
    assert any(GENERATED_CODE in name for name in result["indep_vars"])
    for value in result["summary"]["coefficients"]:
        assert math.isfinite(float(value))


@pytest.mark.parametrize("tampering", ["center", "feature_order", "unsigned"])
def test_controller_rejects_modified_or_unsigned_replay(creator_parameters, tampering):
    parameters = deepcopy(creator_parameters)
    replay = parameters["reusable_preprocessing"]
    if tampering == "center":
        replay["centers"]["cluster_1"][KMEANS_VARIABLES[0]] += 1.0
    elif tampering == "feature_order":
        replay["cluster_variables"].reverse()
        replay["source_context"]["input_fingerprint"] = make_kmeans_input_fingerprint(
            data_model=DATA_MODEL,
            datasets=replay["source_context"]["datasets"],
            filters=None,
            feature_names=replay["cluster_variables"],
        )
    else:
        replay.pop("signature")
    variables = KMEANS_VARIABLES + ["gender"]
    response = analysis_request(
        "logistic_regression",
        {
            "inputdata": _inputdata(variables),
            "preprocessing": [
                _missing_values_step(variables),
                {
                    "name": "kmeans_cluster_creator",
                    "variables": KMEANS_VARIABLES,
                    "parameters": parameters,
                },
            ],
            "algorithm": {
                "x": [GENERATED_CODE],
                "y": ["gender"],
                "parameters": {"positive_class": 1},
            },
        },
        drop_na=False,
    )
    message = assert_failure(response, "BadUserInput")
    assert '"coefficients"' not in message
    assert "signature" in message or "replay payload" in message
