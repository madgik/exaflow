"""Expected metrics use independent base-margin training on the EDSD fixtures."""

import json
from pathlib import Path

import pytest
import requests
import yaml

from tests.prod_env_tests import datasets_locations_url
from tests.prod_env_tests.analysis_client import analysis_request
from tests.prod_env_tests.analysis_client import parse_response


def test_xgboost():
    case = json.loads(
        (Path(__file__).parent / "expected/xgboost_expected.json").read_text()
    )["test_cases"][0]
    values = yaml.safe_load(
        (
            Path(__file__).parent / "deployment_configs/kubernetes_values.yaml"
        ).read_text()
    )
    # Allow for routing the request and publishing the reply outside execution.
    reply_timeout = (
        values["flower"]["timeout"] + 2 * values["rabbitmq"]["publish_timeout"]
    )
    response = analysis_request("xgboost", case["input"], reply_timeout=reply_timeout)
    actual = parse_response(response)
    expected = case["output"]
    locations = requests.get(datasets_locations_url, timeout=10).json()["dementia:0.1"]
    assert locations["EDSD_1"] == locations["EDSD_3"]
    assert locations["EDSD_2"] == locations["EDSD_4"]
    assert locations["EDSD_1"] != locations["EDSD_2"]
    workers = {
        locations[name]: metrics
        for name, metrics in zip(
            ["EDSD_3", "EDSD_4"], expected["evaluation_by_worker"], strict=True
        )
    }
    assert "auc" not in actual
    for key in ["n_train", "n_evaluation", "rounds_completed", "log_loss"]:
        assert actual[key] == pytest.approx(expected[key], abs=1e-6)
    assert [row["worker_id"] for row in actual["evaluation_by_worker"]] == sorted(
        workers
    )
    for row in actual["evaluation_by_worker"]:
        for key, value in workers[row["worker_id"]].items():
            assert row[key] == pytest.approx(value, abs=1e-6)
