import json
from pathlib import Path

import pytest

from tests.prod_env_tests.analysis_client import analysis_request
from tests.prod_env_tests.analysis_client import assert_failure
from tests.prod_env_tests.analysis_client import parse_response

input_file = Path(__file__).parent / "input" / "kmeans_input.json"


def get_test_inputs():
    with input_file.open() as f:
        return json.load(f)["test_cases"]


@pytest.fixture
def hippocampus_payload():
    return next(case for case in get_test_inputs() if case["test_case_num"] == 0)


@pytest.mark.parametrize("test_input", get_test_inputs())
def test_kmeans(test_input):
    response = analysis_request("kmeans", test_input)
    result = parse_response(response)

    # this test only ensures that the algorithm runs smoothly without errors
    assert result


def test_kmeans_reporting_returns_privacy_safe_report(hippocampus_payload):
    response = analysis_request("kmeans", hippocampus_payload)
    result = parse_response(response)

    assert result["result_type"] == "privacy_safe_cluster_report"
    assert result["k_selection"] == "manual"
    assert result["selected_k"] == 2
    assert result["center_definition"]
    assert result["privacy_note"]
    assert result["limitations"]
    clusters = result["clusters"]
    assert len(clusters) == 2
    assert all(not cluster["size_interval"].startswith("<") for cluster in clusters)
    assert result["reusable_preprocessing"]["centers"] == {
        cluster["cluster_id"]: cluster["center"] for cluster in clusters
    }


def test_manual_kmeans_rejects_small_clusters_without_exporting_centers(
    hippocampus_payload,
):
    # This hippocampus fit contains a singleton with the fixed seed.
    hippocampus_payload["algorithm"]["parameters"]["k"] = 4

    response = analysis_request("kmeans", hippocampus_payload)

    message = assert_failure(response, "BadUserInput")
    assert "minimum cohort size" in message
    assert '"clusters"' not in message
    assert '"reusable_preprocessing"' not in message


def test_kmeans_elbow_excludes_ineligible_candidates(hippocampus_payload):
    hippocampus_payload["algorithm"]["parameters"].update(
        k_selection="elbow", k_min=2, k_max=4
    )

    response = analysis_request("kmeans", hippocampus_payload)
    result = parse_response(response)

    assert result["result_type"] == "privacy_safe_cluster_report"
    assert result["k_selection"] == "elbow"
    assert result["selected_k"] == 2
    assert result["elbow"]["k_min"] == 2
    assert result["elbow"]["k_max"] == 4
    assert result["elbow"]["selected_k"] == result["selected_k"]
    assert set(result["elbow"]["inertia_by_k"]) == {"2"}
    assert "excluded" in result["elbow"]["warning"]
