import pandas as pd
import pytest
from google.protobuf.json_format import MessageToDict
from google.protobuf.json_format import ParseDict
from pydantic import SecretBytes

from exaflow.algorithms.exareme3.cluster.kmeans import KMeansReusablePreprocessing
from exaflow.algorithms.exareme3.cluster.kmeans import (
    build_kmeans_preprocessing_parameters,
)
from exaflow.algorithms.exareme3.cluster.kmeans import make_kmeans_input_fingerprint
from exaflow.algorithms.exareme3.cluster.kmeans import sign_kmeans_replay
from exaflow.algorithms.exareme3.cluster.kmeans_cluster_creator import (
    KMeansClusterCreator,
)
from exaflow.algorithms.exareme3.linear_model.linear_regression import local_step
from exaflow.algorithms.utils.inputdata_utils import Inputdata
from exaflow.controller import config as controller_config
from exaflow.protos.worker import worker_pb2
from exaflow.worker.exareme3.udf import udf_service
from exaflow.worker_communication import BadUserInput
from tests.standalone_tests.fedloom.utils.dummy_agg_client import DummyAggClient


def _inputdata():
    return Inputdata(data_model="dm:0.1", datasets=["dataset"], variables=["x", "y"])


def _reusable():
    reusable = KMeansReusablePreprocessing.model_validate(
        {
            "signature": "",
            "enumeration_prefix": "cluster_",
            "preprocessing_name": "kmeans_cluster_creator",
            "cluster_variables": ["x", "y"],
            "centers": {
                "cluster_1": {"x": 0.0, "y": 0.0},
                "cluster_2": {"x": 10.0, "y": 10.0},
            },
            "source_context": {
                "data_model": "dm:0.1",
                "datasets": ["dataset"],
                "input_fingerprint": make_kmeans_input_fingerprint(
                    data_model="dm:0.1",
                    datasets=["dataset"],
                    filters=None,
                    feature_names=["x", "y"],
                ),
            },
            "available_outputs": [
                {
                    "output_mode": "full",
                    "semantic_operation": "all_clusters",
                    "variable_type": "nominal",
                    "number_of_variables": 1,
                    "eligible_roles": ["predictor"],
                    "cardinality": 2,
                    "selection_rule": "all clusters",
                }
            ],
            "cluster_choices": [
                {"cluster_id": "cluster_1", "label": "Cluster 1"},
                {"cluster_id": "cluster_2", "label": "Cluster 2"},
            ],
        }
    )
    reusable.signature = sign_kmeans_replay(reusable.model_dump(mode="json"))
    return reusable


def test_reusable_contract_stores_centers_and_no_random_replay_parameters():
    reusable = _reusable()

    assert reusable.cluster_variables == ["x", "y"]
    assert reusable.centers["cluster_2"] == {"x": 10.0, "y": 10.0}
    assert not hasattr(reusable, "base_parameters")


def test_reusable_contract_builds_full_creator_parameters():
    parameters = build_kmeans_preprocessing_parameters(
        _reusable(),
        new_column_names=["cluster"],
    )

    assert parameters == {
        "new_column_names": ["cluster"],
        "k": 2,
        "enumeration_prefix": "cluster_",
        "reusable_preprocessing": _reusable().model_dump(),
    }


def test_reusable_parameters_replay_same_assignments():
    creator = KMeansClusterCreator(
        variables=["x", "y"],
        params=build_kmeans_preprocessing_parameters(
            _reusable(), new_column_names=["cluster"]
        ),
    )
    creator.validate_params(inputdata=_inputdata(), metadata={})
    transformed = creator.transform_data(
        data=pd.DataFrame({"x": [0.0, 9.0], "y": [1.0, 10.0]})
    )

    assert creator.check_min_rows is False
    assert transformed["cluster"].tolist() == ["cluster_1", "cluster_2"]


def test_reusable_parameters_replay_after_worker_protobuf_round_trip(monkeypatch):
    monkeypatch.setattr(udf_service.worker_config.privacy, "minimum_row_count", 10)
    parameters = build_kmeans_preprocessing_parameters(
        _reusable(), new_column_names=["cluster"]
    )
    request = worker_pb2.RunUdfRequest()
    ParseDict(
        {
            "preprocessing": [
                {
                    "name": "kmeans_cluster_creator",
                    "variables": ["x", "y"],
                    "parameters": parameters,
                }
            ]
        },
        request.system_args,
    )
    system_args = MessageToDict(request.system_args)
    transported_parameters = system_args["preprocessing"][0]["parameters"]
    assert type(transported_parameters["k"]) is float

    KMeansClusterCreator(
        variables=["x", "y"], params=transported_parameters
    ).validate_params(
        inputdata=Inputdata(
            data_model="dm:0.1", datasets=["dataset"], variables=["x", "y", "outcome"]
        ),
        metadata={},
    )
    # Controller verification is complete; workers must not need the key.
    monkeypatch.setattr(controller_config, "output_signing_key", SecretBytes(b""))

    data, metadata = udf_service._apply_preprocessing_steps_to_data_and_metadata(
        data=pd.DataFrame(
            {
                "x": [0.0] * 12 + [10.0] * 12,
                "y": [0.0] * 12 + [10.0] * 12,
                "outcome": list(range(24)),
            }
        ),
        metadata={},
        preprocessing=system_args["preprocessing"],
        agg_client=DummyAggClient(),
    )
    assert data["cluster"].tolist() == ["cluster_1"] * 12 + ["cluster_2"] * 12
    assert metadata["cluster"]["enumerations"] == {
        "cluster_1": "cluster_1",
        "cluster_2": "cluster_2",
    }
    result = local_step(
        agg_client=DummyAggClient(),
        data=data,
        y_var="outcome",
        x_vars=["cluster"],
        categorical_vars=["cluster"],
        numerical_vars=[],
    )
    assert result["n_obs"] == 24
    assert result["coefficients"] == pytest.approx([5.5, 12.0])


@pytest.mark.parametrize(
    "change", ["coordinate", "feature_order", "data_model", "datasets", "filters"]
)
def test_reusable_signature_rejects_tampering_with_recomputed_fingerprint(change):
    payload = _reusable().model_dump(mode="json")
    current = _inputdata()
    if change == "coordinate":
        payload["centers"]["cluster_1"]["x"] += 0.1
    elif change == "feature_order":
        payload["cluster_variables"].reverse()
    elif change in {"data_model", "datasets"}:
        value = "other:1" if change == "data_model" else ["other"]
        current = current.model_copy(update={change: value})
        payload["source_context"][change] = value
    else:
        current = current.model_copy(
            update={"filters": {"condition": "AND", "rules": []}}
        )
    payload["source_context"]["input_fingerprint"] = make_kmeans_input_fingerprint(
        data_model=current.data_model,
        datasets=current.datasets,
        filters=current.filters,
        feature_names=payload["cluster_variables"],
    )
    parameters = build_kmeans_preprocessing_parameters(
        KMeansReusablePreprocessing.model_validate(payload), new_column_names=["group"]
    )
    with pytest.raises(BadUserInput, match="signature"):
        KMeansClusterCreator(variables=["x", "y"], params=parameters).validate_params(
            inputdata=current, metadata={}
        )


@pytest.mark.parametrize("signature", [None, "a" * 64])
def test_reusable_rejects_missing_or_forged_signature(signature):
    parameters = build_kmeans_preprocessing_parameters(
        _reusable(), new_column_names=["group"]
    )
    payload = parameters["reusable_preprocessing"]
    if signature is None:
        payload.pop("signature")
    else:
        payload["signature"] = signature
    with pytest.raises(BadUserInput, match="signature|replay payload"):
        KMeansClusterCreator(variables=["x", "y"], params=parameters).validate_params(
            inputdata=_inputdata(), metadata={}
        )


def test_reusable_signature_survives_json_order_and_zero_representation():
    payload = _reusable().model_dump(mode="json")
    payload["centers"] = {
        key: dict(reversed(list(center.items())))
        for key, center in reversed(list(payload["centers"].items()))
    }
    payload["centers"]["cluster_1"]["x"] = -0.0
    payload["centers"]["cluster_1"]["y"] = 0
    parameters = build_kmeans_preprocessing_parameters(
        KMeansReusablePreprocessing.model_validate(payload),
        new_column_names=["renamed"],
    )
    KMeansClusterCreator(variables=["x", "y"], params=parameters).validate_params(
        inputdata=_inputdata(), metadata={}
    )
