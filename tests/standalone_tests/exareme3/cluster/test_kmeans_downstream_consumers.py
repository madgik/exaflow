import pandas as pd

from exaflow.algorithms.exareme3.cluster.kmeans import KMeansReusablePreprocessing
from exaflow.algorithms.exareme3.cluster.kmeans import (
    build_kmeans_preprocessing_parameters,
)
from exaflow.algorithms.exareme3.cluster.kmeans import sign_kmeans_replay
from exaflow.algorithms.exareme3.cluster.kmeans_cluster_creator import (
    KMeansClusterCreator,
)


def test_full_kmeans_column_can_be_consumed_as_categorical_covariate():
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
                "input_fingerprint": "fingerprint",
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
    creator = KMeansClusterCreator(
        variables=reusable.cluster_variables,
        params=build_kmeans_preprocessing_parameters(
            reusable, new_column_names=["cluster"]
        ),
    )

    transformed = creator.transform_data(
        data=pd.DataFrame({"x": [0.0, 9.0], "y": [1.0, 10.0]})
    )

    assert transformed["cluster"].tolist() == ["cluster_1", "cluster_2"]
