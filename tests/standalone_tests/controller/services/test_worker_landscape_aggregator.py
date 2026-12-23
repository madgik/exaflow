import ipaddress
import logging
from types import SimpleNamespace
from typing import Dict
from typing import List

import dns.resolver
import pytest

from exaflow import AttrDict
from exaflow.controller import DeploymentType
from exaflow.controller import workers_addresses as workers_addresses_module
from exaflow.controller.services.controller import Controller
from exaflow.controller.services.worker_landscape_aggregator import (
    worker_landscape_aggregator as wla_module,
)
from exaflow.controller.services.worker_landscape_aggregator.worker_landscape_aggregator import (
    DataModelMetadata,
)
from exaflow.controller.services.worker_landscape_aggregator.worker_landscape_aggregator import (
    DataModelRegistry,
)
from exaflow.controller.services.worker_landscape_aggregator.worker_landscape_aggregator import (
    DataModelsAttributes,
)
from exaflow.controller.services.worker_landscape_aggregator.worker_landscape_aggregator import (
    DataModelsCDES,
)
from exaflow.controller.services.worker_landscape_aggregator.worker_landscape_aggregator import (
    DataModelsMetadata,
)
from exaflow.controller.services.worker_landscape_aggregator.worker_landscape_aggregator import (
    DataModelsMetadataPerWorker,
)
from exaflow.controller.services.worker_landscape_aggregator.worker_landscape_aggregator import (
    DatasetsLocations,
)
from exaflow.controller.services.worker_landscape_aggregator.worker_landscape_aggregator import (
    WorkerLandscapeAggregator,
)
from exaflow.controller.services.worker_landscape_aggregator.worker_landscape_aggregator import (
    WorkerRegistry,
)
from exaflow.controller.services.worker_landscape_aggregator.worker_landscape_aggregator import (
    _crunch_data_model_registry_data,
)
from exaflow.controller.worker_client.app import WorkerClientConnectionError
from exaflow.controller.worker_client.app import WorkerClientFactory
from exaflow.controller.worker_client.app import WorkerClientTimeoutException
from exaflow.utils import Singleton
from exaflow.worker_communication import CommonDataElement
from exaflow.worker_communication import CommonDataElements
from exaflow.worker_communication import DataModelAttributes
from exaflow.worker_communication import DatasetInfo
from exaflow.worker_communication import DatasetsInfoPerDataModel
from exaflow.worker_communication import WorkerInfo

_AUTO = object()


def _build_dataset_cde(
    enumerations: Dict[int, str],
    min_value: float | None = None,
    max_value: float | None = None,
):
    return CommonDataElement(
        code="dataset",
        label="Dataset",
        type="nominal",
        enumerations=enumerations,
        min=min_value,
        max=max_value,
    )


def _build_metadata(
    dataset_codes: List[int],
    *,
    enumerations=_AUTO,
    tags: List[str] | None = None,
    properties: Dict[str, str] | None = None,
    extra_cdes: Dict[str, CommonDataElement] | None = None,
    attributes=_AUTO,
):
    dataset_infos = [
        DatasetInfo(code=code, label=f"dataset{code}".upper()) for code in dataset_codes
    ]
    if enumerations is _AUTO:
        enumerations = {code: f"dataset{code}".upper() for code in dataset_codes}

    if enumerations is None:
        cdes = None
    else:
        values = {"dataset": _build_dataset_cde(enumerations)}
        if extra_cdes:
            values.update(extra_cdes)
        cdes = CommonDataElements(values=values)

    if attributes is _AUTO:
        attributes = DataModelAttributes(
            tags=tags or [],
            properties=properties or {},
        )

    return DataModelMetadata(
        dataset_infos=dataset_infos,
        cdes=cdes,
        attributes=attributes,
    )


@pytest.fixture
def worker_landscape_aggregator():
    return WorkerLandscapeAggregator(
        logger=logging.getLogger("worker-landscape-tests"),
        update_interval=0,
        tasks_timeout=0,
        deployment_type=DeploymentType.LOCAL,
        workers=AttrDict({}),
    )


@pytest.fixture
def mocked_datasets_locations():
    return DatasetsLocations(
        datasets_locations={
            "tbi:0.1": {
                "dummy_tbi0": "localworker1",
                "dummy_tbi1": "localworker2",
                "dummy_tbi3": "localworker2",
            },
            "dementia:0.1": {
                "ppmi0": "localworker1",
                "ppmi1": "localworker2",
                "ppmi3": "localworker2",
                "edsd0": "localworker1",
                "edsd1": "localworker2",
                "edsd3": "localworker2",
                "desd-synthdata0": "localworker1",
                "desd-synthdata1": "localworker2",
                "desd-synthdata3": "localworker2",
            },
        }
    )


@pytest.fixture
def mocked_data_models_cdes():
    dementia_enums = {1: "PPMI", 2: "EDSD", 3: "DESD-synthdata"}
    tbi_enums = {1: "Dummy TBI"}
    return DataModelsCDES(
        data_models_cdes={
            "dementia:0.1": CommonDataElements(
                values={
                    "dataset": CommonDataElement(
                        code="dataset",
                        label="Dataset",
                        type="nominal",
                        enumerations=dementia_enums,
                    ),
                    "alzheimerbroadcategory": CommonDataElement(
                        code="alzheimerbroadcategory",
                        label="Alzheimer Broad Category",
                        type="nominal",
                        enumerations={
                            1: "Alzheimer’s disease",
                            2: "Cognitively Normal",
                            3: "Other",
                            4: "Mild cognitive impairment",
                        },
                    ),
                    "minimentalstate": CommonDataElement(
                        code="minimentalstate",
                        label="MMSE Total scores",
                        type="discrete",
                        min=0,
                        max=30,
                    ),
                }
            ),
            "tbi:0.1": CommonDataElements(
                values={
                    "dataset": CommonDataElement(
                        code="dataset",
                        label="Dataset",
                        type="nominal",
                        enumerations=tbi_enums,
                    ),
                    "gender_type": CommonDataElement(
                        code="gender_type",
                        label="Gender",
                        type="nominal",
                        enumerations={
                            1: "Male",
                            2: "Female",
                        },
                    ),
                }
            ),
        }
    )


@pytest.fixture
def mocked_data_models_attributes():
    return DataModelsAttributes(
        data_models_attributes={
            "dementia:0.1": DataModelAttributes(
                tags=["dementia"],
                properties={"key": ["value"]},
            ),
            "tbi:0.1": DataModelAttributes(
                tags=["tbi", "longitudinal"],
                properties={"key": ["value"]},
            ),
        }
    )


@pytest.fixture
def mocked_data_model_registry(
    mocked_data_models_cdes,
    mocked_datasets_locations,
    mocked_data_models_attributes,
):
    return DataModelRegistry(
        data_models_cdes=mocked_data_models_cdes,
        datasets_locations=mocked_datasets_locations,
        data_models_attributes=mocked_data_models_attributes,
    )


@pytest.fixture
def mocked_worker_infos():
    return [
        WorkerInfo(
            id="globalworker",
            ip=ipaddress.ip_address("127.0.0.1"),
            port=50000,
        ),
        WorkerInfo(
            id="localworker1",
            ip=ipaddress.ip_address("127.0.0.2"),
            port=50001,
        ),
        WorkerInfo(
            id="localworker2",
            ip=ipaddress.ip_address("127.0.0.3"),
            port=50002,
        ),
        WorkerInfo(
            id="localworker3",
            ip=ipaddress.ip_address("127.0.0.4"),
            port=50003,
        ),
    ]


@pytest.fixture
def mocked_wla(
    worker_landscape_aggregator,
    mocked_worker_infos,
    mocked_data_model_registry,
):
    worker_registry = WorkerRegistry(workers_info=mocked_worker_infos)
    worker_landscape_aggregator._set_new_registries(
        worker_registry=worker_registry,
        data_model_registry=mocked_data_model_registry,
    )
    return worker_landscape_aggregator


def test_get_all_available_datasets_per_data_model(mocked_data_model_registry):
    assert mocked_data_model_registry.get_all_available_datasets_per_data_model() == {
        "tbi:0.1": ["dummy_tbi0", "dummy_tbi1", "dummy_tbi3"],
        "dementia:0.1": [
            "ppmi0",
            "ppmi1",
            "ppmi3",
            "edsd0",
            "edsd1",
            "edsd3",
            "desd-synthdata0",
            "desd-synthdata1",
            "desd-synthdata3",
        ],
    }


def test_data_model_exists(mocked_data_model_registry):
    assert mocked_data_model_registry.data_model_exists("tbi:0.1")
    assert not mocked_data_model_registry.data_model_exists("non-existing")


def test_dataset_exists(mocked_data_model_registry):
    assert mocked_data_model_registry.dataset_exists("tbi:0.1", "dummy_tbi0")
    assert not mocked_data_model_registry.dataset_exists("tbi:0.1", "missing")


def test_get_workers_with_any_of_datasets(mocked_data_model_registry):
    workers = mocked_data_model_registry.get_worker_ids_with_any_of_datasets(
        "tbi:0.1", ["dummy_tbi0", "dummy_tbi1"]
    )
    assert set(workers) == {"localworker1", "localworker2"}


def test_get_worker_specific_datasets(mocked_data_model_registry):
    datasets = mocked_data_model_registry.get_worker_specific_datasets(
        "localworker1", "dementia:0.1", ["edsd0", "ppmi0", "edsd1"]
    )
    assert set(datasets) == {"edsd0", "ppmi0"}


def test_is_longitudinal(mocked_data_model_registry):
    assert mocked_data_model_registry.is_longitudinal("tbi:0.1")
    assert not mocked_data_model_registry.is_longitudinal("dementia:0.1")


def test_get_data_models_attributes(mocked_data_model_registry):
    attributes = mocked_data_model_registry.get_data_models_attributes()
    assert attributes["tbi:0.1"].tags == ["tbi", "longitudinal"]


def test_data_model_registry_empty_initialization():
    data_model_registry = DataModelRegistry()
    assert not data_model_registry.data_models_cdes.data_models_cdes
    assert not data_model_registry.datasets_locations.datasets_locations


def get_parametrization_cases():
    common_case_metadata = DataModelsMetadataPerWorker(
        data_models_metadata_per_worker={
            "localworker1": DataModelsMetadata(
                data_models_metadata={
                    "data_model:1": _build_metadata(
                        [1, 2],
                        tags=["tag1"],
                        properties={"key1": "value1"},
                    ),
                    "data_model:2": _build_metadata(
                        [1],
                        tags=["tag1"],
                        properties={"key1": "value1"},
                    ),
                }
            ),
            "localworker2": DataModelsMetadata(
                data_models_metadata={
                    "data_model:1": _build_metadata(
                        [3, 4],
                        tags=["tag2"],
                        properties={"key2": "value2"},
                    ),
                }
            ),
            "localworker3": DataModelsMetadata(
                data_models_metadata={
                    "data_model:1": _build_metadata(
                        [5, 6],
                        tags=["tag3"],
                        properties={"key3": "value3"},
                    ),
                    "data_model:2": _build_metadata(
                        [2],
                        tags=["tag2"],
                        properties={"key2": "value2"},
                    ),
                }
            ),
        }
    )
    common_case_expected = DataModelRegistry(
        data_models_attributes=DataModelsAttributes(
            data_models_attributes={
                "data_model:1": DataModelAttributes(
                    tags=["tag1", "tag2", "tag3"],
                    properties={
                        "key1": ["value1"],
                        "key2": ["value2"],
                        "key3": ["value3"],
                    },
                ),
                "data_model:2": DataModelAttributes(
                    tags=["tag1", "tag2"],
                    properties={
                        "key1": ["value1"],
                        "key2": ["value2"],
                    },
                ),
            }
        ),
        data_models_cdes=DataModelsCDES(
            data_models_cdes={
                "data_model:1": CommonDataElements(
                    values={
                        "dataset": _build_dataset_cde(
                            {
                                1: "DATASET1",
                                2: "DATASET2",
                                3: "DATASET3",
                                4: "DATASET4",
                                5: "DATASET5",
                                6: "DATASET6",
                            }
                        )
                    }
                ),
                "data_model:2": CommonDataElements(
                    values={
                        "dataset": _build_dataset_cde({1: "DATASET1", 2: "DATASET2"})
                    }
                ),
            }
        ),
        datasets_locations=DatasetsLocations(
            datasets_locations={
                "data_model:1": {
                    "DATASET1": "localworker1",
                    "DATASET2": "localworker1",
                    "DATASET3": "localworker2",
                    "DATASET4": "localworker2",
                    "DATASET5": "localworker3",
                    "DATASET6": "localworker3",
                },
                "data_model:2": {
                    "DATASET1": "localworker1",
                    "DATASET2": "localworker3",
                },
            }
        ),
    )

    none_cdes_metadata = DataModelsMetadataPerWorker(
        data_models_metadata_per_worker={
            "localworker1": DataModelsMetadata(
                data_models_metadata={
                    "data_model:1": _build_metadata(
                        [1, 2],
                        enumerations=None,
                        tags=["tag1"],
                        properties={"key1": "value1"},
                    ),
                    "data_model:2": _build_metadata(
                        [1],
                        tags=["tag1"],
                        properties={"key1": "value1"},
                    ),
                }
            ),
            "localworker2": DataModelsMetadata(
                data_models_metadata={
                    "data_model:1": _build_metadata(
                        [3, 4],
                        tags=["tag2"],
                        properties={"key2": "value2"},
                    ),
                }
            ),
            "localworker3": DataModelsMetadata(
                data_models_metadata={
                    "data_model:1": _build_metadata(
                        [5, 6],
                        tags=["tag3"],
                        properties={"key3": "value3"},
                    ),
                    "data_model:2": _build_metadata(
                        [2],
                        tags=["tag2"],
                        properties={"key2": "value2"},
                    ),
                }
            ),
        }
    )
    none_cdes_expected = DataModelRegistry(
        data_models_attributes=DataModelsAttributes(
            data_models_attributes={
                "data_model:1": DataModelAttributes(
                    tags=["tag2", "tag3"],
                    properties={
                        "key2": ["value2"],
                        "key3": ["value3"],
                    },
                ),
                "data_model:2": DataModelAttributes(
                    tags=["tag1", "tag2"],
                    properties={
                        "key1": ["value1"],
                        "key2": ["value2"],
                    },
                ),
            }
        ),
        data_models_cdes=DataModelsCDES(
            data_models_cdes={
                "data_model:1": CommonDataElements(
                    values={
                        "dataset": _build_dataset_cde(
                            {
                                3: "DATASET3",
                                4: "DATASET4",
                                5: "DATASET5",
                                6: "DATASET6",
                            }
                        )
                    }
                ),
                "data_model:2": CommonDataElements(
                    values={
                        "dataset": _build_dataset_cde({1: "DATASET1", 2: "DATASET2"})
                    }
                ),
            }
        ),
        datasets_locations=DatasetsLocations(
            datasets_locations={
                "data_model:1": {
                    "DATASET3": "localworker2",
                    "DATASET4": "localworker2",
                    "DATASET5": "localworker3",
                    "DATASET6": "localworker3",
                },
                "data_model:2": {
                    "DATASET1": "localworker1",
                    "DATASET2": "localworker3",
                },
            }
        ),
    )

    incompatible_metadata = DataModelsMetadataPerWorker(
        data_models_metadata_per_worker={
            "localworker1": DataModelsMetadata(
                data_models_metadata={
                    "data_model:1": _build_metadata(
                        [1, 2],
                        extra_cdes={
                            "age": CommonDataElement(
                                code="age",
                                label="Age",
                                type="discrete",
                                min=0,
                                max=130,
                            )
                        },
                    ),
                    "data_model:2": _build_metadata([1]),
                }
            ),
            "localworker3": DataModelsMetadata(
                data_models_metadata={
                    "data_model:1": _build_metadata(
                        [5, 6],
                        extra_cdes={
                            "age": CommonDataElement(
                                code="age",
                                label="Age",
                                type="discrete",
                                min=1,
                                max=130,
                            )
                        },
                    ),
                    "data_model:2": _build_metadata([2]),
                }
            ),
        }
    )
    incompatible_expected = DataModelRegistry(
        data_models_attributes=DataModelsAttributes(
            data_models_attributes={
                "data_model:2": DataModelAttributes(
                    tags=[],
                    properties={},
                )
            }
        ),
        data_models_cdes=DataModelsCDES(
            data_models_cdes={
                "data_model:2": CommonDataElements(
                    values={
                        "dataset": _build_dataset_cde({1: "DATASET1", 2: "DATASET2"})
                    }
                )
            }
        ),
        datasets_locations=DatasetsLocations(
            datasets_locations={
                "data_model:2": {
                    "DATASET1": "localworker1",
                    "DATASET2": "localworker3",
                }
            }
        ),
    )

    no_data_model_metadata = DataModelsMetadataPerWorker(
        data_models_metadata_per_worker={
            "localworker1": DataModelsMetadata(data_models_metadata={}),
            "localworker2": DataModelsMetadata(data_models_metadata={}),
        }
    )
    no_data_model_expected = DataModelRegistry(
        data_models_attributes=DataModelsAttributes(data_models_attributes={}),
        data_models_cdes=DataModelsCDES(data_models_cdes={}),
        datasets_locations=DatasetsLocations(datasets_locations={}),
    )

    duplicated_dataset_metadata = DataModelsMetadataPerWorker(
        data_models_metadata_per_worker={
            "localworker1": DataModelsMetadata(
                data_models_metadata={
                    "data_model:2": _build_metadata([1]),
                }
            ),
            "localworker3": DataModelsMetadata(
                data_models_metadata={
                    "data_model:2": _build_metadata([1, 2]),
                }
            ),
        }
    )
    duplicated_dataset_expected = DataModelRegistry(
        data_models_attributes=DataModelsAttributes(
            data_models_attributes={
                "data_model:2": DataModelAttributes(tags=[], properties={})
            }
        ),
        data_models_cdes=DataModelsCDES(
            data_models_cdes={
                "data_model:2": CommonDataElements(
                    values={"dataset": _build_dataset_cde({2: "DATASET2"})}
                )
            }
        ),
        datasets_locations=DatasetsLocations(
            datasets_locations={
                "data_model:2": {
                    "DATASET2": "localworker3",
                }
            }
        ),
    )

    duplicated_tags_metadata = DataModelsMetadataPerWorker(
        data_models_metadata_per_worker={
            "localworker1": DataModelsMetadata(
                data_models_metadata={
                    "data_model:1": _build_metadata(
                        [1, 2],
                        tags=["tag1"],
                        properties={
                            "key1": "value1",
                            "common-key": "different-value1",
                        },
                    ),
                }
            ),
            "localworker2": DataModelsMetadata(
                data_models_metadata={
                    "data_model:1": _build_metadata(
                        [3, 4],
                        tags=["tag2"],
                        properties={
                            "key2": "value2",
                            "common-key": "different-value2",
                        },
                    ),
                }
            ),
            "localworker3": DataModelsMetadata(
                data_models_metadata={
                    "data_model:1": _build_metadata(
                        [5, 6],
                        tags=["tag3"],
                        properties={"key3": "value3"},
                    ),
                }
            ),
        }
    )
    duplicated_tags_expected = DataModelRegistry(
        data_models_attributes=DataModelsAttributes(
            data_models_attributes={
                "data_model:1": DataModelAttributes(
                    tags=["tag1", "tag2", "tag3"],
                    properties={
                        "key1": ["value1"],
                        "key2": ["value2"],
                        "key3": ["value3"],
                        "common-key": [
                            "different-value1",
                            "different-value2",
                        ],
                    },
                ),
            }
        ),
        data_models_cdes=DataModelsCDES(
            data_models_cdes={
                "data_model:1": CommonDataElements(
                    values={
                        "dataset": _build_dataset_cde(
                            {
                                1: "DATASET1",
                                2: "DATASET2",
                                3: "DATASET3",
                                4: "DATASET4",
                                5: "DATASET5",
                                6: "DATASET6",
                            }
                        )
                    }
                )
            }
        ),
        datasets_locations=DatasetsLocations(
            datasets_locations={
                "data_model:1": {
                    "DATASET1": "localworker1",
                    "DATASET2": "localworker1",
                    "DATASET3": "localworker2",
                    "DATASET4": "localworker2",
                    "DATASET5": "localworker3",
                    "DATASET6": "localworker3",
                }
            }
        ),
    )

    return [
        pytest.param(common_case_metadata, common_case_expected, id="common_case"),
        pytest.param(
            none_cdes_metadata,
            none_cdes_expected,
            id="none_cdes_on_data_model_1",
        ),
        pytest.param(
            incompatible_metadata,
            incompatible_expected,
            id="incompatible_cdes_on_data_model1",
        ),
        pytest.param(
            no_data_model_metadata,
            no_data_model_expected,
            id="no_data_model_or_dataset_case",
        ),
        pytest.param(
            duplicated_dataset_metadata,
            duplicated_dataset_expected,
            id="duplicated_dataset1_on_data_model2",
        ),
        pytest.param(
            duplicated_tags_metadata,
            duplicated_tags_expected,
            id="properties_with_common_keys",
        ),
    ]


@pytest.mark.parametrize(
    "data_models_metadata_per_worker,expected_registry",
    get_parametrization_cases(),
)
def test_data_model_registry(
    worker_landscape_aggregator,
    data_models_metadata_per_worker: DataModelsMetadataPerWorker,
    expected_registry: DataModelRegistry,
):
    dmr = _crunch_data_model_registry_data(
        data_models_metadata_per_worker,
        worker_landscape_aggregator._logger,
    )
    assert (
        dmr.data_models_cdes.data_models_cdes
        == expected_registry.data_models_cdes.data_models_cdes
    )
    assert (
        dmr.datasets_locations.datasets_locations
        == expected_registry.datasets_locations.datasets_locations
    )
    assert (
        dmr.data_models_attributes.data_models_attributes
        == expected_registry.data_models_attributes.data_models_attributes
    )


def test_data_model_registry_missing_data_model_attributes(
    worker_landscape_aggregator,
):
    metadata = DataModelsMetadataPerWorker(
        data_models_metadata_per_worker={
            "localworker1": DataModelsMetadata(
                data_models_metadata={
                    "data_model:1": _build_metadata(
                        [1, 2],
                        attributes=None,
                    ),
                    "data_model:2": _build_metadata(
                        [1],
                        tags=["tag1"],
                        properties={"key1": "value1"},
                    ),
                }
            ),
            "localworker2": DataModelsMetadata(
                data_models_metadata={
                    "data_model:1": _build_metadata(
                        [3, 4],
                        tags=["tag2"],
                        properties={"key2": "value2"},
                    ),
                }
            ),
            "localworker3": DataModelsMetadata(
                data_models_metadata={
                    "data_model:1": _build_metadata(
                        [5, 6],
                        tags=["tag3"],
                        properties={"key3": "value3"},
                    ),
                    "data_model:2": _build_metadata(
                        [2],
                        tags=["tag2"],
                        properties={"key2": "value2"},
                    ),
                }
            ),
        }
    )
    dmr = _crunch_data_model_registry_data(
        metadata, worker_landscape_aggregator._logger
    )
    assert "data_model:1" in dmr.data_models_attributes.data_models_attributes
    assert dmr.data_models_attributes.data_models_attributes["data_model:1"].tags == [
        "tag2",
        "tag3",
    ]


def test_crunch_data_model_registry_data_includes_datasets_variables(
    worker_landscape_aggregator,
):
    metadata = DataModelsMetadataPerWorker(
        data_models_metadata_per_worker={
            "localworker1": DataModelsMetadata(
                data_models_metadata={
                    "data_model:1": DataModelMetadata(
                        dataset_infos=[
                            DatasetInfo(
                                code=1,
                                label="DATASET1",
                                variables=["var1", "var2"],
                            )
                        ],
                        cdes=CommonDataElements(
                            values={
                                "dataset": _build_dataset_cde({1: "DATASET1"}),
                                "var1": CommonDataElement(
                                    code="var1",
                                    label="Variable 1",
                                    type="nominal",
                                ),
                                "var2": CommonDataElement(
                                    code="var2",
                                    label="Variable 2",
                                    type="nominal",
                                ),
                            }
                        ),
                        attributes=DataModelAttributes(tags=[], properties={}),
                    )
                }
            )
        }
    )
    dmr = _crunch_data_model_registry_data(
        metadata, worker_landscape_aggregator._logger
    )
    assert dmr.datasets_variables.datasets_variables == {
        "data_model:1": {"DATASET1": ["var1", "var2"]}
    }


def test_crunch_data_model_registry_data_omits_datasets_without_variables(
    worker_landscape_aggregator,
):
    metadata = DataModelsMetadataPerWorker(
        data_models_metadata_per_worker={
            "localworker1": DataModelsMetadata(
                data_models_metadata={
                    "data_model:1": DataModelMetadata(
                        dataset_infos=[
                            DatasetInfo(
                                code=1,
                                label="KNOWN",
                                variables=["var1"],
                            ),
                            DatasetInfo(code=2, label="MISSING"),
                            DatasetInfo(code=3, label="EMPTY", variables=[]),
                        ],
                        cdes=CommonDataElements(
                            values={
                                "dataset": _build_dataset_cde(
                                    {1: "KNOWN", 2: "MISSING", 3: "EMPTY"}
                                ),
                                "var1": CommonDataElement(
                                    code="var1",
                                    label="Variable 1",
                                    type="nominal",
                                ),
                            }
                        ),
                        attributes=DataModelAttributes(tags=[], properties={}),
                    ),
                    "data_model:2": DataModelMetadata(
                        dataset_infos=[DatasetInfo(code=1, label="UNKNOWN")],
                        cdes=CommonDataElements(
                            values={
                                "dataset": _build_dataset_cde({1: "UNKNOWN"}),
                            }
                        ),
                        attributes=DataModelAttributes(tags=[], properties={}),
                    ),
                }
            )
        }
    )
    dmr = _crunch_data_model_registry_data(
        metadata, worker_landscape_aggregator._logger
    )
    assert dmr.datasets_variables.datasets_variables == {
        "data_model:1": {"KNOWN": ["var1"]},
        "data_model:2": {},
    }


def test_get_datasets_per_worker(mocked_wla):
    datasets = mocked_wla.get_datasets_per_worker("dementia:0.1")
    assert datasets["localworker1"] == ["ppmi0", "edsd0", "desd-synthdata0"]


def test_get_workers_info_properly_handles_errors(
    worker_landscape_aggregator, monkeypatch
):
    class FakeHandler:
        def __init__(self, worker_queue_addr, *args, **kwargs):
            self.worker_queue_addr = worker_queue_addr

        def get_worker_info_task(self):
            if "fail" in self.worker_queue_addr:
                raise WorkerClientConnectionError("boom")
            return WorkerInfo(
                id="worker-ok",
                ip=ipaddress.ip_address("127.0.0.10"),
                port=50010,
            )

    monkeypatch.setattr(wla_module, "WorkerInfoTasksHandler", FakeHandler)
    workers = worker_landscape_aggregator._get_workers_info(["fail", "ok"])
    assert len(workers) == 1
    assert workers[0].id == "worker-ok"


def test_get_worker_datasets_per_data_model_properly_handles_errors(
    worker_landscape_aggregator, monkeypatch
):
    class FakeHandler:
        def __init__(self, *args, **kwargs):
            pass

        def get_worker_datasets_per_data_model_task(self):
            raise WorkerClientTimeoutException("timeout")

    monkeypatch.setattr(wla_module, "WorkerInfoTasksHandler", FakeHandler)
    datasets = worker_landscape_aggregator._get_worker_datasets_per_data_model("fail")
    assert datasets == {}


def test_get_worker_cdes_properly_handles_errors(
    worker_landscape_aggregator, monkeypatch
):
    class FakeHandler:
        def __init__(self, *args, **kwargs):
            pass

        def get_data_model_cdes_task(self, *args, **kwargs):
            raise WorkerClientConnectionError("boom")

    monkeypatch.setattr(wla_module, "WorkerInfoTasksHandler", FakeHandler)
    cdes = worker_landscape_aggregator._get_worker_cdes("fail", "dementia:0.1")
    assert cdes is None


def test_get_workers_info_queries_workers_concurrently(
    worker_landscape_aggregator, monkeypatch
):
    import threading

    addresses = ["w1", "w2", "w3"]
    barrier = threading.Barrier(len(addresses), timeout=5)

    class FakeHandler:
        def __init__(self, worker_queue_addr, *args, **kwargs):
            self.worker_queue_addr = worker_queue_addr

        def get_worker_info_task(self):
            # Only returns once every worker call is in flight at the same time.
            barrier.wait()
            return WorkerInfo(
                id=self.worker_queue_addr,
                ip=ipaddress.ip_address("127.0.0.10"),
                port=50010,
            )

    monkeypatch.setattr(wla_module, "WorkerInfoTasksHandler", FakeHandler)
    workers = worker_landscape_aggregator._get_workers_info(addresses)

    assert [worker.id for worker in workers] == addresses


def _drop_worker_client_factory():
    factory = Singleton._instances.pop(WorkerClientFactory, None)
    if factory is None:
        return
    for client in list(factory._clients.values()):
        client.close()


@pytest.fixture
def reset_worker_client_factory():
    _drop_worker_client_factory()
    yield
    _drop_worker_client_factory()


def _kubernetes_landscape_aggregator():
    return WorkerLandscapeAggregator(
        logger=logging.getLogger("worker-landscape-tests"),
        update_interval=0,
        tasks_timeout=0,
        deployment_type=DeploymentType.KUBERNETES,
        workers=AttrDict({"dns": "workers.example", "port": 5670}),
    )


class _DnsAddress:
    def __init__(self, address):
        self.address = address


class _InfoHandler:
    def __init__(self, worker_queue_addr, *args, **kwargs):
        self.worker_queue_addr = worker_queue_addr

    def get_worker_info_task(self):
        if self.worker_queue_addr == "10.0.0.3:5670":
            raise WorkerClientConnectionError(self.worker_queue_addr, "unreachable")
        return WorkerInfo(
            id="worker-healthy",
            ip=ipaddress.ip_address("10.0.0.1"),
            port=5670,
        )

    def get_worker_datasets_per_data_model_task(self):
        return {}


def test_worker_leaves_and_rejoins_ready_endpoints(
    monkeypatch, reset_worker_client_factory
):
    ready = [_DnsAddress("10.0.0.1")]
    monkeypatch.setattr(
        workers_addresses_module.dns.resolver,
        "resolve",
        lambda *_args, **_kwargs: list(ready),
    )
    monkeypatch.setattr(wla_module, "WorkerInfoTasksHandler", _InfoHandler)
    landscape = _kubernetes_landscape_aggregator()
    landscape.update()
    assert [worker.id for worker in landscape.get_workers()] == ["worker-healthy"]
    ready.clear()
    landscape.update()
    assert not landscape.get_workers()
    ready.append(_DnsAddress("10.0.0.1"))
    landscape.update()
    assert [worker.id for worker in landscape.get_workers()] == ["worker-healthy"]


def test_update_prunes_departed_worker_and_keeps_unhealthy_dns_worker(
    monkeypatch, reset_worker_client_factory
):
    factory = WorkerClientFactory()
    healthy = factory.get_client("10.0.0.1:5670")
    departed = factory.get_client("10.0.0.2:5670")
    unhealthy = factory.get_client("10.0.0.3:5670")

    def _resolve(name, *args, **kwargs):
        assert name == "workers.example"
        return [_DnsAddress("10.0.0.1"), _DnsAddress("10.0.0.3")]

    monkeypatch.setattr(workers_addresses_module.dns.resolver, "resolve", _resolve)
    monkeypatch.setattr(wla_module, "WorkerInfoTasksHandler", _InfoHandler)

    _kubernetes_landscape_aggregator().update()

    assert factory.get_client("10.0.0.1:5670") is healthy
    assert factory.get_client("10.0.0.3:5670") is unhealthy
    assert factory.get_client("10.0.0.2:5670") is not departed
    departed.close()


def test_update_does_not_prune_clients_when_dns_resolution_fails(
    monkeypatch, reset_worker_client_factory
):
    factory = WorkerClientFactory()
    kept = {
        addr: factory.get_client(addr) for addr in ("10.0.0.1:5670", "10.0.0.2:5670")
    }

    def _resolve(*args, **kwargs):
        raise dns.resolver.NXDOMAIN

    monkeypatch.setattr(workers_addresses_module.dns.resolver, "resolve", _resolve)

    with pytest.raises(dns.resolver.NXDOMAIN):
        _kubernetes_landscape_aggregator().update()

    for addr, client in kept.items():
        assert factory.get_client(addr) is client


def test_get_workers_info_with_any_of_datasets(mocked_wla):
    workers = mocked_wla.get_workers_info_with_any_of_datasets(
        "dementia:0.1", ["ppmi0", "ppmi1", "missing"]
    )

    assert {worker.id for worker in workers} == {"localworker1", "localworker2"}


def test_get_workers_info_with_any_of_datasets_is_empty_when_none_match(mocked_wla):
    assert (
        mocked_wla.get_workers_info_with_any_of_datasets(
            "dementia:0.1", ["not-a-dataset"]
        )
        == []
    )
    assert (
        mocked_wla.get_workers_info_with_any_of_datasets("missing-model", ["ppmi0"])
        == []
    )


def test_get_workers_info_keeps_the_snapshot_from_its_first_read(mocked_wla):
    original = mocked_wla._registries

    class _EmptyRegistries:
        def __init__(self):
            self.worker_registry = WorkerRegistry()
            self.data_model_registry = self

        def get_worker_ids_with_any_of_datasets(self, data_model, datasets):
            return []

    class _FirstRead:
        def __init__(self):
            self.worker_registry = original.worker_registry
            self.data_model_registry = self

        def get_worker_ids_with_any_of_datasets(self, data_model, datasets):
            mocked_wla._registries = _EmptyRegistries()
            return original.data_model_registry.get_worker_ids_with_any_of_datasets(
                data_model, datasets
            )

    mocked_wla._registries = _FirstRead()
    workers = mocked_wla.get_workers_info_with_any_of_datasets(
        "tbi:0.1", ["dummy_tbi0", "dummy_tbi1"]
    )

    assert {worker.id for worker in workers} == {"localworker1", "localworker2"}


def test_local_worker_task_handlers_come_from_one_snapshot():
    seen = {}

    class _Aggregator:
        def get_workers_info_with_any_of_datasets(self, data_model, datasets):
            seen["call"] = (data_model, list(datasets))
            return [
                WorkerInfo(
                    id="localworker1",
                    ip=ipaddress.ip_address("127.0.0.2"),
                    port=50001,
                )
            ]

        def get_worker_ids_with_any_of_datasets(self, *args):
            raise AssertionError("worker ids must come from the snapshot method")

        def get_worker_info(self, *args):
            raise AssertionError("worker info must come from the snapshot method")

    handlers = Controller(_Aggregator(), 30).get_worker_tasks_handlers(
        "dementia:0.1", ["ppmi0"], "req-1"
    )

    assert [handler.worker_id for handler in handlers] == ["localworker1"]
    assert seen["call"] == ("dementia:0.1", ["ppmi0"])


@pytest.fixture
def metadata_refresh(
    worker_landscape_aggregator, monkeypatch, reset_worker_client_factory
):
    workers = {
        f"127.0.0.{index}:50000": WorkerInfo(
            id=f"worker-{index}",
            ip=ipaddress.ip_address(f"127.0.0.{index}"),
            port=50000,
        )
        for index in (1, 2)
    }
    metadata = {f"127.0.0.{index}:50000": _build_metadata([index]) for index in (1, 2)}
    outcomes = {
        address: DatasetsInfoPerDataModel(
            datasets_info_per_data_model={"dm:1": metadata[address].dataset_infos}
        )
        for address in workers
    }
    calls = {address: [] for address in workers}

    class Handler:
        def __init__(self, worker_queue_addr, **kwargs):
            self.address = worker_queue_addr

        def get_worker_info_task(self):
            return workers[self.address]

        def get_worker_datasets_per_data_model_task(self):
            calls[self.address].append(None)
            outcome = outcomes[self.address]
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        def get_data_model_cdes_task(self, data_model):
            return metadata[self.address].cdes

        def get_data_model_attributes_task(self, data_model):
            return metadata[self.address].attributes

    monkeypatch.setattr(wla_module, "WorkerInfoTasksHandler", Handler)
    monkeypatch.setattr(
        wla_module.WorkersAddressesFactory,
        "get_workers_addresses",
        lambda self: SimpleNamespace(socket_addresses=list(workers)),
    )
    return worker_landscape_aggregator, outcomes, calls


def test_metadata_is_fetched_once_per_worker_on_each_refresh(metadata_refresh):
    aggregator, outcomes, calls = metadata_refresh

    for refresh_count in (1, 2):
        aggregator.update()
        assert {address: len(values) for address, values in calls.items()} == {
            address: refresh_count for address in outcomes
        }
        assert aggregator.get_all_available_datasets_per_data_model() == {
            "dm:1": ["DATASET1", "DATASET2"]
        }


@pytest.mark.parametrize(
    "first_outcome",
    [
        RuntimeError("metadata tables are not ready"),
        DatasetsInfoPerDataModel(datasets_info_per_data_model={}),
    ],
    ids=["internal_rpc_failure", "empty_metadata"],
)
def test_metadata_recovers_on_next_refresh(metadata_refresh, first_outcome):
    aggregator, outcomes, calls = metadata_refresh
    address = "127.0.0.1:50000"
    available = outcomes[address]
    outcomes[address] = first_outcome

    aggregator.update()

    assert all(len(values) == 1 for values in calls.values())
    assert aggregator.get_all_available_datasets_per_data_model() == {
        "dm:1": ["DATASET2"]
    }

    outcomes[address] = available
    aggregator.update()

    assert all(len(values) == 2 for values in calls.values())
    assert aggregator.get_all_available_datasets_per_data_model() == {
        "dm:1": ["DATASET1", "DATASET2"]
    }


def test_get_dataset_codes_translates_labels_to_stored_codes():
    wla = WorkerLandscapeAggregator.__new__(WorkerLandscapeAggregator)
    wla.get_cdes = lambda data_model: {
        "dataset": _build_dataset_cde({1: "PPMI", 12: "EDSD"})
    }

    assert wla.get_dataset_codes("data_model:1", ["EDSD", "PPMI"]) == [12, 1]
    assert wla.get_dataset_codes("data_model:1", None) is None
    assert wla.get_dataset_codes("data_model:1", []) is None


def _build_single_dataset_metadata(code: int, label: str) -> DataModelMetadata:
    return DataModelMetadata(
        dataset_infos=[DatasetInfo(code=code, label=label)],
        cdes=CommonDataElements(values={"dataset": _build_dataset_cde({code: label})}),
        attributes=DataModelAttributes(tags=[], properties={}),
    )


def test_crunch_data_model_registry_drops_conflicting_dataset_codes_across_workers(
    worker_landscape_aggregator,
):
    # Worker 2 and worker 3 map the same dataset code 2 to different labels.
    # The pairwise cdes comparison only checks every worker against the first
    # worker seen for a data model, so this collision is never compared and the
    # aggregated catalog would silently drop worker 3's mapping while its
    # location keeps routing to worker 3.
    metadata = DataModelsMetadataPerWorker(
        data_models_metadata_per_worker={
            "localworker1": DataModelsMetadata(
                data_models_metadata={
                    "data_model:1": _build_single_dataset_metadata(1, "A")
                }
            ),
            "localworker2": DataModelsMetadata(
                data_models_metadata={
                    "data_model:1": _build_single_dataset_metadata(2, "B")
                }
            ),
            "localworker3": DataModelsMetadata(
                data_models_metadata={
                    "data_model:1": _build_single_dataset_metadata(2, "C")
                }
            ),
        }
    )

    dmr = _crunch_data_model_registry_data(
        metadata, worker_landscape_aggregator._logger
    )

    assert "data_model:1" not in dmr.data_models_cdes.data_models_cdes
    assert "data_model:1" not in dmr.datasets_locations.datasets_locations


def test_crunch_data_model_registry_drops_dataset_label_reused_under_two_codes(
    worker_landscape_aggregator,
):
    # Worker 2 and worker 3 map the same dataset label "A" to different codes.
    # The reference worker (worker 1) does not carry the label at all, so the
    # pairwise comparison never sees the collision either.
    metadata = DataModelsMetadataPerWorker(
        data_models_metadata_per_worker={
            "localworker1": DataModelsMetadata(
                data_models_metadata={
                    "data_model:1": _build_single_dataset_metadata(1, "B")
                }
            ),
            "localworker2": DataModelsMetadata(
                data_models_metadata={
                    "data_model:1": _build_single_dataset_metadata(2, "A")
                }
            ),
            "localworker3": DataModelsMetadata(
                data_models_metadata={
                    "data_model:1": _build_single_dataset_metadata(3, "A")
                }
            ),
        }
    )

    dmr = _crunch_data_model_registry_data(
        metadata, worker_landscape_aggregator._logger
    )

    assert "data_model:1" not in dmr.data_models_cdes.data_models_cdes
    assert "data_model:1" not in dmr.datasets_locations.datasets_locations


def test_crunch_data_model_registry_keeps_disjoint_dataset_mappings(
    worker_landscape_aggregator,
):
    # Standard federated topology: every worker hosts distinct codes and
    # labels, so the data model must survive aggregation untouched.
    metadata = DataModelsMetadataPerWorker(
        data_models_metadata_per_worker={
            "localworker1": DataModelsMetadata(
                data_models_metadata={
                    "data_model:1": _build_single_dataset_metadata(1, "A")
                }
            ),
            "localworker2": DataModelsMetadata(
                data_models_metadata={
                    "data_model:1": _build_single_dataset_metadata(2, "B")
                }
            ),
            "localworker3": DataModelsMetadata(
                data_models_metadata={
                    "data_model:1": _build_single_dataset_metadata(3, "C")
                }
            ),
        }
    )

    dmr = _crunch_data_model_registry_data(
        metadata, worker_landscape_aggregator._logger
    )

    dataset_cde = dmr.data_models_cdes.data_models_cdes["data_model:1"].values[
        "dataset"
    ]
    assert dataset_cde.enumerations == {1: "A", 2: "B", 3: "C"}
    assert dmr.datasets_locations.datasets_locations["data_model:1"] == {
        "A": "localworker1",
        "B": "localworker2",
        "C": "localworker3",
    }


def test_crunch_data_model_registry_ignores_dataset_mappings_of_partial_workers(
    worker_landscape_aggregator,
):
    # A worker whose cdes or attributes metadata is missing is excluded from the
    # pairwise comparison and from the aggregation, so its dataset_infos must not
    # count as conflicts either; the healthy worker's mapping stays routable.
    metadata = DataModelsMetadataPerWorker(
        data_models_metadata_per_worker={
            "localworker1": DataModelsMetadata(
                data_models_metadata={
                    "data_model:1": _build_single_dataset_metadata(1, "A")
                }
            ),
            "localworker2": DataModelsMetadata(
                data_models_metadata={
                    "data_model:1": DataModelMetadata(
                        dataset_infos=[DatasetInfo(code=1, label="B")],
                        cdes=None,
                        attributes=DataModelAttributes(tags=[], properties={}),
                    )
                }
            ),
            "localworker3": DataModelsMetadata(
                data_models_metadata={
                    "data_model:1": DataModelMetadata(
                        dataset_infos=[DatasetInfo(code=1, label="C")],
                        cdes=CommonDataElements(
                            values={"dataset": _build_dataset_cde({1: "C"})}
                        ),
                        attributes=None,
                    )
                }
            ),
        }
    )

    dmr = _crunch_data_model_registry_data(
        metadata, worker_landscape_aggregator._logger
    )

    dataset_cde = dmr.data_models_cdes.data_models_cdes["data_model:1"].values[
        "dataset"
    ]
    assert dataset_cde.enumerations == {1: "A"}
    assert dmr.datasets_locations.datasets_locations["data_model:1"] == {
        "A": "localworker1"
    }


def test_crunch_data_model_registry_preserves_declared_dataset_order(
    worker_landscape_aggregator,
):
    declared_cdes = CommonDataElements(
        values={"dataset": _build_dataset_cde({3: "C", 1: "A", 2: "B"})}
    )
    metadata = DataModelsMetadataPerWorker(
        data_models_metadata_per_worker={
            "worker_a": DataModelsMetadata(
                data_models_metadata={
                    "data_model:1": DataModelMetadata(
                        dataset_infos=[DatasetInfo(code=1, label="A")],
                        cdes=declared_cdes,
                        attributes=DataModelAttributes(tags=[], properties={}),
                    )
                }
            ),
            "worker_b": DataModelsMetadata(
                data_models_metadata={
                    "data_model:1": DataModelMetadata(
                        dataset_infos=[DatasetInfo(code=3, label="C")],
                        cdes=declared_cdes,
                        attributes=DataModelAttributes(tags=[], properties={}),
                    )
                }
            ),
        }
    )

    dmr = _crunch_data_model_registry_data(
        metadata, worker_landscape_aggregator._logger
    )

    dataset_cde = dmr.data_models_cdes.data_models_cdes["data_model:1"].values[
        "dataset"
    ]
    assert list(dataset_cde.enumerations.items()) == [(3, "C"), (1, "A")]


def test_get_cdes_per_data_model_formats_enumerations_as_ordered_code_label_list(
    worker_landscape_aggregator,
    mocked_data_models_cdes,
):
    worker_landscape_aggregator._registries = SimpleNamespace(
        data_model_registry=DataModelRegistry(data_models_cdes=mocked_data_models_cdes)
    )

    payload = worker_landscape_aggregator.get_cdes_per_data_model()

    assert payload["dementia:0.1"]["alzheimerbroadcategory"]["enumerations"] == [
        {"code": 1, "label": "Alzheimer’s disease"},
        {"code": 2, "label": "Cognitively Normal"},
        {"code": 3, "label": "Other"},
        {"code": 4, "label": "Mild cognitive impairment"},
    ]
    assert payload["tbi:0.1"]["dataset"]["enumerations"] == [
        {"code": 1, "label": "Dummy TBI"}
    ]
