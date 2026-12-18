import asyncio
import threading
import traceback
from abc import ABC
from collections import OrderedDict
from collections import defaultdict
from concurrent.futures import Future
from concurrent.futures import ThreadPoolExecutor
from logging import Logger
from typing import Any
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field

from exaflow.controller import DeploymentType
from exaflow.controller.federation_info_logs import log_datamodel_added
from exaflow.controller.federation_info_logs import log_datamodel_removed
from exaflow.controller.federation_info_logs import log_dataset_added
from exaflow.controller.federation_info_logs import log_dataset_removed
from exaflow.controller.federation_info_logs import log_worker_joined_federation
from exaflow.controller.federation_info_logs import log_worker_left_federation
from exaflow.controller.services.worker_landscape_aggregator.worker_info_tasks_handler import (
    WorkerInfoTasksHandler,
)
from exaflow.controller.worker_client.app import WorkerClientConnectionError
from exaflow.controller.worker_client.app import WorkerClientFactory
from exaflow.controller.worker_client.app import WorkerClientTimeoutException
from exaflow.controller.worker_client.app import WorkerMessageTooLargeError
from exaflow.controller.workers_addresses import WorkersAddressesFactory
from exaflow.utils import AttrDict
from exaflow.worker_communication import CommonDataElement
from exaflow.worker_communication import CommonDataElements
from exaflow.worker_communication import DataModelAttributes
from exaflow.worker_communication import DatasetInfo
from exaflow.worker_communication import DatasetsInfoPerDataModel
from exaflow.worker_communication import WorkerInfo

WORKER_LANDSCAPE_AGGREGATOR_REQUEST_ID = "WORKER_LANDSCAPE_AGGREGATOR"
LONGITUDINAL = "longitudinal"


class ImmutableBaseModel(BaseModel, ABC):
    model_config = ConfigDict(frozen=True)


def _get_worker_socket_addr(worker_info: WorkerInfo):
    return f"{worker_info.ip}:{worker_info.port}"


def _have_common_elements(a: List[Any], b: List[Any]):
    return bool(set(a) & set(b))


class DataModelsCDES(ImmutableBaseModel):
    """
    A dictionary representation of the cdes of each data model.
    Key values are data models.
    Values are CommonDataElements.
    """

    data_models_cdes: Optional[Dict[str, CommonDataElements]] = Field(
        default_factory=dict
    )


class DataModelsAttributes(ImmutableBaseModel):
    """
    A dictionary representation of the attributes of each data model.
    Key values are data models.
    Values are DataModelAttributes.
    """

    data_models_attributes: Optional[Dict[str, DataModelAttributes]] = Field(
        default_factory=dict
    )


class DatasetsLocations(ImmutableBaseModel):
    """
    A dictionary representation of the locations of each dataset in the federation.
    Key values are data models because a dataset may be available in multiple data_models.
    Values are Dictionaries of dataset labels and their locations.
    """

    datasets_locations: Optional[Dict[str, Dict[str, str]]] = Field(
        default_factory=dict
    )


class DatasetsVariables(ImmutableBaseModel):
    """
    A dictionary representation of the available variables per dataset in the federation.
    Key values are data models because a dataset may be available in multiple data_models.
    Values are dictionaries where the keys are dataset labels and the values are lists of variables.
    """

    datasets_variables: Optional[Dict[str, Dict[str, List[str]]]] = Field(
        default_factory=dict
    )


class DataModelRegistry(ImmutableBaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)
    data_models_attributes: Optional[DataModelsAttributes] = Field(
        default_factory=DataModelsAttributes
    )
    data_models_cdes: Optional[DataModelsCDES] = Field(default_factory=DataModelsCDES)
    datasets_locations: Optional[DatasetsLocations] = Field(
        default_factory=DatasetsLocations
    )
    datasets_variables: Optional[DatasetsVariables] = Field(
        default_factory=DatasetsVariables
    )

    def is_longitudinal(self, data_model: str) -> bool:
        return (
            LONGITUDINAL
            in self.data_models_attributes.data_models_attributes[data_model].tags
        )

    def get_cdes_specific_data_model(self, data_model) -> CommonDataElements:
        return self.data_models_cdes.data_models_cdes[data_model]

    def get_data_models_attributes(self) -> Dict[str, DataModelAttributes]:
        return self.data_models_attributes.data_models_attributes

    def get_all_available_datasets_per_data_model(self) -> Dict[str, List[str]]:
        """
        Returns a dictionary with all the currently available data_models on the
        system as keys and lists of datasets as values. Without duplicates
        """
        return (
            {
                data_model: list(datasets_and_locations_of_specific_data_model.keys())
                for data_model, datasets_and_locations_of_specific_data_model in self.datasets_locations.datasets_locations.items()
            }
            if self.datasets_locations
            else {}
        )

    def data_model_exists(self, data_model: str) -> bool:
        return data_model in self.datasets_locations.datasets_locations

    def dataset_exists(self, data_model: str, dataset: str) -> bool:
        return (
            data_model in self.datasets_locations.datasets_locations
            and dataset in self.datasets_locations.datasets_locations[data_model]
        )

    def get_worker_ids_with_any_of_datasets(
        self, data_model: str, datasets: List[str]
    ) -> List[str]:
        if not self.data_model_exists(data_model):
            return []

        workers_with_datasets = [
            self.datasets_locations.datasets_locations[data_model][dataset]
            for dataset in self.datasets_locations.datasets_locations[data_model]
            if dataset in datasets
        ]
        return list(set(workers_with_datasets))

    def get_worker_specific_datasets(
        self, worker_id: str, data_model: str, wanted_datasets: List[str]
    ) -> List[str]:
        """
        From the datasets provided, returns only the ones located in the worker.

        Parameters
        ----------
        worker_id: the id of the worker
        data_model: the data model of the datasets
        wanted_datasets: the datasets to look for

        Returns
        -------
        some, all or none of the wanted_datasets that are located in the worker
        """
        if not self.data_model_exists(data_model):
            raise ValueError(
                f"Data model '{data_model}' is not available in the worker '{worker_id}'."
            )

        datasets_in_worker = [
            dataset
            for dataset in self.datasets_locations.datasets_locations[data_model]
            if dataset in wanted_datasets
            and worker_id
            == self.datasets_locations.datasets_locations[data_model][dataset]
        ]
        return datasets_in_worker


class WorkerRegistry(ImmutableBaseModel):
    def __init__(self, workers_info=None):
        super().__init__(
            workers_per_id={worker.id: worker for worker in (workers_info or [])}
        )

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)
    workers_per_id: Dict[str, WorkerInfo] = Field(default_factory=dict)


class _wlaRegistries(ImmutableBaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)
    worker_registry: Optional[WorkerRegistry] = Field(default_factory=WorkerRegistry)
    data_model_registry: Optional[DataModelRegistry] = Field(
        default_factory=DataModelRegistry
    )


class DataModelMetadata(ImmutableBaseModel):
    """
    A representation of a data model's Metadata datasets info, cdes and attributes for a specific data model
    """

    dataset_infos: List[DatasetInfo]
    cdes: Optional[CommonDataElements] = None
    attributes: Optional[DataModelAttributes] = None


class DataModelsMetadata(ImmutableBaseModel):
    """
    A dictionary representation of a data model's Metadata.
    Key values are data models.
    Values are DataModelMetadata.
    """

    data_models_metadata: Dict[str, DataModelMetadata]


class DataModelsMetadataPerWorker(ImmutableBaseModel):
    """
    A dictionary representation of all information for the data model's Metadata per worker.
    Key values are workers.
    Values are data model's Metadata.
    """

    data_models_metadata_per_worker: Dict[str, DataModelsMetadata]


class WorkerLandscapeAggregator:
    def __init__(
        self,
        logger: Logger,
        update_interval: int,
        tasks_timeout: int,
        deployment_type: DeploymentType,
        workers: AttrDict,
    ):
        self._logger = logger
        self._update_interval = update_interval
        self._worker_info_tasks_timeout = tasks_timeout
        self._deployment_type = deployment_type
        self._workers = workers
        self._registries = _wlaRegistries()
        self._refresh_lock = threading.Lock()
        self._active_refresh: Future[None] | None = None
        self._stop_event = threading.Event()
        self._update_loop_thread = None
        self.initial_refresh_complete = threading.Event()

    def _claim_refresh(self) -> tuple[Future[None], bool]:
        """Return the shared future and whether this caller must start the refresh."""
        with self._refresh_lock:
            if self._active_refresh is not None:
                return self._active_refresh, False

            refresh: Future[None] = Future()
            # Mark the shared future as running so HTTP callers can cancel their
            # own wait while the refresh continues.
            refresh.set_running_or_notify_cancel()
            self._active_refresh = refresh
            return refresh, True

    def _complete_refresh(
        self, refresh: Future[None], error: BaseException | None = None
    ) -> None:
        with self._refresh_lock:
            self._active_refresh = None
        # Future callbacks run inline, so publish the outcome outside the lock.
        if error is None:
            refresh.set_result(None)
        else:
            refresh.set_exception(error)

    def _run_refresh(self, refresh: Future[None]) -> None:
        try:
            workers_info, metadata = self._fetch_workers_metadata()
            workers = WorkerRegistry(workers_info=workers_info)
            models = _crunch_data_model_registry_data(metadata, self._logger)
            self._set_new_registries(workers, models)
            self.initial_refresh_complete.set()
            self._logger.debug(
                f"Workers:{[worker_info.id for worker_info in self.get_workers()]}"
            )
        except BaseException as error:
            self._complete_refresh(refresh, error)
        else:
            self._complete_refresh(refresh)

    def update(self) -> None:
        refresh, should_start = self._claim_refresh()
        if should_start:
            self._run_refresh(refresh)
        refresh.result()

    async def update_async(self) -> None:
        refresh, should_start = self._claim_refresh()
        if should_start:
            try:
                asyncio.get_running_loop().run_in_executor(
                    None, self._run_refresh, refresh
                )
            except BaseException as error:
                self._complete_refresh(refresh, error)
        await asyncio.wrap_future(refresh)

    def _update_loop(self):
        while not self._stop_event.is_set():
            try:
                self.update()
            except Exception as exc:
                self._logger.warning(
                    f"WorkerLandscapeAggregator caught an exception but will continue to "
                    f"update {exc=}"
                )
                tr = traceback.format_exc()
                self._logger.error(tr)
            finally:
                # Wait for the next refresh, but wake up promptly on stop().
                self._stop_event.wait(self._update_interval)

    def start(self):
        self._logger.info("WorkerLandscapeAggregator starting ...")

        self.stop()
        self._stop_event.clear()
        self._update_loop_thread = threading.Thread(
            target=self._update_loop, daemon=True
        )
        self._update_loop_thread.start()

        self._logger.info("WorkerLandscapeAggregator started.")

    def stop(self, join_timeout: float | None = None):
        # Set the event even when the thread is not alive yet. start() clears
        # it and then starts the thread; a stop in that window has to be visible
        # to the thread once it runs.
        self._stop_event.set()
        thread = self._update_loop_thread
        # join_timeout bounds shutdown. A refresh blocked in a worker RPC
        # must not hold after_serving for worker_tasks_timeout. start()
        # calls stop() with no timeout so a restart still waits for the
        # previous loop to leave.
        if thread is not None and thread.is_alive():
            thread.join(timeout=join_timeout)

    def healthcheck(self):
        def _check(worker_queue_addr: str):
            WorkerInfoTasksHandler(
                worker_queue_addr=worker_queue_addr,
                tasks_timeout=self._worker_info_tasks_timeout,
                request_id=WORKER_LANDSCAPE_AGGREGATOR_REQUEST_ID,
            ).get_healthcheck_task(False)

        _map_concurrently(
            _check,
            WorkersAddressesFactory(self._deployment_type, self._workers)
            .get_workers_addresses()
            .socket_addresses,
        )

    def _reject_oversized_worker_message(
        self, worker_queue_addr: str, exc: WorkerMessageTooLargeError
    ) -> None:
        self._logger.error(
            "Worker %s is reachable but sent a gRPC message larger than the "
            "configured limit. The worker will not be removed as unresponsive. %s",
            worker_queue_addr,
            exc,
        )
        raise exc

    def _get_workers_info(self, workers_socket_addr: List[str]) -> List[WorkerInfo]:
        def _fetch(worker_queue_addr: str) -> Optional[WorkerInfo]:
            tasks_handler = WorkerInfoTasksHandler(
                worker_queue_addr=worker_queue_addr,
                tasks_timeout=self._worker_info_tasks_timeout,
                request_id=WORKER_LANDSCAPE_AGGREGATOR_REQUEST_ID,
            )
            try:
                return tasks_handler.get_worker_info_task()
            except WorkerMessageTooLargeError as exc:
                self._reject_oversized_worker_message(worker_queue_addr, exc)
            except (WorkerClientConnectionError, WorkerClientTimeoutException) as exc:
                # just log the exception do not reraise it
                self._logger.warning(exc)
            except Exception:
                # just log full traceback exception as error and do not reraise it
                self._logger.error(traceback.format_exc())
            return None

        workers_info = _map_concurrently(_fetch, workers_socket_addr)
        return [info for info in workers_info if info is not None]

    def _get_worker_datasets_per_data_model(
        self,
        worker_queue_addr: str,
    ) -> DatasetsInfoPerDataModel:
        tasks_handler = WorkerInfoTasksHandler(
            worker_queue_addr=worker_queue_addr,
            tasks_timeout=self._worker_info_tasks_timeout,
            request_id=WORKER_LANDSCAPE_AGGREGATOR_REQUEST_ID,
        )
        try:
            datasets_per_data_model = (
                tasks_handler.get_worker_datasets_per_data_model_task()
            )
        except WorkerMessageTooLargeError as exc:
            self._reject_oversized_worker_message(worker_queue_addr, exc)
        except (WorkerClientConnectionError, WorkerClientTimeoutException) as exc:
            # just log the exception do not reraise it
            self._logger.warning(exc)
            return {}
        except Exception:
            # just log full traceback exception as error and do not reraise it
            self._logger.error(traceback.format_exc())
            return {}
        return datasets_per_data_model

    def _get_worker_cdes(
        self, worker_queue_addr: str, data_model: str
    ) -> CommonDataElements:
        tasks_handler = WorkerInfoTasksHandler(
            worker_queue_addr=worker_queue_addr,
            tasks_timeout=self._worker_info_tasks_timeout,
            request_id=WORKER_LANDSCAPE_AGGREGATOR_REQUEST_ID,
        )
        try:
            worker_cdes = tasks_handler.get_data_model_cdes_task(
                data_model=data_model,
            )
            return worker_cdes
        except WorkerMessageTooLargeError as exc:
            self._reject_oversized_worker_message(worker_queue_addr, exc)
        except (WorkerClientConnectionError, WorkerClientTimeoutException) as exc:
            # just log the exception do not reraise it
            self._logger.warning(exc)
        except Exception:
            # just log full traceback exception as error and do not reraise it
            self._logger.error(traceback.format_exc())

    def _get_data_model_attributes(
        self, worker_queue_addr: str, data_model: str
    ) -> DataModelAttributes:
        tasks_handler = WorkerInfoTasksHandler(
            worker_queue_addr=worker_queue_addr,
            tasks_timeout=self._worker_info_tasks_timeout,
            request_id=WORKER_LANDSCAPE_AGGREGATOR_REQUEST_ID,
        )
        try:
            attributes = tasks_handler.get_data_model_attributes_task(
                data_model=data_model
            )
            return attributes
        except WorkerMessageTooLargeError as exc:
            self._reject_oversized_worker_message(worker_queue_addr, exc)
        except (WorkerClientConnectionError, WorkerClientTimeoutException) as exc:
            # just log the exception do not reraise it
            self._logger.warning(exc)
        except Exception:
            # just log full traceback exception as error and do not reraise it
            self._logger.error(traceback.format_exc())

    def _set_new_registries(self, worker_registry, data_model_registry):
        _log_worker_changes(
            self.get_workers(),
            list(worker_registry.workers_per_id.values()),
            self._logger,
        )
        _log_data_model_changes(
            self._registries.data_model_registry.data_models_cdes.data_models_cdes,
            data_model_registry.data_models_cdes.data_models_cdes,
            self._logger,
        )
        _log_dataset_changes(
            self._registries.data_model_registry.datasets_locations.datasets_locations,
            data_model_registry.datasets_locations.datasets_locations,
            self._logger,
        )
        self._registries = _wlaRegistries(
            worker_registry=worker_registry, data_model_registry=data_model_registry
        )

    def get_datasets_per_worker(self, data_model: str):
        dataset_worker_mapping = (
            self._registries.data_model_registry.datasets_locations.datasets_locations[
                data_model
            ]
        )
        # Initialize an empty dictionary for worker_id -> list of datasets
        worker_to_datasets = {}

        # Iterate through the mapping and invert it
        for dataset, worker_id in dataset_worker_mapping.items():
            if worker_id in worker_to_datasets:
                worker_to_datasets[worker_id].append(dataset)
            else:
                worker_to_datasets[worker_id] = [dataset]
        return worker_to_datasets

    def get_workers(self) -> List[WorkerInfo]:
        return list(self._registries.worker_registry.workers_per_id.values())

    def get_worker_info(self, worker_id: str) -> WorkerInfo:
        return self._registries.worker_registry.workers_per_id[worker_id]

    def get_cdes(self, data_model: str) -> Dict[str, CommonDataElement]:
        return self._registries.data_model_registry.get_cdes_specific_data_model(
            data_model
        ).values

    def get_metadata(self, data_model: str, variable_names: List[str]):
        common_data_elements = self.get_cdes(data_model)
        metadata = {
            variable_name: cde.model_dump()
            for variable_name, cde in common_data_elements.items()
            if variable_name in variable_names
        }
        return metadata

    def get_dataset_codes(
        self, data_model: str, labels: Optional[List[str]]
    ) -> Optional[List[int]]:
        """The codes stored in the data for the given dataset labels.

        Datasets are identified by label in the registry and in requests. The
        data hold the integer code, so labels are translated before dispatch.
        """
        if not labels:
            return None
        return dataset_codes(self.get_cdes(data_model), labels)

    def get_cdes_per_data_model(self) -> Dict[str, Dict[str, dict]]:
        cdes_per_data_model = (
            self._registries.data_model_registry.data_models_cdes.data_models_cdes or {}
        )
        return {
            data_model: {
                column: _cdes_metadata_payload(metadata)
                for column, metadata in cdes.values.items()
            }
            for data_model, cdes in cdes_per_data_model.items()
        }

    def get_datasets_locations(self) -> DatasetsLocations:
        return self._registries.data_model_registry.datasets_locations

    def get_datasets_variables(self) -> DatasetsVariables:
        return self._registries.data_model_registry.datasets_variables

    def get_all_available_datasets_per_data_model(self) -> Dict[str, List[str]]:
        return self._registries.data_model_registry.get_all_available_datasets_per_data_model()

    def data_model_exists(self, data_model: str) -> bool:
        return self._registries.data_model_registry.data_model_exists(data_model)

    def dataset_exists(self, data_model: str, dataset: str) -> bool:
        return self._registries.data_model_registry.dataset_exists(data_model, dataset)

    def get_worker_ids_with_any_of_datasets(
        self, data_model: str, datasets: List[str]
    ) -> List[str]:
        return self._registries.data_model_registry.get_worker_ids_with_any_of_datasets(
            data_model, datasets
        )

    def get_workers_info_with_any_of_datasets(
        self, data_model: str, datasets: List[str]
    ) -> List[WorkerInfo]:
        registries = self._registries
        worker_ids = registries.data_model_registry.get_worker_ids_with_any_of_datasets(
            data_model, datasets
        )
        return [
            registries.worker_registry.workers_per_id[worker_id]
            for worker_id in worker_ids
        ]

    def get_worker_specific_datasets(
        self, worker_id: str, data_model: str, wanted_datasets: List[str]
    ) -> List[str]:
        return self._registries.data_model_registry.get_worker_specific_datasets(
            worker_id, data_model, wanted_datasets
        )

    def get_data_models_attributes(self) -> Dict[str, DataModelAttributes]:
        return self._registries.data_model_registry.get_data_models_attributes()

    def _fetch_workers_metadata(
        self,
    ) -> Tuple[List[WorkerInfo], DataModelsMetadataPerWorker]:
        """
        Returns a list of all the workers in the federation and their metadata (data_models, datasets, cdes).
        """
        workers_addresses = (
            WorkersAddressesFactory(self._deployment_type, self._workers)
            .get_workers_addresses()
            .socket_addresses
        )
        workers_info = self._get_workers_info(workers_addresses)
        WorkerClientFactory().retain_only(
            set(workers_addresses)
            | {_get_worker_socket_addr(worker_info) for worker_info in workers_info}
        )
        data_models_metadata_per_worker = self._get_data_models_metadata_per_worker(
            workers_info
        )
        return workers_info, data_models_metadata_per_worker

    def _get_data_models_metadata_per_worker(
        self,
        workers: List[WorkerInfo],
    ) -> DataModelsMetadataPerWorker:

        def _fetch(worker_info: WorkerInfo) -> Optional[DataModelsMetadata]:
            data_models_metadata = {}
            worker_socket_addr = worker_info.socket_addr
            datasets_per_data_model = self._get_worker_datasets_per_data_model(
                worker_socket_addr
            )
            if not datasets_per_data_model:
                return None
            for (
                data_model,
                dataset_infos,
            ) in datasets_per_data_model.datasets_info_per_data_model.items():
                cdes = self._get_worker_cdes(worker_socket_addr, data_model)
                attributes = self._get_data_model_attributes(
                    worker_socket_addr, data_model
                )
                cdes = cdes if cdes else None
                attributes = attributes if attributes else None
                data_models_metadata[data_model] = DataModelMetadata(
                    dataset_infos=dataset_infos,
                    cdes=cdes,
                    attributes=attributes,
                )
            if not data_models_metadata:
                return None
            return DataModelsMetadata(data_models_metadata=data_models_metadata)

        # One slow worker should only delay the update by its own latency.
        metadata_per_worker = _map_concurrently(_fetch, workers)
        return DataModelsMetadataPerWorker(
            data_models_metadata_per_worker={
                worker_info.id: metadata
                for worker_info, metadata in zip(workers, metadata_per_worker)
                if metadata is not None
            }
        )


def _cdes_metadata_payload(metadata: CommonDataElement) -> dict:
    """Serialise one variable with enumerations as an ordered code/label array.

    JSON object keys would re-stringify the integer codes on the public API,
    so the enumeration is emitted as ``[{"code": ..., "label": ...}]``,
    matching ``CDEsMetadata.json`` and preserving the declared order.
    """
    payload = metadata.model_dump()
    enumerations = payload.get("enumerations")
    if enumerations is not None:
        payload["enumerations"] = [
            {"code": code, "label": label} for code, label in enumerations.items()
        ]
    return payload


def dataset_codes(
    data_model_cdes: Dict[str, CommonDataElement],
    labels: Optional[List[str]],
) -> Optional[List[int]]:
    """Translate dataset labels to codes through the dataset enumerations."""
    if not labels:
        return None
    enumerations = data_model_cdes["dataset"].enumerations
    code_per_label = {label: code for code, label in enumerations.items()}
    return [code_per_label[label] for label in labels]


def _map_concurrently(fn, items) -> list:
    """Apply fn to every item in parallel threads, preserving order.

    Worker RPCs are I/O bound, so the update takes as long as the slowest
    worker instead of the sum over workers. Exceptions propagate as with map.
    """
    items = list(items)
    if not items:
        return []
    with ThreadPoolExecutor(max_workers=len(items)) as pool:
        return list(pool.map(fn, items))


def _crunch_data_model_registry_data(
    data_models_metadata_per_worker: DataModelsMetadataPerWorker, logger
) -> DataModelRegistry:
    data_models_metadata_per_worker_with_compatible_data_models = (
        _remove_incompatible_data_models_from_data_models_metadata_per_worker(
            data_models_metadata_per_worker, logger
        )
    )

    cleaned_data_models_metadata_per_worker = _remove_duplicate_datasets(
        data_models_metadata_per_worker_with_compatible_data_models, logger
    )
    data_models_cdes = _aggregate_data_models_cdes(
        cleaned_data_models_metadata_per_worker, logger
    )

    data_models_attributes = _aggregate_data_models_attributes(
        cleaned_data_models_metadata_per_worker,
    )
    datasets_locations = _extract_datasets_locations(
        cleaned_data_models_metadata_per_worker
    )
    datasets_variables = _extract_datasets_variables(
        cleaned_data_models_metadata_per_worker
    )
    return DataModelRegistry(
        data_models_cdes=data_models_cdes,
        datasets_locations=datasets_locations,
        data_models_attributes=data_models_attributes,
        datasets_variables=datasets_variables,
    )


def _remove_duplicate_datasets(
    data_models_metadata_per_worker: DataModelsMetadataPerWorker, logger
) -> DataModelsMetadataPerWorker:
    dataset_to_workers = defaultdict(lambda: defaultdict(set))
    updated_data_models_metadata_per_worker = {}

    # First pass to identify duplicates and log them
    for (
        worker,
        data_models_metadata,
    ) in data_models_metadata_per_worker.data_models_metadata_per_worker.items():
        for (
            data_model,
            model_metadata,
        ) in data_models_metadata.data_models_metadata.items():
            for dataset in model_metadata.dataset_infos:
                if dataset.label in dataset_to_workers[data_model]:
                    dataset_to_workers[data_model][dataset.label].add(worker)
                    _log_duplicated_dataset(
                        list(dataset_to_workers[data_model][dataset.label]),
                        data_model,
                        dataset,
                        logger,
                    )
                else:
                    dataset_to_workers[data_model][dataset.label].add(worker)

    # Second pass to create new instances without duplicates
    for (
        worker,
        data_models_metadata,
    ) in data_models_metadata_per_worker.data_models_metadata_per_worker.items():
        updated_data_models_metadata = {}
        for (
            data_model,
            model_metadata,
        ) in data_models_metadata.data_models_metadata.items():
            unique_datasets = []
            for dataset in model_metadata.dataset_infos:
                if len(dataset_to_workers[data_model][dataset.label]) == 1:
                    unique_datasets.append(dataset)
            updated_data_models_metadata[data_model] = DataModelMetadata(
                dataset_infos=unique_datasets,
                cdes=model_metadata.cdes,
                attributes=model_metadata.attributes,
            )
        updated_data_models_metadata_per_worker[worker] = DataModelsMetadata(
            data_models_metadata=updated_data_models_metadata
        )

    return DataModelsMetadataPerWorker(
        data_models_metadata_per_worker=updated_data_models_metadata_per_worker
    )


def _aggregate_data_models_cdes(
    data_models_metadata_per_worker: DataModelsMetadataPerWorker, logger
) -> DataModelsCDES:
    # Track registered dataset labels and declared dataset enumeration order
    # per data model deterministically across workers.
    registered_datasets: dict[str, dict[int, str]] = {}
    declared_order: dict[str, list[int]] = {}
    worker_ids = sorted(data_models_metadata_per_worker.data_models_metadata_per_worker)
    for worker_id in worker_ids:
        data_models_metadata = (
            data_models_metadata_per_worker.data_models_metadata_per_worker[worker_id]
        )
        for (
            data_model,
            data_model_metadata,
        ) in data_models_metadata.data_models_metadata.items():
            reg = registered_datasets.setdefault(data_model, {})
            for dataset_info in data_model_metadata.dataset_infos:
                if dataset_info.code not in reg:
                    reg[dataset_info.code] = dataset_info.label

            order = declared_order.setdefault(data_model, [])
            dataset_cde = (
                data_model_metadata.cdes.values.get("dataset")
                if data_model_metadata.cdes
                else None
            )
            if dataset_cde and dataset_cde.enumerations:
                for code in dataset_cde.enumerations:
                    if code not in order:
                        order.append(code)

    data_models_dataset_enumerations: dict[str, OrderedDict[int, str]] = {}
    for data_model, reg in registered_datasets.items():
        enum_dict: OrderedDict[int, str] = OrderedDict()
        for code in declared_order.get(data_model, ()):
            if code in reg:
                enum_dict[code] = reg[code]
        for code, label in reg.items():
            if code not in enum_dict:
                enum_dict[code] = label
        data_models_dataset_enumerations[data_model] = enum_dict

    # Second pass: build the final DataModelsCDES structure.
    data_models: Dict[str, CommonDataElements] = {}

    for worker_id in worker_ids:
        data_models_metadata = (
            data_models_metadata_per_worker.data_models_metadata_per_worker[worker_id]
        )
        for (
            data_model,
            data_model_metadata,
        ) in data_models_metadata.data_models_metadata.items():
            data_models[data_model] = data_model_metadata.cdes

            dataset_cde = data_model_metadata.cdes.values["dataset"]
            new_dataset_cde = CommonDataElement(
                code=dataset_cde.code,
                label=dataset_cde.label,
                type=dataset_cde.type,
                enumerations=data_models_dataset_enumerations[data_model],
                min=dataset_cde.min,
                max=dataset_cde.max,
            )
            data_models[data_model].values["dataset"] = new_dataset_cde
    return DataModelsCDES(data_models_cdes=data_models)


def _aggregate_data_models_attributes(
    data_models_metadata_per_worker: DataModelsMetadataPerWorker,
) -> DataModelsAttributes:
    data_models_attributes = {}
    for (
        worker_id,
        data_models_metadata,
    ) in data_models_metadata_per_worker.data_models_metadata_per_worker.items():
        for (
            data_model,
            data_model_metadata,
        ) in data_models_metadata.data_models_metadata.items():
            current_tags = _get_updated_tags(
                data_model=data_model,
                data_models_attributes=data_models_attributes,
                tags=data_model_metadata.attributes.tags,
            )
            current_properties = _get_updated_properties(
                data_model=data_model,
                data_models_attributes=data_models_attributes,
                properties_to_be_added=data_model_metadata.attributes.properties,
            )
            data_models_attributes[data_model] = DataModelAttributes(
                tags=current_tags, properties=current_properties
            )
    return DataModelsAttributes(data_models_attributes=data_models_attributes)


def _extract_datasets_locations(
    data_models_metadata_per_worker: DataModelsMetadataPerWorker,
) -> DatasetsLocations:
    datasets_locations_dict = defaultdict(lambda: defaultdict(dict))

    for (
        worker_id,
        data_models_metadata,
    ) in data_models_metadata_per_worker.data_models_metadata_per_worker.items():
        for (
            data_model,
            model_metadata,
        ) in data_models_metadata.data_models_metadata.items():
            for dataset in model_metadata.dataset_infos:
                datasets_locations_dict[data_model][dataset.label] = worker_id
    return DatasetsLocations(datasets_locations=datasets_locations_dict)


def _extract_datasets_variables(
    data_models_metadata_per_worker: DataModelsMetadataPerWorker,
) -> DatasetsVariables:
    datasets_variables_dict = defaultdict(dict)

    for (
        _,
        data_models_metadata,
    ) in data_models_metadata_per_worker.data_models_metadata_per_worker.items():
        for (
            data_model,
            model_metadata,
        ) in data_models_metadata.data_models_metadata.items():
            model_variables = datasets_variables_dict[data_model]
            for dataset in model_metadata.dataset_infos:
                # No variable info means "unknown", so the dataset is left out.
                variables = getattr(dataset, "variables", None)
                if variables:
                    model_variables[dataset.label] = list(variables)

    return DatasetsVariables(datasets_variables=datasets_variables_dict)


def _get_updated_properties(data_model, data_models_attributes, properties_to_be_added):
    if data_model not in data_models_attributes:
        return {key: [value] for key, value in properties_to_be_added.items()}

    properties = data_models_attributes[data_model].properties
    for key, value in properties_to_be_added.items():
        properties[key] = (
            (properties[key] if value in properties[key] else properties[key] + [value])
            if key in properties
            else [value]
        )
    return properties


def _get_updated_tags(data_model, data_models_attributes, tags):
    return (
        data_models_attributes[data_model].tags
        + list(set(tags) - set(data_models_attributes[data_model].tags))
        if data_model in data_models_attributes
        else tags
    )


def _find_dataset_code_label_conflicts(
    data_models_metadata_per_worker: DataModelsMetadataPerWorker,
) -> Dict[str, List[str]]:
    """
    Find the data models whose dataset code to label mappings conflict across workers.
    The pairwise cdes comparison only checks every worker against the first worker
    seen for a data model, so two later workers can map the same code to different
    labels, or reuse the same label under different codes, without ever being
    compared against each other. Workers whose metadata is partial (no cdes or
    attributes) are excluded from the comparison and the aggregation, so their
    dataset_infos do not count towards conflicts either.
    Parameters
    ----------
        data_models_metadata_per_worker: DataModelsMetadataPerWorker
    Returns
    ----------
        Dict[str, List[str]]
            Per data model, the descriptions of its conflicting dataset mappings
    """
    labels_per_code = defaultdict(set)
    codes_per_label = defaultdict(set)
    for (
        data_models_metadata
    ) in data_models_metadata_per_worker.data_models_metadata_per_worker.values():
        for (
            data_model,
            model_metadata,
        ) in data_models_metadata.data_models_metadata.items():
            if not model_metadata.cdes or not model_metadata.attributes:
                continue
            for dataset in model_metadata.dataset_infos:
                labels_per_code[(data_model, dataset.code)].add(dataset.label)
                codes_per_label[(data_model, dataset.label)].add(dataset.code)

    conflict_descriptions = defaultdict(list)
    for (data_model, code), labels in labels_per_code.items():
        if len(labels) > 1:
            conflict_descriptions[data_model].append(
                f"dataset code '{code}' is mapped to labels {sorted(labels)}"
            )
    for (data_model, label), codes in codes_per_label.items():
        if len(codes) > 1:
            conflict_descriptions[data_model].append(
                f"dataset label '{label}' is mapped to codes {sorted(codes)}"
            )
    return dict(conflict_descriptions)


def _remove_incompatible_data_models_from_data_models_metadata_per_worker(
    data_models_metadata_per_worker: DataModelsMetadataPerWorker,
    logger: Logger,
) -> DataModelsMetadataPerWorker:
    """
    Each worker has its own data models definition.
    We need to check for each data model if the definitions across all workers is the same.
    If the data model is not the same across all workers containing it, we log the incompatibility.
    Data models whose dataset code to label mappings conflict across workers are
    incompatible as well, since the aggregated catalog cannot route to them safely.
    The data models with similar definitions across all workers are returned.
    Parameters
    ----------
        data_models_metadata_per_worker: DataModelsMetadataPerWorker
    Returns
    ----------
        DataModelsMetadataPerWorker
            The data_models_metadata_per_worker but with removed the incompatible data models
    """
    validation_dictionary = {}

    incompatible_data_models = []
    conflict_descriptions_per_data_model = _find_dataset_code_label_conflicts(
        data_models_metadata_per_worker
    )
    for (
        data_model,
        conflict_descriptions,
    ) in conflict_descriptions_per_data_model.items():
        incompatible_data_models.append(data_model)
        _log_dataset_code_label_conflicts(data_model, conflict_descriptions, logger)
    for (
        worker_id,
        data_models_metadata,
    ) in data_models_metadata_per_worker.data_models_metadata_per_worker.items():
        for (
            data_model,
            data_model_metadata,
        ) in data_models_metadata.data_models_metadata.items():
            if (
                data_model in incompatible_data_models
                or not data_model_metadata.cdes
                or not data_model_metadata.attributes
            ):
                continue

            if data_model in validation_dictionary:
                valid_worker_id, valid_cdes = validation_dictionary[data_model]
                if not valid_cdes == data_model_metadata.cdes:
                    workers = [worker_id, valid_worker_id]
                    incompatible_data_models.append(data_model)
                    _log_incompatible_data_models(
                        workers,
                        data_model,
                        [data_model_metadata.cdes, valid_cdes],
                        logger,
                    )
                    break
            else:
                validation_dictionary[data_model] = (
                    worker_id,
                    data_model_metadata.cdes,
                )

    return DataModelsMetadataPerWorker(
        data_models_metadata_per_worker={
            worker_id: DataModelsMetadata(
                data_models_metadata={
                    data_model: data_model_metadata
                    for data_model, data_model_metadata in data_models_metadata.data_models_metadata.items()
                    if data_model not in incompatible_data_models
                    and data_model_metadata.cdes
                    and data_model_metadata.attributes
                }
            )
            for worker_id, data_models_metadata in data_models_metadata_per_worker.data_models_metadata_per_worker.items()
        }
    )


def _log_worker_changes(old_workers, new_workers, logger):
    old_workers_per_worker_id = {worker.id: worker for worker in old_workers}
    new_workers_per_worker_id = {worker.id: worker for worker in new_workers}
    added_workers = set(new_workers_per_worker_id.keys()) - set(
        old_workers_per_worker_id.keys()
    )
    for worker in added_workers:
        log_worker_joined_federation(logger, worker)
    removed_workers = set(old_workers_per_worker_id.keys()) - set(
        new_workers_per_worker_id.keys()
    )
    for worker in removed_workers:
        log_worker_left_federation(logger, worker)


def _log_data_model_changes(old_data_models, new_data_models, logger):
    added_data_models = new_data_models.keys() - old_data_models.keys()
    for data_model in added_data_models:
        log_datamodel_added(data_model, logger)
    removed_data_models = old_data_models.keys() - new_data_models.keys()
    for data_model in removed_data_models:
        log_datamodel_removed(data_model, logger)


def _log_dataset_changes(old_datasets_locations, new_datasets_locations, logger):
    _log_datasets_added(old_datasets_locations, new_datasets_locations, logger)
    _log_datasets_removed(old_datasets_locations, new_datasets_locations, logger)


def _log_datasets_added(old_datasets_locations, new_datasets_locations, logger):
    for data_model in new_datasets_locations:
        added_datasets = new_datasets_locations[data_model].keys()
        if data_model in old_datasets_locations:
            added_datasets -= old_datasets_locations[data_model].keys()
        for dataset in added_datasets:
            log_dataset_added(
                data_model,
                dataset,
                logger,
                new_datasets_locations[data_model][dataset],
            )


def _log_datasets_removed(old_datasets_locations, new_datasets_locations, logger):
    for data_model in old_datasets_locations:
        removed_datasets = old_datasets_locations[data_model].keys()
        if data_model in new_datasets_locations:
            removed_datasets -= new_datasets_locations[data_model].keys()
        for dataset in removed_datasets:
            log_dataset_removed(
                data_model,
                dataset,
                logger,
                old_datasets_locations[data_model][dataset],
            )


def _log_incompatible_data_models(workers, data_model, conflicting_cdes, logger):
    logger.info(
        f"""Workers: '[{", ".join(workers)}]' on data model '{data_model}' have incompatibility on the following cdes: '[{", ".join([cdes.__str__() for cdes in conflicting_cdes])}]' """
    )


def _log_duplicated_dataset(workers, data_model, dataset, logger):
    logger.info(
        f"Dataset '{dataset.label}' of the data_model: '{data_model}' is not unique in the federation. "
        f"Workers that contain the dataset: '[{', '.join(workers)}]'"
    )


def _log_dataset_code_label_conflicts(data_model, conflict_descriptions, logger):
    logger.info(
        f"Data model '{data_model}' has conflicting dataset mappings across workers: "
        f"[{', '.join(conflict_descriptions)}]. "
        f"The data model is dropped from the federation registry."
    )
