import asyncio
import json
from ipaddress import IPv4Address
from logging import Logger
from typing import Protocol

import grpc
from google.protobuf import json_format

from exaflow.controller.services.controller_shutdown import register_inflight_rpc
from exaflow.controller.services.errors import WorkerTaskTimeoutError
from exaflow.controller.services.errors import WorkerUnresponsiveError
from exaflow.controller.worker_client.app import WorkerClientConnectionError
from exaflow.controller.worker_client.app import WorkerClientFactory
from exaflow.controller.worker_client.app import WorkerClientTimeoutException
from exaflow.protos.worker import worker_pb2
from exaflow.udf_result_serialization import UDF_RESULT_FORMAT_JSON_BYTES_V1
from exaflow.udf_result_serialization import decode_udf_result
from exaflow.worker_communication import CommonDataElement
from exaflow.worker_communication import CommonDataElements
from exaflow.worker_communication import DataModelAttributes
from exaflow.worker_communication import DatasetInfo
from exaflow.worker_communication import DatasetsInfoPerDataModel
from exaflow.worker_communication import FlowerPreparation
from exaflow.worker_communication import WorkerInfo


def translate_worker_error(exc: Exception) -> Exception:
    """Return the error the HTTP layer documents for a failed worker call."""
    if isinstance(exc, WorkerClientTimeoutException):
        return WorkerTaskTimeoutError()
    if isinstance(exc, WorkerClientConnectionError):
        return WorkerUnresponsiveError()
    return exc


class RunUdfCall:
    """One started ``RunUdf``. The handler and the gRPC future stay on the call.

    The flow engine starts a call per worker, then waits with ``result``.
    ``cancel`` stops a sibling whose RPC is still outstanding.
    """

    def __init__(self, handler: "WorkerTasksHandler", future: grpc.Future):
        self.handler = handler
        self.future = future

    def add_done_callback(self, fn) -> None:
        self.future.add_done_callback(fn)

    def cancel(self) -> bool:
        return bool(self.future.cancel())

    def result(self) -> dict:
        response = self.handler._client().finish_call("RunUdf", self.future)
        if response.result_format != UDF_RESULT_FORMAT_JSON_BYTES_V1:
            raise ValueError(
                f"Unsupported RunUdfResponse result format: {response.result_format!r}"
            )
        return decode_udf_result(response.result)


class Exareme3Tasks(Protocol):
    @property
    def worker_id(self) -> str: ...

    def run_udf(
        self,
        request_id: str,
        udf_registry_key: str,
        kw_args: dict,
        system_args: dict,
        timeout: int,
    ) -> RunUdfCall: ...


class FlowerTasks(Protocol):
    @property
    def worker_id(self) -> str: ...

    async def prepare_flower(
        self, request_id: str, preparation: FlowerPreparation, timeout: float
    ) -> worker_pb2.PrepareFlowerResponse: ...


def _proto_worker_to_model(worker: worker_pb2.WorkerInfo) -> WorkerInfo:
    return WorkerInfo(
        id=worker.id,
        ip=IPv4Address(worker.ip),
        port=worker.port,
    )


def _proto_datasets_to_model(
    response: worker_pb2.ListDatasetsPerDataModelResponse,
) -> DatasetsInfoPerDataModel:
    datasets_info = {}
    for data_model in response.datasets_info:
        datasets_info[data_model.data_model] = [
            DatasetInfo(
                code=dataset.code,
                label=dataset.label,
                variables=list(dataset.variables or []),
            )
            for dataset in data_model.datasets
        ]
    return DatasetsInfoPerDataModel(datasets_info_per_data_model=datasets_info)


def _proto_common_data_elements(
    response: worker_pb2.GetDataModelCdesResponse,
) -> CommonDataElements:
    values = {}
    for code, element in response.cdes.values.items():
        # The repeated proto field preserves the declared level order.
        enumerations = {level.code: level.label for level in element.enumerations}
        values[code] = CommonDataElement(
            code=element.code,
            label=element.label,
            type=element.type,
            enumerations=enumerations or None,
            min=element.min.value if element.HasField("min") else None,
            max=element.max.value if element.HasField("max") else None,
        )
    return CommonDataElements(values=values)


def _proto_attributes_to_model(
    response: worker_pb2.GetDataModelAttributesResponse,
) -> DataModelAttributes:
    properties = (
        json_format.MessageToDict(
            response.attributes.properties, preserving_proto_field_name=True
        )
        if response.attributes.properties
        else {}
    )
    return DataModelAttributes(
        tags=list(response.attributes.tags or []), properties=properties
    )


class WorkerTasksHandler:
    def __init__(
        self, worker_queue_addr: str, logger: Logger, *, worker_id: str | None = None
    ):
        self._worker_queue_addr = worker_queue_addr
        self._logger = logger
        self._worker_id = worker_id

    @property
    def worker_id(self) -> str:
        if self._worker_id is None:
            raise ValueError("Worker identity is unavailable during discovery.")
        return self._worker_id

    def _client(self):
        return WorkerClientFactory().get_client(self._worker_queue_addr)

    def get_worker_info(
        self, request_id: str, timeout: int, *, cancel_on_shutdown: bool = False
    ) -> WorkerInfo:
        response = self._client().call(
            "GetWorkerInfo",
            worker_pb2.GetWorkerInfoRequest(request_id=request_id),
            timeout,
            cancel_on_shutdown=cancel_on_shutdown,
        )
        return _proto_worker_to_model(response.worker)

    def get_worker_datasets_per_data_model(
        self,
        request_id: str,
        timeout: int,
        *,
        cancel_on_shutdown: bool = False,
    ) -> DatasetsInfoPerDataModel:
        response = self._client().call(
            "ListDatasetsPerDataModel",
            worker_pb2.ListDatasetsPerDataModelRequest(request_id=request_id),
            timeout,
            cancel_on_shutdown=cancel_on_shutdown,
        )
        return _proto_datasets_to_model(response)

    def get_data_model_cdes(
        self,
        request_id: str,
        data_model: str,
        timeout: int,
        *,
        cancel_on_shutdown: bool = False,
    ) -> CommonDataElements:
        response = self._client().call(
            "GetDataModelCdes",
            worker_pb2.GetDataModelRequest(
                request_id=request_id, data_model=data_model
            ),
            timeout,
            cancel_on_shutdown=cancel_on_shutdown,
        )
        return _proto_common_data_elements(response)

    def get_data_model_attributes(
        self,
        request_id: str,
        data_model: str,
        timeout: int,
        *,
        cancel_on_shutdown: bool = False,
    ) -> DataModelAttributes:
        response = self._client().call(
            "GetDataModelAttributes",
            worker_pb2.GetDataModelRequest(
                request_id=request_id, data_model=data_model
            ),
            timeout,
            cancel_on_shutdown=cancel_on_shutdown,
        )
        return _proto_attributes_to_model(response)

    def healthcheck(
        self,
        request_id: str,
        check_db: bool,
        timeout: int,
        *,
        cancel_on_shutdown: bool = False,
    ) -> None:
        self._client().call(
            "Healthcheck",
            worker_pb2.HealthcheckRequest(request_id=request_id, check_db=check_db),
            timeout,
            cancel_on_shutdown=cancel_on_shutdown,
        )

    def run_udf(
        self,
        request_id: str,
        udf_registry_key: str,
        kw_args: dict,
        system_args: dict,
        timeout: int,
    ) -> RunUdfCall:
        future = self._client().start_call(
            "RunUdf",
            worker_pb2.RunUdfRequest(
                request_id=request_id,
                udf_registry_key=udf_registry_key,
                # JSON bytes keep integer codes exact and preserve key order.
                kw_args=json.dumps(kw_args).encode("utf-8"),
                system_args=json.dumps(system_args).encode("utf-8"),
            ),
            timeout,
        )
        # Register analysis UDFs so shutdown can cancel them.
        register_inflight_rpc(future)
        return RunUdfCall(self, future)

    async def prepare_flower(
        self, request_id: str, preparation: FlowerPreparation, timeout: float
    ) -> worker_pb2.PrepareFlowerResponse:
        client = self._client()
        future = client.start_call(
            "PrepareFlower",
            worker_pb2.PrepareFlowerRequest(
                request_id=request_id,
                preparation=preparation.model_dump_json().encode(),
            ),
            timeout,
        )
        register_inflight_rpc(future)
        # gRPC invokes callbacks on its own thread. Keep the event loop free.
        loop = asyncio.get_running_loop()
        done = asyncio.Event()
        future.add_done_callback(lambda _: loop.call_soon_threadsafe(done.set))
        try:
            await done.wait()
        except asyncio.CancelledError:
            future.cancel()
            raise
        return client.finish_call("PrepareFlower", future)
