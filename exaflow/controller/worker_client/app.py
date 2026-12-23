import logging
import re
import threading
from typing import Any

import grpc

from exaflow.controller import config as ctrl_config
from exaflow.controller.services.controller_shutdown import register_inflight_rpc
from exaflow.controller.services.errors import ControllerShuttingDownError
from exaflow.grpc_options import grpc_max_message_size
from exaflow.grpc_options import grpc_message_options
from exaflow.protos.worker import worker_pb2_grpc
from exaflow.utils import Singleton
from exaflow.worker_communication import AnalysisExecutionError
from exaflow.worker_communication import BadUserInput
from exaflow.worker_communication import InsufficientDataError

LOGGER = logging.getLogger(__name__)
_GRPC_SIZE_RE = re.compile(r"\((\d+)\s+vs\.?\s+(\d+)\)")


def _format_mib(num_bytes: int) -> str:
    mib = num_bytes / (1024 * 1024)
    if abs(mib - round(mib)) < 0.05:
        return f"{round(mib):.0f} MiB"
    return f"{mib:.1f} MiB"


def _message_too_large_text(error_details: str, max_message_bytes: int) -> str:
    details = error_details or ""
    details_lower = details.lower()
    # The controller is the gRPC client: what it sends, or the worker receives,
    # is the request; what the worker sends, or the controller receives, is the
    # result.
    if "sent message larger" in details_lower:
        kind = "request" if "client:" in details_lower else "result"
    elif "received message larger" in details_lower:
        kind = "result" if "client:" in details_lower else "request"
    else:
        kind = "result"
    match = _GRPC_SIZE_RE.search(details)
    if match:
        sent = int(match.group(1))
        limit = int(match.group(2))
        return (
            f"{kind} too large ({sent} bytes / {_format_mib(sent)} > "
            f"{limit} bytes / {_format_mib(limit)}); reduce variables/levels"
        )
    return (
        f"{kind} too large (>{max_message_bytes} bytes / "
        f"{_format_mib(max_message_bytes)}); reduce variables/levels"
    )


class WorkerClientConnectionError(Exception):
    def __init__(self, connection_address: str, error_details: str):
        message = f"Connection Error: connection_address={connection_address} error_details={error_details}"
        super().__init__(message)


class WorkerMessageTooLargeError(Exception):
    def __init__(
        self, connection_address: str, error_details: str, max_message_bytes: int
    ):
        self.connection_address = connection_address
        self.error_details = error_details
        self.max_message_bytes = max_message_bytes
        self.message = _message_too_large_text(error_details, max_message_bytes)
        super().__init__(self.message)


class WorkerClientTimeoutException(Exception):
    def __init__(self, timeout_type: str, connection_address: str):
        message = f"Timeout Exception: timeout_type={timeout_type} connection_address={connection_address}"
        super().__init__(message)


class WorkerClient:
    def __init__(self, socket_addr: str):
        self._socket_addr = socket_addr
        self._max_message_bytes = grpc_max_message_size(ctrl_config.grpc.max_message_mb)
        self._channel = grpc.insecure_channel(
            socket_addr,
            options=grpc_message_options(ctrl_config.grpc.max_message_mb),
        )
        self._stub = worker_pb2_grpc.WorkerServiceStub(self._channel)

    def close(self) -> None:
        self._channel.close()

    def _handle_rpc_error(self, exc: grpc.RpcError) -> None:
        status_code = exc.code()
        details = exc.details() or ""
        if status_code == grpc.StatusCode.DEADLINE_EXCEEDED:
            raise WorkerClientTimeoutException(
                timeout_type=str(status_code), connection_address=self._socket_addr
            ) from exc

        if status_code == grpc.StatusCode.INVALID_ARGUMENT:
            raise BadUserInput(details)

        if status_code == grpc.StatusCode.FAILED_PRECONDITION:
            raise InsufficientDataError(details)

        if status_code == grpc.StatusCode.ABORTED:
            raise AnalysisExecutionError(details) from exc

        if status_code == grpc.StatusCode.INTERNAL:
            raise RuntimeError("Analysis execution failed.") from exc

        if status_code == grpc.StatusCode.RESOURCE_EXHAUSTED:
            raise WorkerMessageTooLargeError(
                connection_address=self._socket_addr,
                error_details=details or str(status_code),
                max_message_bytes=self._max_message_bytes,
            ) from exc

        raise WorkerClientConnectionError(
            connection_address=self._socket_addr,
            error_details=details or str(status_code),
        ) from exc

    def start_call(self, rpc_name: str, request: Any, timeout: float) -> grpc.Future:
        return getattr(self._stub, rpc_name).future(request, timeout=timeout)

    def finish_call(self, rpc_name: str, future: grpc.Future) -> Any:
        try:
            return future.result()
        except grpc.FutureCancelledError:
            # Not a grpc.RpcError. Only shutdown cancels a call that is waited on.
            raise ControllerShuttingDownError() from None
        except grpc.RpcError as exc:  # noqa: BLE001
            LOGGER.debug(
                "gRPC call %s to %s failed with status %s",
                rpc_name,
                self._socket_addr,
                exc.code(),
            )
            self._handle_rpc_error(exc)

    def call(
        self,
        rpc_name: str,
        request: Any,
        timeout: int,
        *,
        cancel_on_shutdown: bool = False,
    ):
        future = self.start_call(rpc_name, request, timeout)
        # Landscape metadata calls block executor threads that interpreter
        # shutdown joins. Registering them lets shutdown cancel the RPC.
        # Callers that release resources leave this off.
        if cancel_on_shutdown:
            register_inflight_rpc(future)
        return self.finish_call(rpc_name, future)


class WorkerClientFactory(metaclass=Singleton):
    def __init__(self):
        self._clients: dict[str, WorkerClient] = {}
        self._lock = threading.Lock()

    def get_client(self, socket_addr: str) -> WorkerClient:
        with self._lock:
            client = self._clients.get(socket_addr)
            if client is None:
                client = WorkerClient(socket_addr)
                self._clients[socket_addr] = client
            return client

    def retain_only(self, socket_addrs: set[str]) -> None:
        """
        Drop cached clients for addresses that are no longer in the federation.
        Channels are not closed explicitly, so in-flight calls on a dropped client
        can finish; gRPC releases the channel when the client is garbage collected.
        """
        with self._lock:
            self._clients = {
                addr: client
                for addr, client in self._clients.items()
                if addr in socket_addrs
            }
