import functools
import inspect
from typing import Optional

from exaflow.aggregation_clients.exareme3_udf_aggregation_client import (
    Exareme3UDFAggregationClient as AggregationClient,
)
from exaflow.algorithms.exareme3.utils.error_translation import translate_fedloom_error
from exaflow.algorithms.exareme3.utils.metadata_enums import enforce_enum_order
from exaflow.algorithms.exareme3.utils.registry import AGGREGATION_CLIENT_PARAMETER_NAME
from exaflow.algorithms.exareme3.utils.registry import exareme3_registry
from exaflow.algorithms.fedloom.exceptions import FedError
from exaflow.worker.exareme3 import data_preparation
from exaflow.worker.exareme3.lazy_aggregation import lazy_agg
from exaflow.worker.utils.logger import get_logger
from exaflow.worker.utils.logger import initialise_logger
from exaflow.worker_communication import AnalysisExecutionError
from exaflow.worker_communication import BadUserInput
from exaflow.worker_communication import InsufficientDataError
from exaflow.worker_communication import RunUdfSystemArgs


@initialise_logger
def run_udf(
    request_id,
    udf_registry_key: str,
    kw_args: dict,
    system_args: RunUdfSystemArgs,
):
    udf = _get_udf_or_raise(udf_registry_key)
    udf = _wrap_udf_with_lazy_aggregation_if_enabled(udf_registry_key, udf)
    preprocessing = system_args.preprocessing
    metadata = enforce_enum_order(system_args.metadata)
    agg_client = data_preparation.create_aggregation_client_if_required(
        request_id=request_id,
        context_id=system_args.context_id,
        requires_aggregation=exareme3_registry.aggregation_server_required(
            udf_registry_key
        ),
        preprocessing=preprocessing,
    )

    try:
        data, metadata = data_preparation.prepare_data(
            inputdata=system_args.inputdata,
            include_dataset=system_args.add_dataset_variable,
            metadata=metadata,
            preprocessing=preprocessing,
            agg_client=agg_client,
        )
        data_preparation.check_min_rows_or_raise(
            data=data,
            check_min_rows=exareme3_registry.min_rows_check_required(udf_registry_key),
        )
        return _execute_udf(
            udf=udf,
            kw_args=kw_args,
            data=data,
            metadata=metadata,
            agg_client=agg_client,
            inject_agg_client=exareme3_registry.aggregation_server_required(
                udf_registry_key
            ),
        )
    except InsufficientDataError:
        data_preparation.unregister_aggregation_client(agg_client)
        raise
    except FedError as e:
        error = translate_fedloom_error(e)
        log_message = (
            "Insufficient data for computation."
            if isinstance(error, InsufficientDataError)
            else str(error)
        )
        logger = get_logger()
        logger.info(
            f"Algorithm failure while calling udf. (request_id={request_id})(udf={udf_registry_key})(error={log_message})"
        )
        data_preparation.unregister_aggregation_client(agg_client)
        raise error from e
    except (BadUserInput, AnalysisExecutionError) as e:
        get_logger().info(
            f"Analysis failure while calling udf. (request_id={request_id})(udf={udf_registry_key})(error={e})"
        )
        data_preparation.unregister_aggregation_client(agg_client)
        raise
    except TypeError as e:
        logger = get_logger()
        logger.error(
            f"Error calling udf. (udf={udf_registry_key})({kw_args=})({system_args=})(error={e})"
        )
        raise
    finally:
        if agg_client:
            agg_client.close()


def _get_udf_or_raise(udf_registry_key: str):
    udf = exareme3_registry.get_func(udf_registry_key)
    if not udf:
        error_msg = f"udf '{udf_registry_key}' not found in EXAREME3_REGISTRY."
        raise ImportError(error_msg)
    return udf


# Rewrite once per UDF: the AST rewrite re-parses source and rebinds module globals.
@functools.lru_cache(maxsize=None)
def _wrap_udf_with_lazy_aggregation_if_enabled(udf_registry_key: str, udf):
    if exareme3_registry.lazy_aggregation_enabled(udf_registry_key):
        return lazy_agg(udf)
    return udf


def _execute_udf(
    *,
    udf,
    kw_args: dict,
    data,
    metadata: dict,
    agg_client: Optional[AggregationClient],
    inject_agg_client: bool,
):
    udf_signature = inspect.signature(udf)
    if (
        agg_client
        and inject_agg_client
        and AGGREGATION_CLIENT_PARAMETER_NAME in udf_signature.parameters
    ):
        kw_args[AGGREGATION_CLIENT_PARAMETER_NAME] = agg_client
    kw_args["data"] = data
    if "metadata" in udf_signature.parameters:
        kw_args["metadata"] = metadata
    return udf(**kw_args)
