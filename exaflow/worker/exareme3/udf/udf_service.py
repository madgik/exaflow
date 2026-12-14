import functools
import inspect
from typing import Any
from typing import Dict
from typing import List
from typing import Optional

import grpc

from exaflow import exareme3_preprocessing_step_classes
from exaflow.aggregation_clients.exareme3_udf_aggregation_client import (
    Exareme3UDFAggregationClient as AggregationClient,
)
from exaflow.algorithms.exareme3.utils.error_translation import translate_fedloom_error
from exaflow.algorithms.exareme3.utils.metadata_enums import enforce_enum_order
from exaflow.algorithms.exareme3.utils.preprocessing_step import PreprocessingRowEffect
from exaflow.algorithms.exareme3.utils.registry import AGGREGATION_CLIENT_PARAMETER_NAME
from exaflow.algorithms.exareme3.utils.registry import exareme3_registry
from exaflow.algorithms.fedloom.exceptions import FedError
from exaflow.algorithms.specifications import PreprocessingStepName
from exaflow.algorithms.utils.pandas_utils import convert_to_pandas_dataframe
from exaflow.worker import config as worker_config
from exaflow.worker.exareme3.lazy_aggregation import lazy_agg
from exaflow.worker.exareme3.udf.udf_db import load_algorithm_arrow_table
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
    data = _load_worker_data_for_udf(
        inputdata=system_args.inputdata,
        preprocessing=preprocessing,
        add_dataset_variable=system_args.add_dataset_variable,
    )
    agg_client = _create_aggregation_client_if_required(
        request_id=request_id,
        context_id=system_args.context_id,
        udf_registry_key=udf_registry_key,
        preprocessing=preprocessing,
    )

    try:
        data, metadata = _apply_preprocessing_steps_to_data_and_metadata(
            data=data,
            metadata=metadata,
            preprocessing=preprocessing,
            agg_client=agg_client,
        )
        _check_min_rows_or_raise(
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
        _unregister_aggregation_client(agg_client)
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
        _unregister_aggregation_client(agg_client)
        raise error from e
    except (BadUserInput, AnalysisExecutionError) as e:
        get_logger().info(
            f"Analysis failure while calling udf. (request_id={request_id})(udf={udf_registry_key})(error={e})"
        )
        _unregister_aggregation_client(agg_client)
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


def _create_aggregation_client_if_required(
    request_id,
    context_id,
    udf_registry_key: str,
    preprocessing: Optional[List[Dict[str, Any]]],
) -> Optional[AggregationClient]:
    if not (
        exareme3_registry.aggregation_server_required(udf_registry_key)
        or _preprocessing_requires_aggregation_server(preprocessing)
    ):
        return None
    agg_dns = worker_config.aggregation_server.dns
    return AggregationClient(
        request_id,
        context_id=context_id,
        aggregator_dns=agg_dns,
        max_message_mb=worker_config.grpc.max_message_mb,
        timeout=worker_config.worker_tasks.tasks_timeout,
    )


def _preprocessing_requires_aggregation_server(
    preprocessing: Optional[List[Dict[str, Any]]],
) -> bool:
    for preprocessing_step in preprocessing or []:
        preprocessing_step_name = preprocessing_step["name"]
        preprocessing_step_cls = exareme3_preprocessing_step_classes[
            preprocessing_step_name
        ]
        if preprocessing_step_cls.aggregation_server_required():
            return True
    return False


def _collect_extra_columns(preprocessing: Optional[List[Dict[str, Any]]]) -> set[str]:
    extra_columns = set()
    for preprocessing_step in preprocessing or []:
        preprocessing_step_name = preprocessing_step["name"]
        preprocessing_step_cls = exareme3_preprocessing_step_classes[
            preprocessing_step_name
        ]
        extra_columns.update(preprocessing_step_cls.required_input_variables())
    return extra_columns


def _load_worker_data_for_udf(
    *,
    inputdata,
    preprocessing: Optional[List[Dict[str, Any]]],
    add_dataset_variable: bool,
):
    include_dataset = False
    return load_algorithm_arrow_table(
        inputdata,
        include_dataset=(include_dataset or add_dataset_variable),
        extra_columns=_collect_extra_columns(preprocessing),
    )


def _check_min_rows_or_raise(
    *,
    data,
    check_min_rows: bool,
) -> None:
    if not check_min_rows:
        return

    num_rows = getattr(data, "num_rows", len(data))
    min_required = worker_config.privacy.minimum_row_count
    if num_rows >= min_required:
        return

    raise InsufficientDataError(
        f"Insufficient data returned {num_rows} rows; minimum required is {min_required}."
    )


def _unregister_aggregation_client(agg_client: Optional[AggregationClient]) -> None:
    # Best effort: a failed Unregister must not replace the error the caller is
    # about to raise. The controller skips a worker only on InsufficientDataError.
    if agg_client is None:
        return
    try:
        agg_client.unregister()
    except grpc.RpcError as exc:
        get_logger().warning(
            f"Could not unregister from aggregation server: {exc.code()} {exc.details()}"
        )


def _apply_preprocessing_steps_to_data_and_metadata(
    data,
    metadata: dict,
    preprocessing: Optional[List[Dict[str, Any]]],
    agg_client: Optional[AggregationClient],
):
    data = convert_to_pandas_dataframe(data)

    for step_config in preprocessing or []:
        name = step_config["name"]
        preprocessing_step_cls = exareme3_preprocessing_step_classes[name]
        variables = step_config["variables"]
        preprocessing_step = preprocessing_step_cls(
            variables=variables,
            params=step_config.get("parameters", {}),
        )
        _check_min_rows_or_raise(
            data=data,
            check_min_rows=preprocessing_step.check_min_rows,
        )
        columns = list(
            dict.fromkeys([*variables, *preprocessing_step.required_input_variables()])
        )
        missing = [column for column in columns if column not in data.columns]
        if missing:
            raise BadUserInput(
                f"Preprocessing step '{name}' requires unavailable columns: {missing}."
            )
        step_metadata = {
            column: metadata[column] for column in columns if column in metadata
        }
        transformed_data, transformed_metadata = (
            preprocessing_step.transform_data_and_metadata(
                data=data.loc[:, columns],
                metadata=step_metadata,
                agg_client=agg_client,
            )
        )
        row_effect = preprocessing_step.row_effect
        if row_effect == PreprocessingRowEffect.RESHAPE:
            _check_preprocessing_output_values(
                name,
                transformed_data,
                [*variables, *preprocessing_step.output_metadata],
            )
            data, metadata = transformed_data, transformed_metadata
            continue

        expected_index = data.index
        if row_effect == PreprocessingRowEffect.FILTER:
            expected_index = data.index[data.index.isin(transformed_data.index)]
        if not expected_index.is_unique or not expected_index.equals(
            transformed_data.index
        ):
            raise AnalysisExecutionError(
                f"Preprocessing step '{name}' misaligned rows."
            )
        output_names = preprocessing_step.output_metadata
        if set(output_names).intersection(data.columns):
            raise AnalysisExecutionError(
                f"Preprocessing step '{name}' overwrote a column."
            )
        changed_columns = [*preprocessing_step.updated_variables, *output_names]
        _check_preprocessing_output_values(name, transformed_data, changed_columns)

        if len(expected_index) != len(data):
            data = data.loc[expected_index]
        for column in changed_columns:
            data[column] = transformed_data[column]
        metadata = {
            **metadata,
            **{
                column: transformed_metadata[column]
                for column in changed_columns
                if column in transformed_metadata
            },
        }
    return data, metadata


def _check_preprocessing_output_values(name, data, columns):
    if name == PreprocessingStepName.MISSING_VALUES_HANDLER:
        return
    missing = data.loc[:, columns].isna().any()
    if missing.any():
        raise AnalysisExecutionError(
            f"Preprocessing step '{name}' produced missing values in columns: "
            f"{missing[missing].index.tolist()}."
        )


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
