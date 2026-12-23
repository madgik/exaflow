"""Exareme3 data loading, preprocessing and aggregation helpers."""

from typing import Any
from typing import Dict
from typing import List
from typing import Optional

import grpc

from exaflow import exareme3_preprocessing_step_classes
from exaflow.aggregation_clients.exareme3_udf_aggregation_client import (
    Exareme3UDFAggregationClient as AggregationClient,
)
from exaflow.algorithms.exareme3.utils.preprocessing_step import PreprocessingRowEffect
from exaflow.algorithms.specifications import PreprocessingStepName
from exaflow.algorithms.utils.pandas_utils import convert_to_pandas_dataframe
from exaflow.worker import config as worker_config
from exaflow.worker.utils.data_loader import load_algorithm_arrow_table
from exaflow.worker.utils.logger import get_logger
from exaflow.worker_communication import AnalysisExecutionError
from exaflow.worker_communication import BadUserInput
from exaflow.worker_communication import InsufficientDataError


def create_aggregation_client_if_required(
    request_id,
    context_id,
    requires_aggregation: bool,
    preprocessing: Optional[List[Dict[str, Any]]],
) -> Optional[AggregationClient]:
    if not (
        requires_aggregation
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


def prepare_data(
    *, inputdata, metadata, preprocessing, agg_client, include_dataset=False
):
    """Run the native pipeline on one filtered dataset selection."""
    data = load_algorithm_arrow_table(
        inputdata=inputdata,
        include_dataset=include_dataset,
        extra_columns=_collect_extra_columns(preprocessing),
    )
    return _apply_preprocessing_steps_to_data_and_metadata(
        data=data, metadata=metadata, preprocessing=preprocessing, agg_client=agg_client
    )


def check_min_rows_or_raise(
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


def unregister_aggregation_client(agg_client: Optional[AggregationClient]) -> None:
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
        check_min_rows_or_raise(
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
