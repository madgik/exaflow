"""Shared numerical utilities for fitted numerical transformers."""

from typing import Any

import numpy as np
import pandas as pd

from exaflow.algorithms.fedloom.exceptions import FedErrorReason
from exaflow.algorithms.fedloom.exceptions import FedObservationError
from exaflow.algorithms.fedloom.exceptions import FedValueError
from exaflow.algorithms.fedloom.utils import as_numeric_array
from exaflow.algorithms.fedloom.utils.agg_client import AggregationClient
from exaflow.algorithms.fedloom.validation import check_dimensions


def reject_infinite(array: np.ndarray) -> None:
    if np.isinf(array).any():
        raise FedValueError(FedErrorReason.NUMERICAL_INPUT_INFINITE)


def require_nonnegative(array: np.ndarray, *, method: str) -> None:
    """Check a pointwise domain locally; NaNs remain supported missing values."""
    if np.any(array < 0):
        raise FedObservationError(
            FedErrorReason.NUMERICAL_TRANSFORM_NONNEGATIVE_REQUIRED,
            method=method,
        )


def as_2d_numeric(data: Any, *, name: str = "Input") -> tuple[np.ndarray, bool]:
    if isinstance(data, pd.DataFrame):
        try:
            array = data.to_numpy(dtype=float, na_value=np.nan)
        except (TypeError, ValueError, OverflowError) as exc:
            raise FedValueError(
                FedErrorReason.NUMERIC_VALUES_REQUIRED, input_name=name
            ) from exc
    else:
        array = as_numeric_array(data, input_name=name)
    reject_infinite(array)
    if array.ndim == 1:
        return array.reshape(-1, 1).copy(), True
    check_dimensions(array, (2,), input_name=name)
    if array.shape[1] == 0:
        raise FedValueError(FedErrorReason.NUMERICAL_FEATURES_REQUIRED, input_name=name)
    return array.copy(), False


def global_sum_count(
    array: np.ndarray, agg_client: AggregationClient
) -> tuple[np.ndarray, np.ndarray]:
    valid = ~np.isnan(array)
    local_sum = np.nansum(array, axis=0).astype(float)
    local_count = valid.sum(axis=0).astype(float)
    total_sum = np.asarray(agg_client.sum(local_sum), dtype=float)
    total_count = np.asarray(agg_client.sum(local_count), dtype=float)
    return total_sum, total_count


def global_population_scale(
    array: np.ndarray, agg_client: AggregationClient
) -> tuple[np.ndarray, np.ndarray]:
    total_sum, total_count = global_sum_count(array, agg_client)
    if np.any(total_count <= 0):
        raise FedObservationError(
            FedErrorReason.NUMERICAL_FEATURE_OBSERVATIONS_REQUIRED
        )
    mean = total_sum / total_count
    deviations = array - mean
    local_statistics = np.concatenate(
        (np.nansum(deviations**2, axis=0), np.nansum(deviations, axis=0))
    )
    total_squared, correction = np.split(
        np.asarray(agg_client.sum(local_statistics), dtype=float), 2
    )
    variance = (total_squared - correction**2 / total_count) / total_count
    if not np.isfinite(mean).all() or not np.isfinite(variance).all():
        raise FedValueError(FedErrorReason.STANDARD_SCALER_STATISTICS_INVALID)
    variance = np.maximum(variance, 0.0)
    eps = np.finfo(float).eps
    error_bound = total_count * eps * variance + (total_count * mean * eps) ** 2
    scale = np.where(variance <= error_bound, 1.0, np.sqrt(variance))
    return mean, scale
