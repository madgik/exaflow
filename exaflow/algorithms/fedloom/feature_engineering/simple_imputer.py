"""Pooled imputation with approved categorical vocabularies and fitted state."""

import json
from hashlib import sha256
from numbers import Real

import numpy as np
import pandas as pd

from exaflow.algorithms.fedloom.exceptions import FedErrorReason
from exaflow.algorithms.fedloom.exceptions import FedObservationError
from exaflow.algorithms.fedloom.exceptions import FedStateError
from exaflow.algorithms.fedloom.exceptions import FedValueError
from exaflow.algorithms.fedloom.feature_engineering.missing_value_transformer import (
    MissingValueTransformer,
)
from exaflow.algorithms.fedloom.feature_engineering.numerical_utils import as_2d_numeric
from exaflow.algorithms.fedloom.feature_engineering.numerical_utils import (
    global_sum_count,
)
from exaflow.algorithms.fedloom.statistics.percentile import Percentile
from exaflow.algorithms.fedloom.utils.aggregators.numpy_aggregator import (
    NumpyAggregator,
)
from exaflow.algorithms.fedloom.validation import check_choice
from exaflow.algorithms.fedloom.validation import check_fitted


def _category_key(value):
    if isinstance(value, np.generic):
        value = value.item()
    if type(value) not in (str, int, float, bool):
        return None
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return ("number" if type(value) in (int, float) else type(value).__name__), value


def _numeric_scalar(value):
    if not isinstance(value, Real) or isinstance(value, (bool, np.bool_)):
        return False
    try:
        return np.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _validate_categories(categories, categorical_vars):
    if not categorical_vars:
        if categories is not None and (not isinstance(categories, dict) or categories):
            raise FedValueError(FedErrorReason.IMPUTER_VOCABULARY_INVALID)
        return {}
    if not isinstance(categories, dict) or set(categories) != set(categorical_vars):
        raise FedValueError(FedErrorReason.IMPUTER_VOCABULARY_INVALID)
    result = {}
    for name in categorical_vars:
        vocabulary = categories[name]
        if not isinstance(vocabulary, (list, tuple)) or not vocabulary:
            raise FedValueError(FedErrorReason.IMPUTER_VOCABULARY_INVALID)
        keys = [_category_key(value) for value in vocabulary]
        if None in keys or len(set(keys)) != len(keys):
            raise FedValueError(FedErrorReason.IMPUTER_VOCABULARY_INVALID)
        result[name] = [key[1] for key in keys]
    return result


def _category_counts(selected, categories):
    counts = []
    for name, vocabulary in categories.items():
        positions = {_category_key(value): i for i, value in enumerate(vocabulary)}
        local = np.zeros(len(vocabulary), dtype=float)
        for value in selected.loc[selected[name].notna(), name]:
            key = _category_key(value)
            if key not in positions:
                raise FedValueError(FedErrorReason.IMPUTER_UNKNOWN_CATEGORY)
            local[positions[key]] += 1
        counts.append(local)
    return np.concatenate(counts) if counts else np.empty(0)


class SimpleImputer(MissingValueTransformer):
    def __init__(self, *, strategy="mean", fill_values=None, categories=None):
        self.strategy = strategy
        self.fill_values = fill_values
        self.categories = categories

    def _validate_statistics(self, statistics, names, categorical_vars, categories):
        try:
            statistics = np.asarray(statistics, dtype=object)
        except (TypeError, ValueError) as exc:
            raise FedStateError(FedErrorReason.IMPUTER_FITTED_STATE_INVALID) from exc
        if statistics.shape != (len(names),):
            raise FedStateError(FedErrorReason.IMPUTER_FITTED_STATE_INVALID)
        for name, value in zip(names, statistics):
            if name in categorical_vars:
                if _category_key(value) not in {
                    _category_key(v) for v in categories[name]
                }:
                    raise FedStateError(FedErrorReason.IMPUTER_FITTED_STATE_INVALID)
            elif not _numeric_scalar(value):
                raise FedStateError(FedErrorReason.IMPUTER_FITTED_STATE_INVALID)
        return statistics

    def fit(self, *, agg_client, data, categorical_vars, numerical_vars=None) -> None:
        selected = self._fit_data(data, categorical_vars, numerical_vars)
        names = list(selected.columns)
        numerical_vars = list(numerical_vars or [])
        check_choice(
            self.strategy,
            ("mean", "median", "most_frequent", "constant"),
            name="strategy",
        )
        if (self.strategy in {"mean", "median"} and categorical_vars) or (
            self.strategy == "most_frequent" and numerical_vars
        ):
            raise FedValueError(FedErrorReason.IMPUTER_STRATEGY_FEATURES_INVALID)
        fills = {} if self.fill_values is None else self.fill_values
        if (
            not isinstance(fills, dict)
            or set(fills) - set(names)
            or (fills and self.strategy != "constant")
        ):
            raise FedValueError(FedErrorReason.IMPUTER_FILL_VALUES_INVALID)
        categories = _validate_categories(self.categories, categorical_vars)
        local_counts = _category_counts(selected, categories)
        numeric = (
            as_2d_numeric(selected.loc[:, numerical_vars])[0]
            if numerical_vars
            else None
        )
        cdf = None
        if self.strategy == "constant":
            statistics = []
            for name in names:
                value = fills.get(name, 0)
                if name in categories:
                    if name not in fills or _category_key(value) not in {
                        _category_key(v) for v in categories[name]
                    }:
                        raise FedValueError(FedErrorReason.IMPUTER_FILL_VALUES_INVALID)
                elif not _numeric_scalar(value):
                    raise FedValueError(FedErrorReason.IMPUTER_FILL_VALUES_INVALID)
                statistics.append(value)
        elif self.strategy == "mean":
            sums, counts = global_sum_count(numeric, agg_client)
            if (
                sums.shape != (len(names),)
                or counts.shape != sums.shape
                or not np.isfinite(sums).all()
                or not np.isfinite(counts).all()
            ):
                raise FedValueError(FedErrorReason.IMPUTER_STATISTICS_INVALID)
            if np.any(counts <= 0):
                raise FedObservationError(
                    FedErrorReason.NUMERICAL_FEATURE_OBSERVATIONS_REQUIRED
                )
            statistics = sums / counts
        elif self.strategy == "median":
            aggregator = NumpyAggregator(agg_client)
            offset = aggregator.global_min(numeric)
            if np.isnan(offset).any():
                raise FedObservationError(
                    FedErrorReason.NUMERICAL_FEATURE_OBSERVATIONS_REQUIRED
                )
            percentile = Percentile(aggregator)
            statistics, cdf = [], []
            try:
                with np.errstate(over="raise", invalid="raise"):
                    numeric -= offset
                    for index in range(len(names)):
                        result = percentile.compute(pd.Series(numeric[:, index]), 0.5)
                        if result is None:
                            raise FedValueError(
                                FedErrorReason.IMPUTER_STATISTICS_INVALID
                            )
                        value, actual_q = result
                        statistics.append(value + offset[index])
                        cdf.append(0.5 if actual_q is None else actual_q)
            except FloatingPointError as exc:
                raise FedValueError(FedErrorReason.IMPUTER_STATISTICS_INVALID) from exc
        else:
            # Compare only approved metadata, never observations or discovered values.
            encoded = json.dumps(
                [names, categories], sort_keys=True, allow_nan=False
            ).encode()
            fingerprint = np.frombuffer(sha256(encoded).digest(), dtype=">u4").astype(
                float
            )
            if not np.array_equal(
                agg_client.min(fingerprint), agg_client.max(fingerprint)
            ):
                raise FedValueError(FedErrorReason.IMPUTER_CONFIGURATION_MISMATCH)
            counts = np.asarray(agg_client.sum(local_counts), dtype=float)
            if (
                counts.shape != local_counts.shape
                or not np.isfinite(counts).all()
                or np.any(counts < 0)
            ):
                raise FedValueError(FedErrorReason.IMPUTER_STATISTICS_INVALID)
            statistics, start = [], 0
            for vocabulary in categories.values():
                column = counts[start : start + len(vocabulary)]
                if not np.isfinite(column.sum()):
                    raise FedValueError(FedErrorReason.IMPUTER_STATISTICS_INVALID)
                if column.sum() <= 0:
                    raise FedObservationError(
                        FedErrorReason.NUMERICAL_FEATURE_OBSERVATIONS_REQUIRED
                    )
                statistics.append(vocabulary[int(np.argmax(column))])
                start += len(vocabulary)
        if (
            not categorical_vars
            and not np.isfinite(np.asarray(statistics, dtype=float)).all()
        ):
            raise FedValueError(FedErrorReason.IMPUTER_STATISTICS_INVALID)
        if cdf is not None and (
            not np.isfinite(cdf).all()
            or np.any((np.asarray(cdf) < 0) | (np.asarray(cdf) > 1))
        ):
            raise FedValueError(FedErrorReason.IMPUTER_STATISTICS_INVALID)
        statistics = self._validate_statistics(
            statistics, names, categorical_vars, categories
        )
        self.statistics_ = statistics
        self.categories_ = categories
        self.median_cdf_ = None if cdf is None else np.asarray(cdf)
        self._publish_schema(names, categorical_vars)

    def transform(self, data, *, categorical_vars, numerical_vars=None) -> np.ndarray:
        selected = self._transform_data(data, categorical_vars, numerical_vars)
        check_fitted(self, "statistics_", "categories_")
        try:
            categories = _validate_categories(self.categories_, categorical_vars)
        except FedValueError as exc:
            raise FedStateError(FedErrorReason.IMPUTER_FITTED_STATE_INVALID) from exc
        statistics = self._validate_statistics(
            self.statistics_, list(selected.columns), categorical_vars, categories
        )
        _category_counts(selected, categories)
        numerical_vars = list(numerical_vars or [])
        values = selected.to_numpy(dtype=object, na_value=np.nan, copy=True)
        if numerical_vars:
            values[:, len(categorical_vars) :] = as_2d_numeric(
                selected.loc[:, numerical_vars]
            )[0]
        missing = pd.isna(values)
        for index, value in enumerate(statistics):
            values[missing[:, index], index] = value
        return values if categorical_vars else values.astype(float)
