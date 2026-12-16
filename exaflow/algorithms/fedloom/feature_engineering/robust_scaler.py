"""Median/IQR scaling using the shared refined-histogram percentiles."""

import numpy as np
import pandas as pd

from exaflow.algorithms.fedloom.exceptions import FedErrorReason
from exaflow.algorithms.fedloom.exceptions import FedObservationError
from exaflow.algorithms.fedloom.exceptions import FedStateError
from exaflow.algorithms.fedloom.exceptions import FedValueError
from exaflow.algorithms.fedloom.feature_engineering.numerical_utils import as_2d_numeric
from exaflow.algorithms.fedloom.feature_engineering.transformer import (
    FeatureTransformer,
)
from exaflow.algorithms.fedloom.statistics.percentile import Percentile
from exaflow.algorithms.fedloom.utils import as_numeric_array
from exaflow.algorithms.fedloom.utils.aggregators.numpy_aggregator import (
    NumpyAggregator,
)
from exaflow.algorithms.fedloom.validation import check_fitted


class RobustScaler(FeatureTransformer):
    def _validate_parameters(self, center, scale, feature_count):
        try:
            center = as_numeric_array(center, input_name="Fitted center")
            scale = as_numeric_array(scale, input_name="Fitted scale")
        except FedValueError as exc:
            if exc.reason is not FedErrorReason.NUMERIC_VALUES_REQUIRED:
                raise
            raise FedStateError(
                FedErrorReason.ROBUST_SCALER_FITTED_PARAMETERS_INVALID
            ) from exc
        if (
            center.shape != (feature_count,)
            or scale.shape != (feature_count,)
            or not np.isfinite(center).all()
            or not np.isfinite(scale).all()
            or np.any(scale <= 0)
        ):
            raise FedStateError(FedErrorReason.ROBUST_SCALER_FITTED_PARAMETERS_INVALID)
        return center, scale

    def fit(self, *, agg_client, data, categorical_vars, numerical_vars=None) -> None:
        selected = self._fit_data(data, categorical_vars, numerical_vars)
        array, _ = as_2d_numeric(selected)
        aggregator = NumpyAggregator(agg_client)
        offset = aggregator.global_min(array)
        if np.isnan(offset).any():
            raise FedObservationError(
                FedErrorReason.NUMERICAL_FEATURE_OBSERVATIONS_REQUIRED
            )
        if np.any(offset != 0):
            lossless = np.ones(array.shape[1], dtype=float)
            with np.errstate(over="ignore", invalid="ignore"):
                for column, value in enumerate(offset):
                    observed = array[:, column]
                    roundtrip = (observed - value) + value
                    lossless[column] = np.all(
                        np.isnan(observed) | (roundtrip == observed)
                    )
            # Every participant must use the same offset for each feature.
            # Empty/missing-only local columns contribute the neutral true flag.
            offset = np.where(aggregator.fed_min(lossless) == 1.0, offset, 0.0)
        percentile = Percentile(aggregator)
        quantiles = np.empty((3, array.shape[1]))
        cdf = np.empty_like(quantiles)
        try:
            with np.errstate(over="raise", invalid="raise"):
                # Translate only when all original observations round-trip exactly.
                # Unsafe features retain their original numerical coordinates.
                array -= offset
                for row, q in enumerate((0.25, 0.5, 0.75)):
                    for column in range(array.shape[1]):
                        result = percentile.compute(pd.Series(array[:, column]), q)
                        if result is None:
                            raise FedValueError(
                                FedErrorReason.ROBUST_SCALER_STATISTICS_INVALID
                            )
                        quantiles[row, column], actual_q = result
                        cdf[row, column] = q if actual_q is None else actual_q
                quantiles += offset
                iqr = quantiles[2] - quantiles[0]
        except FloatingPointError as exc:
            raise FedValueError(
                FedErrorReason.ROBUST_SCALER_STATISTICS_INVALID
            ) from exc
        if (
            not np.isfinite(quantiles).all()
            or not np.isfinite(iqr).all()
            or np.any(np.diff(quantiles, axis=0) < 0)
            or not np.isfinite(cdf).all()
            or np.any((cdf < 0) | (cdf > 1))
        ):
            raise FedValueError(FedErrorReason.ROBUST_SCALER_STATISTICS_INVALID)
        scale = np.where(iqr == 0, 1.0, iqr)
        center, scale = self._validate_parameters(quantiles[1], scale, array.shape[1])
        # A failed initial fit/refit must not publish partial statistics or schema.
        self.center_ = center.copy()
        self.scale_ = scale
        self.quantiles_ = quantiles
        self.quantile_cdf_ = cdf
        self.feature_names_in_ = list(selected.columns)

    def transform(self, data, *, categorical_vars, numerical_vars=None) -> np.ndarray:
        selected = self._transform_data(data, categorical_vars, numerical_vars)
        check_fitted(self, "center_", "scale_")
        array, _ = as_2d_numeric(selected)
        center, scale = self._validate_parameters(
            self.center_, self.scale_, array.shape[1]
        )
        return (array - center) / scale
