"""Min-max scaling fitted from pooled extrema, without replacing source data."""

import numpy as np

from exaflow.algorithms.fedloom.exceptions import FedErrorReason
from exaflow.algorithms.fedloom.exceptions import FedObservationError
from exaflow.algorithms.fedloom.exceptions import FedStateError
from exaflow.algorithms.fedloom.exceptions import FedValueError
from exaflow.algorithms.fedloom.feature_engineering.numerical_utils import as_2d_numeric
from exaflow.algorithms.fedloom.feature_engineering.transformer import (
    FeatureTransformer,
)
from exaflow.algorithms.fedloom.utils import as_numeric_array
from exaflow.algorithms.fedloom.utils.aggregators.numpy_aggregator import (
    NumpyAggregator,
)
from exaflow.algorithms.fedloom.validation import check_fitted
from exaflow.algorithms.fedloom.validation import check_interval


class MinMaxScaler(FeatureTransformer):
    def __init__(self, feature_range=(0.0, 1.0)):
        check_interval(feature_range, name="feature_range")
        self.feature_range = tuple(float(value) for value in feature_range)

    def _validate_parameters(self, minimum, maximum, scale, bounds, feature_count):
        try:
            minimum = as_numeric_array(minimum, input_name="Fitted minimum")
            maximum = as_numeric_array(maximum, input_name="Fitted maximum")
            scale = as_numeric_array(scale, input_name="Fitted scale")
            bounds = as_numeric_array(bounds, input_name="Fitted feature range")
        except FedValueError as exc:
            if exc.reason is not FedErrorReason.NUMERIC_VALUES_REQUIRED:
                raise
            raise FedStateError(
                FedErrorReason.MINMAX_SCALER_FITTED_PARAMETERS_INVALID
            ) from exc
        if (
            any(
                vector.shape != (feature_count,) or not np.isfinite(vector).all()
                for vector in (minimum, maximum, scale)
            )
            or bounds.shape != (2,)
            or not np.isfinite(bounds).all()
            or bounds[0] >= bounds[1]
            or np.any(maximum < minimum)
            or np.any(scale <= 0)
        ):
            raise FedStateError(FedErrorReason.MINMAX_SCALER_FITTED_PARAMETERS_INVALID)
        return minimum, maximum, scale, bounds

    def fit(self, *, agg_client, data, categorical_vars, numerical_vars=None) -> None:
        selected = self._fit_data(data, categorical_vars, numerical_vars)
        array, _ = as_2d_numeric(selected)
        check_interval(self.feature_range, name="feature_range")
        aggregator = NumpyAggregator(agg_client)
        minimum = np.asarray(aggregator.global_min(array), dtype=float)
        maximum = np.asarray(aggregator.global_max(array), dtype=float)
        if minimum.shape != (array.shape[1],) or maximum.shape != minimum.shape:
            raise FedValueError(FedErrorReason.MINMAX_SCALER_STATISTICS_INVALID)
        if np.isnan(minimum).any() or np.isnan(maximum).any():
            raise FedObservationError(
                FedErrorReason.NUMERICAL_FEATURE_OBSERVATIONS_REQUIRED
            )
        bounds = np.asarray(self.feature_range, dtype=float)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            width = maximum - minimum
            scale = (bounds[1] - bounds[0]) / np.where(width == 0, 1.0, width)
        if (
            not np.isfinite(minimum).all()
            or not np.isfinite(maximum).all()
            or not np.isfinite(width).all()
            or np.any(width < 0)
            or not np.isfinite(scale).all()
            or np.any(scale <= 0)
        ):
            raise FedValueError(FedErrorReason.MINMAX_SCALER_STATISTICS_INVALID)
        self.data_min_ = minimum
        self.data_max_ = maximum
        self.scale_ = scale
        self.feature_range_ = bounds
        self.feature_names_in_ = list(selected.columns)

    def transform(self, data, *, categorical_vars, numerical_vars=None) -> np.ndarray:
        selected = self._transform_data(data, categorical_vars, numerical_vars)
        check_fitted(self, "data_min_", "data_max_", "scale_", "feature_range_")
        array, _ = as_2d_numeric(selected)
        minimum, maximum, scale, bounds = self._validate_parameters(
            self.data_min_,
            self.data_max_,
            self.scale_,
            self.feature_range_,
            array.shape[1],
        )
        with np.errstate(over="ignore", invalid="ignore"):
            from_minimum = array - minimum
            from_maximum = array - maximum
            # Anchor near the selected endpoint to avoid cancelling its bound.
            # Constants retain the lower-anchor, unit-denominator convention.
            use_upper = (maximum != minimum) & (from_minimum > -from_maximum)
            result = np.where(
                use_upper,
                from_maximum * scale + bounds[1],
                from_minimum * scale + bounds[0],
            )
        if not np.isfinite(result[~np.isnan(array)]).all():
            raise FedValueError(FedErrorReason.NUMERICAL_TRANSFORM_OUTPUT_INVALID)
        return result
