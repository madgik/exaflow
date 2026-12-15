"""Max-absolute scaling fitted from pooled extrema."""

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


class MaxAbsScaler(FeatureTransformer):
    def _validate_parameters(self, maximum, scale, feature_count):
        try:
            maximum = as_numeric_array(maximum, input_name="Fitted absolute maximum")
            scale = as_numeric_array(scale, input_name="Fitted scale")
        except FedValueError as exc:
            if exc.reason is not FedErrorReason.NUMERIC_VALUES_REQUIRED:
                raise
            raise FedStateError(
                FedErrorReason.MAXABS_SCALER_FITTED_PARAMETERS_INVALID
            ) from exc
        if (
            maximum.shape != (feature_count,)
            or scale.shape != (feature_count,)
            or not np.isfinite(maximum).all()
            or not np.isfinite(scale).all()
            or np.any(maximum < 0)
            or np.any(scale <= 0)
        ):
            raise FedStateError(FedErrorReason.MAXABS_SCALER_FITTED_PARAMETERS_INVALID)
        return maximum, scale

    def fit(self, *, agg_client, data, categorical_vars, numerical_vars=None) -> None:
        selected = self._fit_data(data, categorical_vars, numerical_vars)
        array, _ = as_2d_numeric(selected)
        maximum = np.asarray(
            NumpyAggregator(agg_client).global_max(np.abs(array)), dtype=float
        )
        if maximum.shape != (array.shape[1],):
            raise FedValueError(FedErrorReason.MAXABS_SCALER_STATISTICS_INVALID)
        if np.isnan(maximum).any():
            raise FedObservationError(
                FedErrorReason.NUMERICAL_FEATURE_OBSERVATIONS_REQUIRED
            )
        if not np.isfinite(maximum).all() or np.any(maximum < 0):
            raise FedValueError(FedErrorReason.MAXABS_SCALER_STATISTICS_INVALID)
        scale = np.where(maximum == 0, 1.0, maximum)
        self.max_abs_ = maximum
        self.scale_ = scale
        self.feature_names_in_ = list(selected.columns)

    def transform(self, data, *, categorical_vars, numerical_vars=None) -> np.ndarray:
        selected = self._transform_data(data, categorical_vars, numerical_vars)
        check_fitted(self, "max_abs_", "scale_")
        array, _ = as_2d_numeric(selected)
        _, scale = self._validate_parameters(self.max_abs_, self.scale_, array.shape[1])
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            result = array / scale
        if not np.isfinite(result[~np.isnan(array)]).all():
            raise FedValueError(FedErrorReason.NUMERICAL_TRANSFORM_OUTPUT_INVALID)
        return result
