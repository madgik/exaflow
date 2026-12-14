"""One fixed-width missingness indicator per selected feature."""

import numpy as np
import pandas as pd

from exaflow.algorithms.fedloom.feature_engineering.missing_value_transformer import (
    MissingValueTransformer,
)
from exaflow.algorithms.fedloom.feature_engineering.numerical_utils import as_2d_numeric


class MissingIndicator(MissingValueTransformer):
    def _validate_numeric(self, selected, numerical_vars):
        if numerical_vars:
            return as_2d_numeric(selected.loc[:, numerical_vars])[0]

    def fit(self, *, agg_client, data, categorical_vars, numerical_vars=None) -> None:
        selected = self._fit_data(data, categorical_vars, numerical_vars)
        self._validate_numeric(selected, numerical_vars)
        self._publish_schema(selected.columns, categorical_vars)

    def transform(self, data, *, categorical_vars, numerical_vars=None) -> np.ndarray:
        selected = self._transform_data(data, categorical_vars, numerical_vars)
        numeric = self._validate_numeric(selected, numerical_vars)
        missing = pd.isna(selected).to_numpy()
        if numeric is not None:
            missing[:, len(categorical_vars) :] = np.isnan(numeric)
        return missing.astype(int)
