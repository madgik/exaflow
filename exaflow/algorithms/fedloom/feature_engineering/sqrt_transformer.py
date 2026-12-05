"""Nonnegative square-root transformation without fitting collectives."""

import numpy as np

from exaflow.algorithms.fedloom.feature_engineering.numerical_utils import as_2d_numeric
from exaflow.algorithms.fedloom.feature_engineering.numerical_utils import (
    require_nonnegative,
)
from exaflow.algorithms.fedloom.feature_engineering.transformer import (
    FeatureTransformer,
)


class SqrtTransformer(FeatureTransformer):
    def _values(self, selected):
        array, _ = as_2d_numeric(selected)
        require_nonnegative(array, method="sqrt")
        return array

    def fit(self, *, agg_client, data, categorical_vars, numerical_vars=None) -> None:
        selected = self._fit_data(data, categorical_vars, numerical_vars)
        self._values(selected)
        self.feature_names_in_ = list(selected.columns)

    def transform(self, data, *, categorical_vars, numerical_vars=None) -> np.ndarray:
        selected = self._transform_data(data, categorical_vars, numerical_vars)
        array = self._values(selected)
        return np.sqrt(array, out=array)
