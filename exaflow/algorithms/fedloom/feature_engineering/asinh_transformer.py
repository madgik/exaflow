"""Inverse hyperbolic sine with named columns and no fitting collectives."""

import numpy as np

from exaflow.algorithms.fedloom.feature_engineering.numerical_utils import as_2d_numeric
from exaflow.algorithms.fedloom.feature_engineering.transformer import (
    FeatureTransformer,
)


class AsinhTransformer(FeatureTransformer):
    def fit(self, *, agg_client, data, categorical_vars, numerical_vars=None) -> None:
        selected = self._fit_data(data, categorical_vars, numerical_vars)
        as_2d_numeric(selected)
        self.feature_names_in_ = list(selected.columns)

    def transform(self, data, *, categorical_vars, numerical_vars=None) -> np.ndarray:
        selected = self._transform_data(data, categorical_vars, numerical_vars)
        array, _ = as_2d_numeric(selected)
        # The shared converter owns this array; the caller's frame is unchanged.
        return np.arcsinh(array, out=array)
