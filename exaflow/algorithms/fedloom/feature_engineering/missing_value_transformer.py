"""Named categorical/numerical schemas for missing-value transformers."""

from exaflow.algorithms.fedloom.exceptions import FedErrorReason
from exaflow.algorithms.fedloom.exceptions import FedTypeError
from exaflow.algorithms.fedloom.exceptions import FedValueError
from exaflow.algorithms.fedloom.feature_engineering.transformer import (
    FeatureTransformer,
)
from exaflow.algorithms.fedloom.validation import check_fitted


class MissingValueTransformer(FeatureTransformer):
    def _feature_names(self, categorical_vars, numerical_vars):
        if not isinstance(categorical_vars, list) or not isinstance(
            numerical_vars, (list, type(None))
        ):
            raise FedTypeError(FedErrorReason.TRANSFORMER_VARIABLE_LISTS_REQUIRED)
        return super()._feature_names([], [*categorical_vars, *(numerical_vars or [])])

    def get_feature_names_out(self, *, categorical_vars, numerical_vars=None):
        names = super().get_feature_names_out(
            categorical_vars=categorical_vars, numerical_vars=numerical_vars
        )
        check_fitted(self, "categorical_features_in_")
        if categorical_vars != self.categorical_features_in_:
            raise FedValueError(FedErrorReason.TRANSFORMER_FEATURE_SCHEMA_MISMATCH)
        return names

    def _publish_schema(self, columns, categorical_vars):
        self.categorical_features_in_ = list(categorical_vars)
        self.feature_names_in_ = list(columns)
