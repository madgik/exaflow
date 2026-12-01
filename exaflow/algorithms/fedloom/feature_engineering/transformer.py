"""Named-column handling shared by numerical feature transformers."""

from exaflow.algorithms.fedloom.exceptions import FedErrorReason
from exaflow.algorithms.fedloom.exceptions import FedTypeError
from exaflow.algorithms.fedloom.exceptions import FedValueError
from exaflow.algorithms.fedloom.utils.interfaces import Transformer
from exaflow.algorithms.fedloom.validation import check_dataframe
from exaflow.algorithms.fedloom.validation import check_fitted


class FeatureTransformer(Transformer):
    """Select numerical columns without mutating the caller's dataframe."""

    def _feature_names(self, categorical_vars, numerical_vars):
        if not isinstance(categorical_vars, list) or not isinstance(
            numerical_vars, (list, type(None))
        ):
            raise FedTypeError(FedErrorReason.TRANSFORMER_VARIABLE_LISTS_REQUIRED)
        if categorical_vars:
            raise FedValueError(FedErrorReason.TRANSFORMER_NUMERICAL_VARIABLES_REQUIRED)
        names = list(numerical_vars or [])
        if (
            not names
            or any(not isinstance(name, str) or not name.strip() for name in names)
            or len(set(names)) != len(names)
        ):
            raise FedValueError(FedErrorReason.TRANSFORMER_FEATURE_NAMES_INVALID)
        return names

    def _select_data(self, data, names):
        check_dataframe(data, names)
        if not data.columns.is_unique:
            raise FedValueError(FedErrorReason.DATAFRAME_COLUMNS_DUPLICATED)
        return data.loc[:, names]

    def _fit_data(self, data, categorical_vars, numerical_vars):
        return self._select_data(
            data, self._feature_names(categorical_vars, numerical_vars)
        )

    def _transform_data(self, data, categorical_vars, numerical_vars):
        names = self.get_feature_names_out(
            categorical_vars=categorical_vars, numerical_vars=numerical_vars
        )
        return self._select_data(data, names)

    def get_feature_names_out(self, *, categorical_vars, numerical_vars=None):
        check_fitted(self, "feature_names_in_")
        names = self._feature_names(categorical_vars, numerical_vars)
        if names != self.feature_names_in_:
            raise FedValueError(FedErrorReason.TRANSFORMER_FEATURE_SCHEMA_MISMATCH)
        return names

    def fit_transform(self, *, agg_client, data, categorical_vars, numerical_vars=None):
        self.fit(
            agg_client=agg_client,
            data=data,
            categorical_vars=categorical_vars,
            numerical_vars=numerical_vars,
        )
        return self.transform(
            data, categorical_vars=categorical_vars, numerical_vars=numerical_vars
        )
