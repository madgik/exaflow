"""Design-matrix coding of categorical covariates, chosen by variable type.

Every algorithm that turns categorical covariates into model columns builds its
column transformer here, so the coding rules live in one place:

* ``binary``  -> one 0/1 column directly from the declared [0, 1] integer codes,
  named ``var[1]``.
* ``ordinal`` -> one integer column ``0..K-1`` directly from the declared
  contiguous ascending ``0..K-1`` codes. The column keeps the variable name.
* ``nominal`` -> one-hot dummy columns with the first sorted level as reference,
  named ``var[level]``.

Binary and ordinal coding rely on the strict integer coding contract (binary
``[0, 1]``, ordinal contiguous ``0..K-1`` with ``K >= 2``). A missing value or a
value outside those codes raises an error instead of being coded silently, and
so does a binary or ordinal covariate with fewer than two observed values across
all workers after filtering (``BadUserInput`` naming the covariate). The
one-hot encoder is the only place nominal variables are dummy coded, and
nominal variables are never integer coded.
"""

from typing import Any
from typing import Dict
from typing import Iterable
from typing import List
from typing import Optional

import numpy as np
import pandas as pd

from exaflow.algorithms.exareme3.utils.stat_types import declared_levels
from exaflow.algorithms.fedloom.compose.column_transformer import ColumnTransformer
from exaflow.algorithms.fedloom.exceptions import FedErrorReason
from exaflow.algorithms.fedloom.exceptions import FedValueError
from exaflow.algorithms.fedloom.feature_engineering.one_hot_encoder import OneHotEncoder
from exaflow.algorithms.fedloom.utils.interfaces import Transformer
from exaflow.algorithms.fedloom.validation import check_dataframe
from exaflow.datatypes import StatType
from exaflow.datatypes import is_integer_code
from exaflow.datatypes import validate_enumeration_codes
from exaflow.worker_communication import BadUserInput


class _ObservedVariationMixin:
    """Fails the analysis when a covariate has fewer than two observed values.

    A binary or ordinal covariate that is constant after filtering is collinear
    with the intercept and cannot be estimated. The observed values are united
    across all workers, so the check is global, and the error stops the analysis.
    """

    def __init__(
        self,
        *,
        check_observed_variation: bool = True,
        in_training_fold: bool = False,
        **kwargs,
    ):
        self.check_observed_variation = check_observed_variation
        self.in_training_fold = in_training_fold
        super().__init__(**kwargs)

    def fit(
        self,
        *,
        agg_client,
        data: pd.DataFrame,
        categorical_vars: List[str],
        numerical_vars: Optional[List[str]] = None,
    ) -> None:
        super().fit(
            agg_client=agg_client,
            data=data,
            categorical_vars=categorical_vars,
            numerical_vars=numerical_vars,
        )
        if not self.check_observed_variation:
            return
        for var in categorical_vars:
            column = data[var]
            if isinstance(column, pd.DataFrame):
                column = column.iloc[:, 0]
            raw_values = [
                value.item() if hasattr(value, "item") else value
                for value in column.dropna().unique()
            ]
            if any(not is_integer_code(value) for value in raw_values):
                raise FedValueError(FedErrorReason.ENCODER_UNKNOWN_CATEGORY, var=var)
            local = sorted({int(value) for value in raw_values})
            observed = sorted({int(value) for value in agg_client.union(local)})
            if len(observed) < 2:
                count = "only one observed value" if observed else "no observed values"
                if self.in_training_fold:
                    raise BadUserInput(
                        f"Covariate '{var}' has {count} in a training fold; it "
                        "cannot be estimated. Remove it, change the filters, or "
                        "adjust the cross-validation settings."
                    )
                raise BadUserInput(
                    f"Covariate '{var}' has {count} after filtering; it "
                    "cannot be estimated. Remove it or change the filters."
                )


class _IntegerCovariateEncoder(Transformer):
    """Shared base for strict integer-coded binary and ordinal covariates."""

    _stat_type: StatType

    def __init__(self, *, categories: Dict[str, List[int]], **kwargs) -> None:
        self._preset_categories = categories
        self.categories_: Dict[str, List[int]] = {}

    def fit(
        self,
        *,
        agg_client,
        data: pd.DataFrame,
        categorical_vars: List[str],
        numerical_vars: Optional[List[str]] = None,
    ) -> None:
        check_dataframe(data)
        fitted: Dict[str, List[int]] = {}
        for var in categorical_vars:
            levels = list(self._preset_categories.get(var, []))
            try:
                validate_enumeration_codes(self._stat_type, levels)
            except ValueError as exc:
                raise BadUserInput(
                    f"{self._stat_type.value.capitalize()} variable '{var}': {exc}"
                ) from exc
            fitted[var] = levels
        self.categories_ = fitted

    @staticmethod
    def _extract_integer_column(data: pd.DataFrame, var: str) -> np.ndarray:
        if var not in data.columns:
            raise FedValueError(FedErrorReason.ENCODER_MISSING_COLUMN, var=var)
        column = data[var]
        if isinstance(column, pd.DataFrame):
            column = column.iloc[:, 0]
        if column.isna().any() or pd.api.types.is_bool_dtype(column):
            raise FedValueError(FedErrorReason.ENCODER_UNKNOWN_CATEGORY, var=var)
        if not pd.api.types.is_integer_dtype(column):
            raw_values = [
                value.item() if hasattr(value, "item") else value
                for value in column.tolist()
            ]
            if not all(is_integer_code(value) for value in raw_values):
                raise FedValueError(FedErrorReason.ENCODER_UNKNOWN_CATEGORY, var=var)
            return np.asarray(raw_values, dtype=np.int64)
        return column.to_numpy(dtype=np.int64, copy=False)


class _BinaryEncoder(_ObservedVariationMixin, _IntegerCovariateEncoder):
    """Direct 0/1 coding of a [0, 1] binary variable, named ``var[1]``."""

    _stat_type = StatType.BINARY

    def get_feature_names_out(
        self,
        *,
        categorical_vars: List[str],
        numerical_vars: Optional[List[str]] = None,
    ) -> List[str]:
        names = [f"{var}[1]" for var in categorical_vars]
        return names + list(numerical_vars or [])

    def transform(
        self,
        data: pd.DataFrame,
        *,
        categorical_vars: List[str],
        numerical_vars: Optional[List[str]] = None,
    ) -> np.ndarray:
        check_dataframe(data)
        encoded = np.empty((len(data), len(categorical_vars)), dtype=float)
        for idx, var in enumerate(categorical_vars):
            values = self._extract_integer_column(data, var)
            if not np.all((values == 0) | (values == 1)):
                raise FedValueError(FedErrorReason.ENCODER_UNKNOWN_CATEGORY, var=var)
            encoded[:, idx] = values
        return encoded


class _OrdinalCovariateEncoder(_ObservedVariationMixin, _IntegerCovariateEncoder):
    """Direct 0..K-1 coding of a contiguous 0..K-1 ordinal variable."""

    _stat_type = StatType.ORDINAL

    def get_feature_names_out(
        self,
        *,
        categorical_vars: List[str],
        numerical_vars: Optional[List[str]] = None,
    ) -> List[str]:
        return list(categorical_vars) + list(numerical_vars or [])

    def transform(
        self,
        data: pd.DataFrame,
        *,
        categorical_vars: List[str],
        numerical_vars: Optional[List[str]] = None,
    ) -> np.ndarray:
        check_dataframe(data)
        encoded = np.empty((len(data), len(categorical_vars)), dtype=float)
        for idx, var in enumerate(categorical_vars):
            levels = self.categories_[var]
            values = self._extract_integer_column(data, var)
            if not np.all((values >= 0) & (values < len(levels))):
                raise FedValueError(FedErrorReason.ENCODER_UNKNOWN_CATEGORY, var=var)
            encoded[:, idx] = values
        return encoded


def build_covariate_transformer(
    categorical_vars: Iterable[str],
    metadata: Dict[str, Dict[str, Any]],
    *,
    check_observed_variation: bool = True,
    in_training_fold: bool = False,
) -> ColumnTransformer:
    """Column transformer that codes each categorical covariate by its StatType.

    ``categorical_vars`` are the categorical covariates (grouping and event
    variables excluded). Numerical covariates pass through unchanged, so the
    design matrix is: nominal dummies, binary columns, ordinal columns, then the
    numerical covariates. ``check_observed_variation`` defaults to True so
    binary and ordinal covariates with fewer than two observed values across all
    workers are rejected during fitting. Set ``in_training_fold=True`` when
    fitting per cross-validation fold so the error message refers to a training
    fold rather than filtering.
    """
    nominal: List[str] = []
    binary: Dict[str, List[int]] = {}
    ordinal: Dict[str, List[int]] = {}
    for var in categorical_vars:
        stat_type = (metadata.get(var) or {}).get("type")
        if stat_type == StatType.NOMINAL:
            nominal.append(var)
        elif stat_type in (StatType.BINARY, StatType.ORDINAL):
            levels = declared_levels(metadata, var)
            try:
                validate_enumeration_codes(stat_type, levels)
            except ValueError as exc:
                raise BadUserInput(
                    f"{StatType(stat_type).value.capitalize()} variable '{var}': {exc}"
                ) from exc
            if stat_type == StatType.BINARY:
                binary[var] = levels
            else:
                ordinal[var] = levels
        else:
            shown_type = (
                stat_type.value if isinstance(stat_type, StatType) else stat_type
            )
            raise BadUserInput(
                f"Covariate '{var}' has type '{shown_type}', which is not categorical."
            )

    steps = []
    if nominal:
        steps.append(("nominal", OneHotEncoder(), nominal))
    if binary:
        steps.append(
            (
                "binary",
                _BinaryEncoder(
                    categories=binary,
                    check_observed_variation=check_observed_variation,
                    in_training_fold=in_training_fold,
                ),
                list(binary),
            )
        )
    if ordinal:
        steps.append(
            (
                "ordinal",
                _OrdinalCovariateEncoder(
                    categories=ordinal,
                    check_observed_variation=check_observed_variation,
                    in_training_fold=in_training_fold,
                ),
                list(ordinal),
            )
        )
    return ColumnTransformer(steps, remainder="passthrough")
