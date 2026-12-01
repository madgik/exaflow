# Standard scaling

Implementation: [feature_engineering/standard_scaler.py](../feature_engineering/standard_scaler.py).

Standard scaling centers each selected numerical feature using its pooled mean
and divides by its pooled population standard deviation. Features are fitted
independently, ignoring missing observations featurewise.

## Library interface

`StandardScaler()` implements the `Transformer` protocol through
`FeatureTransformer`. Import it from `exaflow.algorithms.fedloom.feature_engineering`
or the library root.

| Argument | Contract |
| --- | --- |
| `data` | pandas DataFrame with unique column names. Extra, unselected columns are allowed. |
| `categorical_vars` | Empty list; this transformer operates on numerical features. |
| `numerical_vars` | Nonempty ordered list of distinct selected feature names. |
| `agg_client` | Aggregation client used during fitting; not needed by `transform`. |

```python
from exaflow.algorithms.fedloom.feature_engineering import StandardScaler

scaler = StandardScaler()
scaler.fit(
    agg_client=agg_client,
    data=training_frame,
    categorical_vars=[],
    numerical_vars=["crp"],
)
values = scaler.transform(new_frame, categorical_vars=[], numerical_vars=["crp"])
```

`fit()` returns `None`. Successful fitting publishes `mean_`, `scale_`, and
`feature_names_in_` together. A failed initial fit leaves no fitted state; a
failed refit retains the previous state. `transform()` returns an array of shape
`(n_local_rows, n_selected_features)` in selected-feature order, without refitting
or mutating the input. Selected names and order must match the fitted state.
`fit_transform()` fits and then transforms; `get_feature_names_out()` returns the
validated selected names. There is no serialization or replay API.

## Statistical method

For each feature, let `n` be the global non-missing count and `T` its global sum.
The pooled mean is `mu = T / n`. The corrected two-pass population variance is:

```text
d_i = x_i - mu
S = sum(d_i ** 2)
D = sum(d_i)
v = max((S - D ** 2 / n) / n, 0)
z_i = (x_i - mu) / scale
```

The variance denominator is `n` (`ddof=0`). With floating-point machine epsilon
`eps`, the scale is `1` when
`v <= n * eps * v + (n * mu * eps) ** 2`; otherwise it is `sqrt(v)`.

## Federated computation

Only aggregated sufficient statistics are exchanged, not observation vectors.
All participants must use aligned feature names and order.

### Aggregated quantities

| Quantity | Purpose |
| --- | --- |
| Feature sums | Compute pooled means. |
| Feature non-missing counts | Define the featurewise population and variance denominator. |
| Squared-deviation sums and residual-deviation sums | Compute corrected population variances in a concatenated vector. |

### Federated flow

```text
Select the ordered features and validate numerical data.
Aggregate local sums.
Aggregate local non-missing counts; reject globally unobserved features.
Compute pooled means and local deviations.
Aggregate squared-deviation sums and residual-deviation sums together.
Compute corrected variances; reject nonfinite means or variances.
Apply the constant-feature scale fallback and publish validated fitted attributes.
Transform local observations with the learned means and scales.
```

A successful fit makes three sum-aggregation calls. Selecting more features
changes vector widths, not the collective count. Transformation needs no
aggregation. Empty local partitions contribute neutral statistics and transform
to arrays with zero rows.

## Numerical decisions

- Missing values are ignored in fitting and preserved in transformed values.
- Numeric pandas nullable columns are supported alongside NumPy-backed columns;
  `pd.NA` is converted to `np.nan` internally without changing the source frame.
- Infinite inputs and globally empty or all-missing features are rejected.
- Corrected variances must be finite before negative round-off is clipped to zero
  or the unit-scale fallback is applied. Overflow is a numerical failure, not a
  constant-feature case.
- Finite zero or numerically indistinguishable variances use scale `1`.
- Fitted means must be finite; fitted scales must be positive, finite, and
  aligned with the selected features.

## Errors

The shared [diagnostic contract](../AGENTS.md#exceptions-and-diagnostics) applies.

| Condition | Library error and reason |
| --- | --- |
| Globally unobserved feature | `FedObservationError`: `NUMERICAL_FEATURE_OBSERVATIONS_REQUIRED`. |
| Infinite input value | `FedValueError`: `NUMERICAL_INPUT_INFINITE`. |
| Nonfinite computed mean or corrected variance | `FedValueError`: `STANDARD_SCALER_STATISTICS_INVALID`. |
| Invalid fitted parameters, including nonnumeric or ragged values | `FedStateError`: `STANDARD_SCALER_FITTED_PARAMETERS_INVALID`; conversion failures retain their cause. |
| Unfitted operation | `FedStateError`: `MODEL_NOT_FITTED`. |

DataFrame, variable-list, and feature-schema requirements use their specific
library reasons. Callers own participation, error propagation, cancellation, and
aggregation cleanup.

## Reference comparison

Focused tests compare learned statistics and transformed values with scikit-learn
StandardScaler using population variance. Cases include uneven and empty
partitions, missing values, constant features, large offsets, and tiny values.
Additional regressions cover overflow rejection, invalid fitted state, atomic
refitting, and native [pipeline](pipeline.md) and
[column-transformer](column_transformer.md) composition.

## Limitations

- Floating-point rounding remains; two-pass correction does not prevent overflow
  for arbitrarily large finite inputs. Such fits are rejected when computed
  means or variances are nonfinite.
- This transformer adds no group suppression or non-missing count threshold
  beyond requiring observations globally. All observed values enter the fit.
- Fitted statistics are not a privacy-release guarantee. Consumers choose their
  release policy; masking results does not remove groups' influence on fitting.
- Fitted state is retained only on the Python object; persistence and cross-call
  model transport are not provided.
