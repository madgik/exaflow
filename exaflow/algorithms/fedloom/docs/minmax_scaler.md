# Min-max scaling

Implementation: [feature_engineering/minmax_scaler.py](../feature_engineering/minmax_scaler.py).

## Library interface

`MinMaxScaler(feature_range=(0, 1))` implements `Transformer` through
`FeatureTransformer`. Import it from `exaflow.algorithms.fedloom` or its
`feature_engineering` package. Bounds must be finite and strictly increasing.

`fit(agg_client=..., data=frame, categorical_vars=[], numerical_vars=[...])`
returns `None`. Selected names must be nonempty and distinct; the DataFrame must
have unique columns. Unselected columns are allowed. Successful fitting publishes
`data_min_`, `data_max_`, `scale_`, `feature_range_`, and `feature_names_in_`
together. A failed refit preserves the previous fitted state.

`transform(frame, categorical_vars=[], numerical_vars=[...])` returns a numerical
array in selected-column order without refitting, aggregation, or input mutation.
Names and order must match the fit. `fit_transform` and `get_feature_names_out`
follow the same named-column contract. There is no serialization/replay API.

## Statistical method

For global extrema `m`, `M` and requested bounds `a < b`:

```text
d = M - m if M != m else 1
s = (b - a) / d
z = (x - m) * s + a
```

Features are fitted independently. Constant training observations map to `a`;
new observations outside the training extrema can fall outside `[a, b]`.
No clipping is applied. Missing values are excluded from extrema and remain
missing in transformed data, including pandas nullable inputs.

## Aggregated quantities

One vector of local minima and one vector of local maxima are reduced with
elementwise minimum and maximum. Empty/all-missing local columns contribute
positive/negative infinity as neutral extrema; no rows are transferred.

### Federated flow

```text
select and validate numerical columns locally
aggregate minima, then maxima in the same feature order
reject globally unobserved features or unrepresentable ranges/scales
publish the complete fitted state
transform locally with the fitted parameters
```

## Numerical decisions and errors

Infinite input observations and globally unobserved features are rejected.
Exactly zero ranges use a unit denominator. Nonzero tiny ranges are scaled,
not silently replaced with one. Overflowed ranges, zero/overflowed computed
scales, or nonfinite transformed observations raise declared numerical errors.
Invalid fitted shapes, ordering, nonfinite attributes, or nonpositive scales
raise a state error. Nullable `pd.NA` values convert to `np.nan` through the
shared numerical helper.

For nonconstant features, the affine transform is evaluated from the nearer
fitted endpoint: `(x - m) * s + a` or `(x - M) * s + b`. This avoids cancellation
of a small endpoint bound when the requested bounds are widely separated.
Constants retain the lower-anchor, unit-denominator convention. Extrapolation
is still allowed; no clipping or additional fitting collectives are introduced.

## Reference comparisons and limitations

Focused tests compare ordinary and constant features against scikit-learn
`MinMaxScaler`, including custom output bounds and uneven/empty partitions.
Unlike scikit-learn's near-constant fallback, this implementation substitutes
one only for an exactly zero range, retaining the original transformation's
mathematics. Tests cover that distinction and unrepresentable float64 cases.
High-precision decimal references additionally cover asymmetric requested bounds
and extrapolation, independently of reference-package rounding behavior.

Aggregated extrema and paired source/transformed outputs can reveal fitted
parameters. This method supplies no result suppression or differential-privacy
guarantee; the consuming application owns release policy.
