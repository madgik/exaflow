# Asinh transformation

Implementation: [feature_engineering/asinh_transformer.py](../feature_engineering/asinh_transformer.py).

## Library interface

`AsinhTransformer()` implements the native `Transformer` protocol through
`FeatureTransformer`. It is exported from `exaflow.algorithms.fedloom` and its
`feature_engineering` package.

`fit(agg_client=..., data=frame, categorical_vars=[], numerical_vars=[...])`
returns `None`. It validates local observations and publishes only
`feature_names_in_` after success. No numerical parameter is estimated.
The aggregation-client argument is retained for protocol consistency but may be
`None` and is never accessed. Failed fits do not publish partial schema state;
failed refits preserve the previous schema.

`transform(frame, categorical_vars=[], numerical_vars=[...])` returns a two-dimensional
array in selected-column order, without refitting or mutating the caller's frame.
Names and order must match the fit; extra unselected columns are allowed.
`fit_transform` and `get_feature_names_out` follow the same named-column contract.
There is no recipe, serialization, or cross-request replay API.

## Mathematical method

Apply independently to each selected numerical observation:

```text
z = asinh(x)
```

Negative, zero, and positive finite values are supported. The implementation uses
`numpy.arcsinh` directly, avoiding overflow in a naive `log(x + sqrt(x*x + 1))`
formula for extreme finite inputs. Tiny values and the sign of zero are retained.

Missing observations remain missing. Pandas nullable `pd.NA` values use the
shared conversion to `np.nan`. Empty and all-missing local inputs are supported,
including during fitting: there is no global sample statistic to estimate.

## Aggregated quantities

None. Fitting and transformation perform no `sum`, `min`, `max`, or `union`
operation, and need no coordinator or shared numerical fit state.

### Federated flow

```text
select the ordered numerical sources
validate local conversion, finite inputs, and the method's domain
record the feature schema on successful fit
on transform, validate schema and the new local observations
apply the pointwise function to an owned array and return it
```

Local domain errors are raised to the caller. Participation, cancellation,
distributed error propagation, and cleanup remain the caller's responsibility.
A global domain-check reduction is not introduced.

## Errors and numerical decisions

Infinite and nonnumeric observations are rejected. Unfitted use, duplicate
features, and schema mismatches use the existing transformer validations.

Only an owned numerical array is transformed in place; the input DataFrame is
unchanged. Domain checks in fit and transform protect distinct public operations,
including application to new data.

## Reference comparisons and limitations

Focused tests exercise the actual primitive against known mathematical values
and Python `math` references, finite float64 boundaries, nullable/missing data,
empty partitions, schema/refit behavior, and partition stability. Tripwire
clients reject any attempted aggregation operation.

This is a fixed mathematical transformation, not a normalization fitted from a
cohort and not an assurance of a particular output distribution. The method adds
no privacy threshold, suppression, or differential-privacy guarantee.
