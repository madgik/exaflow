# Max-absolute scaling

Implementation: [feature_engineering/maxabs_scaler.py](../feature_engineering/maxabs_scaler.py).

## Library interface

`MaxAbsScaler()` implements `Transformer` through `FeatureTransformer` and is
exported from `exaflow.algorithms.fedloom` and its `feature_engineering` package.

`fit(agg_client=..., data=frame, categorical_vars=[], numerical_vars=[...])`
returns `None`. Selected names must be nonempty and distinct; the DataFrame must
have unique columns. Successful fitting publishes `max_abs_`, `scale_`, and
`feature_names_in_` together. Failed refits preserve the previous fitted state.

`transform(frame, categorical_vars=[], numerical_vars=[...])` returns an array
in selected-column order without refitting, aggregation, or input mutation.
Names and order must match the fit. `fit_transform` and `get_feature_names_out`
use the same contract. No serialization or replay mechanism is supplied.

## Statistical method

For each feature, fit the pooled maximum absolute non-missing observation `m`:

```text
s = m if m != 0 else 1
z = x / s
```

The transformation preserves zero and does not center observations. Training
values lie in `[-1, 1]`; new values need not. All-zero features remain zero;
nonzero constant features map to their sign. Missing values remain missing.

## Aggregated quantities

One vector of local absolute maxima is reduced with elementwise maximum.
Empty/all-missing local columns contribute negative infinity as a neutral
maximum. The existing aggregation utility identifies globally unobserved
features; an additional count reduction is unnecessary.

### Federated flow

```text
select and validate numerical columns locally
aggregate maximum absolute observations in common feature order
reject globally unobserved or invalid computed maxima
replace exactly zero maxima with unit scales
publish complete fitted state; transform locally
```

## Numerical decisions and errors

Infinite input observations and globally unobserved features are rejected.
Nonzero tiny maxima remain the actual divisor. Invalid fitted shapes, negative
maxima, or nonpositive/nonfinite scales raise a state error. Nonfinite computed
output observations raise a declared numerical error, not a successful result.
Nullable `pd.NA` observations use the shared conversion to `np.nan`.

## Reference comparisons and limitations

Focused tests compare ordinary, constant, zero, nullable, and partitioned
inputs against scikit-learn `MaxAbsScaler`. Unlike scikit-learn's near-zero
fallback, only exactly zero maxima use one, preserving the original primitive's
mathematics. Separate tests cover tiny nonzero scales and output overflow.

No privacy threshold or result suppression is added. Aggregated extrema and
paired source/transformed outputs can reveal fitted parameters. The consuming
application owns its participation and release policies; this is not
differential privacy.
