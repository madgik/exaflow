# Simple imputation

Implementation: [feature_engineering/simple_imputer.py](../feature_engineering/simple_imputer.py).

## Library interface

`SimpleImputer(strategy="mean", fill_values=None, categories=None)` implements
the native `Transformer` protocol. It is exported from `feature_engineering` and
the library root. Inputs are a pandas DataFrame, ordered `categorical_vars`,
ordered `numerical_vars`, and an aggregation client supplied to `fit()`.
Names must be nonempty and distinct across both groups. Extra columns are
allowed. Feature order is categorical names followed by numerical names, as in
the existing encoders. `get_feature_names_out()` exposes that order.

```python
from exaflow.algorithms.fedloom import SimpleImputer

model = SimpleImputer(strategy="most_frequent", categories={"group": ["B", "A"]})
model.fit(agg_client=agg_client, data=training_frame, categorical_vars=["group"])
values = model.transform(new_frame, categorical_vars=["group"])
```

`fit()` returns `None`. Successful fitting publishes `statistics_`,
`categories_`, `median_cdf_`, `feature_names_in_`, and
`categorical_features_in_` after validation. A failed initial fit publishes no
schema; a failed refit retains the previous state. `transform()` does not refit,
aggregate, or mutate the input. It returns shape `(n_rows, n_features)`, with
float output for numerical-only selections and object output when categorical
features are selected. Names, groups and order must match fitting.

There is no recipe, serialization, or cross-call replay mechanism. Numerical
outputs work with native column composition. Categorical outputs require an
encoding boundary before numerical estimators; the existing pipeline does not
automatically convert intermediate arrays back into DataFrames. This method
does not modify that composition behavior or add an adapter.

## Statistical method

| Strategy | Supported features | Fitted replacement |
| --- | --- | --- |
| `mean` | Numerical only | Pooled non-missing sum divided by pooled count, independently per feature. |
| `median` | Numerical only | Pooled median estimate from the existing refined-histogram [percentile](quartiles.md) routine. |
| `most_frequent` | Categorical only | Approved category with maximum pooled count; ties use the supplied vocabulary order. |
| `constant` | Numerical, categorical, or mixed | Per-name value from `fill_values`; numerical sources default to `0`, categorical sources require an explicit approved code. |

`fill_values` is a dictionary keyed by selected feature names, not a scalar
applied indiscriminately to mixed types. Nonempty overrides apply only to
`constant`. Numeric fill values must be finite real numbers, not booleans or
numeric-looking text. Constant fitting supports globally empty/all-missing
features. Other strategies require at least one observation globally per
selected feature, without dropping all-missing features or local partitions.

## Categorical contract

`categories` maps each selected categorical feature to an ordered, nonempty,
unique vocabulary supplied by a trusted metadata-aware caller. It must not be
constructed from observed categories. Both fitting and transformation reject
unknown codes and mismatched code types. Text `"1.37"` differs from numerical
`1.37`; booleans differ from numbers. Numerical integer and real representations
of the same numerical category code are treated alike, including nullable
integer columns represented as floats after loading.
Tie breaking follows this approved order rather than the reference package's
smallest-value convention.

Categorical numerical codes remain categorical, rather than enabling a numeric
mode-discovery protocol. `most_frequent` on numerical features is deliberately
unsupported. Observations never enter `union` or configuration fingerprints.

## Federated computation

### Aggregated quantities

| Strategy | Aggregated quantities |
| --- | --- |
| Mean | Two vectors: observed sums and non-missing counts. |
| Median | One shared feature-minimum vector for translation, followed by the percentile routine's bounds, histogram counts and terminal rank counts. |
| Most frequent | Min/max of fixed-size SHA-256 words derived solely from approved vocabulary and schema; one concatenated vector of approved-category counts. |
| Constant | None. |

Metadata fingerprints check feature/vocabulary alignment before frequency
counts are interpreted. They contain no observations. All participants must
enter compatible operations and feature orders. Local validation failures raise
locally; callers own cancellation, distributed error propagation, and cleanup.

### Federated flow

```text
Select the categorical and numerical feature groups.
Validate strategy compatibility, constant overrides and approved vocabulary.
Validate local observations without discovering or transmitting category values.
For mean: pool sums and counts; reject globally unobserved features.
For median: subtract shared minima, estimate medians, restore original units.
For categorical mode: compare metadata fingerprints, then pool approved counts.
For constant: select approved categorical fills and finite numerical fills.
Validate replacements and publish the complete fitted state.
Replace only missing entries during transformation; keep all rows and features.
```

## Numerical decisions and diagnostics

- Numeric nullable `Int64`/`Float64` values and NumPy-backed columns are
  supported. Effective numerical input is converted with the shared numerical
  helper; missing values are excluded from fitting and filled during transform.
- Empty participants contribute neutral statistics. No local or per-dataset
  non-missing threshold is imposed by this component.
- Median uses `Percentile.compute(q=0.5, num_bins=20, is_integer=False)` with its
  existing refinement budget. A shared translation improves bin-edge resolution
  for large offsets and small spreads. `median_cdf_` retains the reported CDF
  diagnostic, using `0.5` for the routine's exact-landing marker; other strategies
  set this attribute to `None`.
- Histogram medians need not equal linearly interpolated medians. For an even
  sample, values between the two middle observations can be valid empirical
  medians without equaling their midpoint. Fixed refinement does not guarantee
  exact order statistics for arbitrary distributions or floating-point extremes.
- Nonfinite inputs, fills, computed statistics, or fitted statistics are not
  silently converted into defaults. Failed fits retain prior fitted state.

## Errors and verification

The shared [diagnostic contract](../AGENTS.md#exceptions-and-diagnostics) applies.
Globally unobserved features use `NUMERICAL_FEATURE_OBSERVATIONS_REQUIRED`;
infinite numerical observations use `NUMERICAL_INPUT_INFINITE`. Imputer reasons
distinguish incompatible feature groups, invalid fill values, missing/invalid
vocabularies, unknown observed codes, participant configuration mismatch,
invalid computed statistics, and corrupt fitted state. Callers choose their
presentation and release policies.

Tests compare numerical mean/constant and suitable median cases with
scikit-learn, and check median rank intervals separately. They cover pooled
rather than site-average statistics, empty/uneven partitions, all-missing data,
mixed nullable columns, typed category codes, counts-only mode, metadata-order
ties, no-refit application, atomic state, and native numerical composition.
The fitted replacements are not a privacy-release guarantee or a
differential-privacy mechanism.
