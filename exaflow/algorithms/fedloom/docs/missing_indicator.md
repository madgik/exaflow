# Missingness indicators

Implementation: [feature_engineering/missing_indicator.py](../feature_engineering/missing_indicator.py).

## Library interface

`MissingIndicator()` implements the native `Transformer` protocol and is
exported from the library root and `feature_engineering`. Supply a pandas
DataFrame, an ordered categorical feature list, and an ordered numerical feature
list to `fit()`, `transform()`, or `fit_transform()`. Names must be nonempty and
distinct across groups; unselected columns are allowed. Feature order is
categorical names followed by numerical names, consistent with the encoders.

`fit()` returns `None` and stores only `feature_names_in_` and
`categorical_features_in_`. The aggregation-client argument belongs to the
native interface but is never used. `transform()` returns an integer array of
shape `(n_rows, n_selected_features)` without refitting or modifying input.
Names, groups and order must match fitting. New missing values in previously
complete columns are supported. A failed refit preserves the previous schema.

## Method and outputs

For every selected feature `j` and row `i`:

```text
indicator[i, j] = 1 if x[i, j] is missing, else 0
```

The component always produces all selected features. It does not choose outputs
based on local or global missingness, so participants and future transforms have
the same width even if missingness patterns differ. This is aligned with
scikit-learn `MissingIndicator(features="all")`, returning numerical integers
rather than booleans.

## Federated computation

### Aggregated quantities

None. Fitting and transformation are local; no sums, extrema, category unions,
or configuration collectives are needed. Categorical values are not interpreted,
encoded, discovered, or transmitted, so an approved vocabulary is not required
for this missingness-only operation.

### Federated flow

```text
Validate the selected feature groups and numerical inputs.
Publish the fitted ordered schema.
At transformation, validate the same schema and effective numerical values.
Return one missingness flag for every selected feature and row.
```

## Numerical decisions, errors, and limitations

- `None`, `NaN`, and pandas nullable `NA` are missing. Ordinary categorical
  text such as `"nan"` is not a missing value. Numerical columns use the shared
  numerical conversion before their missingness is interpreted.
- Numeric nullable `Int64`/`Float64`, mixed categorical/numerical DataFrames,
  empty local partitions, and globally all-missing features are supported.
- Numerical infinities are rejected with `NUMERICAL_INPUT_INFINITE`; unfitted
  operations and schema changes use the existing fitted/schema reasons.
- No rows or source features are dropped. Outputs are ordinary numerical
  indicators, not nominal categories and not estimates of missingness
  probability. There is no data-dependent feature selection or recipe API.
- Numerical indicators can be used in the existing numeric column composition.
  This component does not change pipeline fitting or intermediate array handling.
- The component imposes no privacy floor or release policy; callers retain
  responsibility for thresholds and downstream publication.

Standalone tests compare with scikit-learn's fixed-width reference and cover
new missingness, empty/all-missing features, nullable/mixed inputs, source
preservation, unfitted operations, schema changes and atomic refitting.
