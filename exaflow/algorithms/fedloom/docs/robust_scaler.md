# Robust scaling

Implementation: [feature_engineering/robust_scaler.py](../feature_engineering/robust_scaler.py).

## Library interface

`RobustScaler()` implements the `Transformer` protocol through
`FeatureTransformer`. It is exported from `feature_engineering` and the library
root. It accepts a pandas DataFrame, an empty `categorical_vars` list, and a
nonempty ordered `numerical_vars` list of distinct feature names. Unselected
columns are allowed. Participants must agree on selected names and order.

```python
from exaflow.algorithms.fedloom.feature_engineering import RobustScaler

scaler = RobustScaler()
scaler.fit(
    agg_client=agg_client,
    data=training_frame,
    categorical_vars=[],
    numerical_vars=["crp", "age"],
)
values = scaler.transform(new_frame, categorical_vars=[], numerical_vars=["crp", "age"])
```

`fit()` returns `None`. Successful fitting publishes all fitted attributes
together; a failed initial fit leaves no state and a failed refit retains the
previous state. `transform()` returns an array with shape
`(n_local_rows, n_selected_features)`, without modifying the input, refitting, or
using an aggregation client. Names and order must match the fitted schema.
`fit_transform()` and `get_feature_names_out()` use the existing transformer
interface; native column composition does not require an adapter.

| Attribute | Meaning |
| --- | --- |
| `center_` | Estimated pooled median per feature. |
| `scale_` | Estimated pooled IQR, with exactly zero replaced by one. |
| `quantiles_` | Shape `(3, n_features)`: estimated 25th, 50th, and 75th percentiles. |
| `quantile_cdf_` | Same shape: CDF diagnostics reported by the shared percentile routine; its `None` exact-landing marker is represented by the requested probability. |
| `feature_names_in_` | Ordered selected feature names. |

These are internal fitted-object attributes, not a serialization or replay
contract. Transformation validates the actual centers and scales it consumes.

## Statistical method

For each feature independently, let `Q25`, `Q50`, and `Q75` be estimates of the
quartiles of all non-missing observations pooled across participants:

```text
center = Q50
IQR = Q75 - Q25
scale = 1 if IQR == 0 else IQR
z = (x - center) / scale
```

The transformation does not clip observations. Nonconstant features can have
zero IQR when enough observations are tied; these also use scale one. Tiny but
positive IQRs are retained, rather than replaced by a near-zero heuristic.

## Federated computation

The scaler reuses [Percentile](quartiles.md), with `num_bins=20`,
`is_integer=False` for every numerical feature (including integer-valued input),
and the routine's existing five-refinement budget. Each requested quartile is
computed separately, not from a single coarse fixed-range histogram. The scaler
retains percentile interpolation and the refinement budget. The shared percentile
routine reduces the bin count only when a refinement's float64 edges would
coincide. Its already aggregated bounds determine the same effective count on
every participant, without an extra reduction. Before these calls, a
vector-minimum reduction obtains a candidate
shared offset per feature. When any candidate is nonzero, each participant checks
that subtraction followed by addition reproduces every original non-missing
observation exactly. One vector-minimum reduction of these `0/1` safety flags
selects the same effective offsets everywhere: an unsafe feature uses zero.
Empty and missing-only local columns contribute the neutral true flag.

Histograms use `x - effective_offset`. Safe translations improve bin-edge
resolution for large offsets with small spreads; unsafe translations are skipped
so a distant low outlier cannot erase the ordinary observations' differences.
Estimated quartiles are translated back before publishing the centers and IQRs.
This protects observed input distinctions during translation, not against all
floating-point rounding or histogram-approximation error.

### Aggregated quantities

| Quantity | Purpose |
| --- | --- |
| Shared feature minima, in one vector reduction | Obtain candidate offsets; reject globally unobserved features. |
| Per-feature lossless-translation flags, in at most one vector-minimum reduction | Use an offset only when every participant can reconstruct its original non-missing observations exactly. |
| Global feature/subrange minima and maxima | Define each histogram's common bounds; detect constants and globally unobserved data. |
| Histogram bin counts | Select and refine the bin containing the requested rank. |
| Counts at or below a terminal estimate | Supply the percentile routine's terminal CDF diagnostic when needed. |

Raw observation vectors and observed category unions are not exchanged. The
number of percentile reductions depends on the selected features, quartiles, and
refinement termination, in addition to one vector-minimum reduction for candidate
offsets and at most one vector-minimum reduction for translation safety. The
safety round is skipped when every candidate offset is zero. There are no
scaler-specific count or configuration rounds. Transformation is entirely local.

### Federated flow

```text
Select ordered numerical features and convert nullable missing values to NaN.
Aggregate feature minima; reject globally unobserved features.
If any candidate offset is nonzero, check local subtraction/addition round trips.
Agree on lossless offsets across participants; replace unsafe offsets by zero.
Subtract the effective shared offsets from the owned numerical array.
For q in (0.25, 0.5, 0.75), in the same order on every participant:
    For each selected feature:
        Compute its percentile with the existing refined-histogram routine.
        Reject a failed percentile estimate.
        Keep the returned value and CDF diagnostic.
Translate quartiles back; validate finite, nondecreasing quartiles and finite IQRs.
Replace exactly zero IQRs by one and publish the complete fitted state.
Transform local values using the fitted median and scale.
```

## Numerical decisions and errors

- Missing values are excluded featurewise from fitting and preserved in output.
  Mixed nullable `Int64`/`Float64` and NumPy-backed columns are supported.
- Empty local partitions and locally all-missing features participate neutrally;
  globally empty/all-missing features raise `FedObservationError` with
  `NUMERICAL_FEATURE_OBSERVATIONS_REQUIRED`.
- Infinite inputs use `NUMERICAL_INPUT_INFINITE`. Overflow during percentile/IQR
  calculation or translation, a failed percentile estimate despite observed
  data, nonfinite or unordered quartiles, and invalid computed CDFs use
  `FedValueError` with `ROBUST_SCALER_STATISTICS_INVALID`, before any fallback.
- Invalid fitted centers/scales use `FedStateError` with
  `ROBUST_SCALER_FITTED_PARAMETERS_INVALID`. Shapes must match the features,
  centers must be finite, and scales positive and finite. Conversion failures
  retain their specific cause. Unfitted calls use `MODEL_NOT_FITTED`.
- Callers own participation, cancellation, failure propagation, and cleanup.

## Reference comparisons and limitations

Tests compare with scikit-learn RobustScaler and independent NumPy quantiles.
Regular-grid examples match the reference exactly; normal, lognormal, and
single-extreme-outlier examples use explicit approximation tolerances. Other
tests cover ties, tiny IQRs, large offsets with small spreads, empty/uneven
partitions, nullable columns, invalid state, atomic refitting, and native
composition.
Extreme-low-outlier regressions cover lossless translation decisions per feature,
including participants with no rows or only the outlier.
Narrow-cluster regressions combine a distant outlier with observations near
positive and negative `1e12`, separated by approximately one float64 ULP. They
check retained positive IQRs against independent sample quantiles, partition
stability, and derived outputs without modifying the source.

Histogram estimates need not equal NumPy/scikit-learn's linearly interpolated
sample quantiles, particularly on small or highly discrete samples.
For example, on values `0, ..., 14`, refinement returns quartiles `(3, 7, 11)`
and IQR `8`, whereas linear interpolation returns `(3.5, 7, 10.5)` and IQR `7`.
This is a quantile-definition difference, not a distributed partition effect.
The CDF
diagnostic is not a value-error bound or a confidence interval; ties can produce
large rank differences at a valid sample quantile. Fixed refinement does not
guarantee uniform accuracy for arbitrary distributions or representable floating
point extremes. Nonfinite computed statistics fail rather than becoming a
constant-feature fallback. Transformation itself uses ordinary floating-point
arithmetic and can overflow for extreme new data or very small positive IQRs.
The requested 20 bins are retained whenever representable. Fewer bins at the
floating-point resolution limit may give coarser estimates within that range;
the scaler still computes and validates the IQR rather than forcing unit scale.
No histogram
construction exception is swallowed or used to select a participant-local
fallback; unrelated histogram failures still propagate.

Unlike scikit-learn, this component exposes no `quantile_range`, `unit_variance`,
or centering/scaling switches, and only exactly zero IQR uses scale one. It adds
no privacy threshold or suppression rule; consumers retain responsibility for
release policies. There is no fitted-recipe or persistence API.
