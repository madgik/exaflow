# K-means clustering

Implementation: [cluster/kmeans.py](../cluster/kmeans.py).

K-means partitions numeric observations using squared Euclidean distance and aggregated cluster sufficient statistics.

## Library interface

`KMeans(n_clusters=..., init_method="random_range", n_init=1, tol=1e-4, maxiter=100, random_state=123).fit(x, y=None, *, agg_client, feature_names=None, minimum_cluster_size=None, center_decimals=None)` fits numerical features. Constructor settings are keyword-only. `select_k(x, *, k_min, k_max, agg_client, minimum_cluster_size=None, center_decimals=None, ...)` evaluates a candidate range for elbow selection.

`KMeansResults` includes centers, exact counts, local labels, inertia, iterations, and convergence/selection diagnostics. These are library results; callers decide which fitted statistics to release. The library default is one initialization; multi-start behavior is explicit.

`cluster_counts_` contains final assignment counts. `center_support_counts_`
contains the counts used in the last centroid update. After early stopping,
these can differ: final assignments are recomputed against the returned centers,
without an extra update beyond `maxiter`.

`meets_minimum_cluster_size(floor)` requires nonempty input and verifies both sets
of positive counts against the supplied floor. Counts remain exact library state;
consumers own result-release policies.

Passing `minimum_cluster_size` filters initializations before choosing the lowest
inertia. `select_k` also skips k values with no eligible initialization. Empty
centers are zero constants, so zero counts do not fail this condition. Without
the optional floor, ordinary fitting and selection behavior is unchanged.

`center_decimals` optionally rounds completed centers using Python's scalar
`round`, then recomputes labels, global counts, and cluster inertia. It accepts
integers from 0 to 15; booleans are rejected. Iterative updates and convergence
checks always use full precision. Initialization ranking retains the original
fitting inertia; the optional floor uses counts from the returned rounded centers
and unchanged contributor counts. `select_k` uses the returned models' inertias
for its curve. Without `center_decimals`, centers retain full precision.

## Statistical method

The method follows Lloyd K-means:

```text
minimize sum_i ||x_i - c_{z_i}||^2
```

where `c_k` is a cluster center and `z_i` is the assigned cluster for
observation `i`.

Range-based initialization samples from global feature minima and maxima. Multi-start fitting keeps the run with the lowest global inertia. Elbow selection evaluates this same objective over a candidate cluster range.

## Federated computation

The algorithm is computed without sharing row-level data. Each site assigns its
observations to the current centers and contributes cluster-wise sums and
counts.

### Aggregated quantities

| Quantity | Purpose |
|---|---|
| Number of observations | Report sample size and handle empty input. |
| Feature minima and maxima | Initialize centers from global feature ranges. |
| Cluster-wise feature sums | Update cluster centers. |
| Cluster-wise counts | Convert sums to means. |

### Federated flow

```text
Receive numeric X and a shared cluster/initialization configuration.
Aggregate counts and feature ranges; sample initial centers from these ranges.
For each requested initialization:
    assign local rows to nearest centers by squared Euclidean distance
    aggregate cluster counts and feature sums
    update centers as sums / counts; reset empty clusters to zero
    repeat until center-update norm <= tol or maxiter is reached
    compute global inertia
    optionally round completed centers and recompute assignments, counts, inertia
    retain the run only if its final and contributor counts meet an optional floor
Keep the eligible initialization with the lowest full-precision fitting inertia.
Return fitted centers, exact counts, local assignments, and diagnostics.
For select_k, repeat fitting over the candidate range and locate the elbow.
```

With a supplied floor, `select_k` excludes k values with no eligible fit from
both `models_by_k` and `inertia_by_k`. It preserves unrelated fitting failures.

## Numerical decisions

- Initialization samples uniformly from aggregated feature ranges.
- `multi_start_random_range` repeats range-based initialization with different
  seeds and keeps the fitted model with the lowest global inertia.
- Random seed `123` is used for reproducibility.
- Squared Euclidean distance is used for assignment.
- Empty clusters are reset to the origin.
- Convergence uses the Frobenius norm of the center update.
- Final labels and inertia refer to the returned centers. Those centers need not
  be means of the final assignments after early stopping. Contributor counts
  describe the last update, and all updates stay within the iteration budget.

## Errors

`NoEligibleKMeansModelError` is a `FedValueError`. Its reason is
`KMEANS_NO_ELIGIBLE_INITIALIZATION` when no initialization qualifies (including
empty global input with a supplied floor), or `KMEANS_NO_ELIGIBLE_MODEL` when
no k in the requested range qualifies. Only this error is caught to skip k values.

The optional floor must be a positive integer; booleans are rejected. Library
code does not read deployment configuration or choose application error messages.
Minimum cohort sizes do not constitute differential privacy.

## Reference comparison

The method is aligned with classical Lloyd K-means as exposed by:

```text
sklearn.cluster.KMeans(algorithm="lloyd")
```

Important differences from common scikit-learn defaults:

| Aspect | This method | scikit-learn default |
|---|---|---|
| Initialization | Uniform sampling from aggregated feature ranges | `k-means++` |
| Number of initializations | One, or multiple with `multi_start_random_range` | Depends on `n_init` |
| Empty clusters | Reset center to zero | Internal reassignment behavior |
| Objective | Lloyd K-means | Lloyd K-means by default in current releases |

## Limitations

- Only numerical variables are supported.
- Feature scaling strongly affects results.
- The solution can be a local optimum.
- Empty-cluster handling can affect final centers.
- Outliers can strongly influence centers.
