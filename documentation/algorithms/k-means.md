# K-means

Runtime wrapper: [cluster/kmeans.py](../../exaflow/algorithms/exareme3/cluster/kmeans.py).

K-means owns its replay models, parameter builder, and fingerprint helpers in
`cluster/kmeans.py`. The adjacent cluster column creator imports the fitted
result contract from that module.

## Overview

K-means partitions observations into `k` clusters using numerical variables.
Each cluster is represented by a center, and observations are assigned to the
nearest center by squared Euclidean distance.

## Inputs

### Required inputs

| Input | Description |
|---|---|
| `y` | Numerical variables used for clustering. |

### Parameters

| Parameter | Description | Default |
|---|---|---|
| `k_selection` | `manual` uses `k`; `elbow` evaluates `k_min..k_max` and selects a value from the inertia curve. | `manual` |
| `k` | Number of clusters when `k_selection=manual`. | `4` |
| `enumeration_prefix` | Prefix for cluster identifiers, numbered from 1 through the fitted count. | `cluster_` |
| `k_min` | Minimum number of clusters evaluated when `k_selection=elbow`. | `2` |
| `k_max` | Maximum number of clusters evaluated when `k_selection=elbow`. | `8` |
| `maxiter` | Maximum number of Lloyd iterations. | `100` |
| `tol` | Frobenius-norm convergence tolerance for center updates. | `0.0001` |
| `init_method` | `random_range` uses one random initialization from global feature ranges; `multi_start_random_range` evaluates multiple such initializations. | `random_range` |
| `n_init` | Number of initializations evaluated when `init_method=multi_start_random_range`. | `5` |
| `random_state` | Seed used for reproducible center initialization. | `123` |

## Method

The mathematical method, library API, aggregation flow, numerical decisions, reference comparisons, and limitations are documented in [K-means clustering](../../exaflow/algorithms/fedloom/docs/kmeans.md).

## Application integration

The wrapper chooses manual fitting or elbow selection, supplies request defaults, and returns cluster identifiers numbered from 1 using `enumeration_prefix`. It reports privacy-masked size intervals and cluster profiles. The multi-start request default is `n_init=5`, while the library constructor defaults to one initialization.

### Minimum cohort size and model selection

The reporter uses the configured minimum row count, shared by participating
workers. This is not a caller-controlled parameter. Fitting uses full precision;
final centers are rounded to six decimal places and rows are reassigned using
exactly those centers. Counts, compactness, and exported inertia diagnostics
describe these rounded centers, which are also used for replay.

Both final nonempty clusters and positive contributor counts used in the last
full-precision centroid update must meet the floor. Checking only final
assignments is insufficient after early stopping:
a center computed from one observation may subsequently attract more observations.
Empty centers are reset to zero and contain no participant measurements.

Manual mode keeps the ordinary lowest-inertia initialization, then rejects the
whole analysis if it fails the floor. No report, profiles, or reusable centers
are returned, and k is not changed automatically.

Elbow mode keeps the lowest-fitting-inertia eligible initialization for each k.
Eligibility uses the rounded-center counts and the original contributor counts;
the initialization ranking still uses the full-precision fitting inertia. A k with
no eligible initialization is omitted from selection and exported inertia
diagnostics. The existing geometric criterion is applied to eligible k values.
A single eligible k is returned with a warning; with two eligible values the
smaller is selected with an ambiguity warning. If none qualify, the analysis
fails. Rejected candidates' centers, counts, and inertias are not exported.

The final assignment check can reject a model whose full-precision counts passed
the floor. Rounding can move a boundary or collapse nearby centers. No extra
centroid update is performed and the iteration budget is unchanged.

All observations remain in fitting; this policy does not drop outliers or merge
clusters. It addresses small-cohort centroid disclosure, but is not differential
privacy or protection against all inference from repeated or overlapping analyses.

## Health use cases

K-means is useful when the selected variables describe baseline patient
characteristics and the goal is exploratory grouping. Example variables:

| Variable | Meaning |
|---|---|
| `age` | Age at baseline. |
| `crp` | Inflammation marker. |
| `bmi` | Body mass index. |
| `systolic_bp` | Systolic blood pressure. |

Example interpretation:

- `cluster_1`: younger patients with lower `crp` and lower `systolic_bp`.
- `cluster_2`: older patients with higher `crp` and higher `systolic_bp`.

These clusters are not diagnoses. They are statistical summaries of selected
baseline variables. A clinician or domain expert must decide whether the
patterns are clinically meaningful.

K-means can also be used before another algorithm. For example, a request can
create `kmeans_cluster` from `age`, `crp`, and `bmi`, then use that derived
categorical variable as a covariate in linear regression, logistic regression,
or Cox regression. This supports questions such as whether a baseline cluster
is associated with an outcome after adjustment.

## UI contract

The UI should expose these controls:

| Control | Values | Notes |
|---|---|---|
| K selection | `manual`, `elbow` | Manual shows `k`; elbow shows `k_min` and `k_max`. |
| Number of clusters | integer `k` | Used only in manual mode. |
| Cluster category prefix | text `enumeration_prefix` | Defaults to `cluster_`. |
| Minimum K / Maximum K | integers `k_min`, `k_max` | Used only in elbow mode. |
| Maximum iterations | integer `maxiter` | Upper bound for Lloyd iterations. |
| Tolerance | real `tol` | Convergence threshold. |
| Initialization method | `random_range`, `multi_start_random_range` | Elbow keeps the lowest-inertia eligible fit; manual validates its ordinary best fit. |
| Number of initializations | integer `n_init` | Relevant only for `multi_start_random_range`. |

The result view should show:

- selected variables
- selected `k`
- size interval per cluster, not exact count
- cluster center for every fitted cluster
- textual profile and interpretation per cluster
- warnings for non-convergence and empty clusters

## Outputs

| Field | Description |
|---|---|
| `title` | Result title. |
| `result_type` | `privacy_safe_cluster_report`. |
| `variables` | Variables used for clustering. |
| `k_selection` | `manual` or `elbow`. |
| `selected_k` | Number of fitted clusters. |
| `initialization_method` | Initialization method used by the fitted model. |
| `n_init` | Number of initializations actually evaluated. |
| `selected_initialization` | Zero-based index of the initialization kept. |
| `n_obs_interval` | Total observation count interval. |
| `center_definition` | Explains the mean computed in the last centroid update. |
| `intended_use` | Supported high-level uses. |
| `privacy_note` | Summary of privacy masking. |
| `clusters` | Per-cluster privacy-safe interval, center, profile, and interpretation. |
| `elbow` | Diagnostics for eligible candidates when `k_selection=elbow`. |
| `reusable_preprocessing` | Replay contract for creating a selected K-means categorical variable downstream. |
| `warnings` | Privacy, convergence, or empty-cluster warnings. |
| `limitations` | Clinical and statistical limitations. |

The result does not include per-observation cluster labels.

## K-means as preprocessing

The `kmeans_cluster_creator` preprocessing step creates a categorical cluster
variable for downstream algorithms. It uses the supplied fitted centers when
`reusable_preprocessing` is provided and fits a new model otherwise.

The creator uses the existing worker minimum-row checks; it adds no separate
per-cluster minimum for downstream analysis. Reporter release checks apply to
the fitting cohort, not to populations changed by preprocessing or downstream
algorithms. Such changes can produce small groups even when the total row count
passes. The API executes preprocessing in request order and does not enforce a
UI restriction on steps after cluster creation.
The fingerprint checks context but does not authenticate replay coordinates.
The existing row checks do not guarantee downstream group privacy or differential privacy.

Preprocessing requests accept `k` from 1 to 100, including when replaying a
fitted model. The fitting parameters have the same accepted ranges as K-means:
`maxiter` from 1 to 100, `n_init` from 1 to 20, `tol` from 0 to 1.0, and
`random_state` from 0 to 4,294,967,276. Values outside these ranges are rejected
during request validation. During fitting, `random_range` uses one
initialization and `multi_start_random_range` uses `n_init` initializations.

The only supported output mode is `full`, creating one categorical column with
one category per fitted cluster. With the default prefix, identifiers are
`cluster_1`, `cluster_2`, ..., `cluster_k`. A custom `enumeration_prefix` changes
these identifiers consistently in the report, stored centers, and created column.
Internal cluster indices remain zero-based.

The reusable preprocessing contract retains the
cluster variables, reported fitted centers rounded to six decimal places, source data context, available outputs,
and cluster choices, and includes `enumeration_prefix`. It contains neither
row-level assignments nor random seeds.

Use `build_kmeans_preprocessing_parameters(reusable, new_column_names=["group"])`
to populate the creator request. This supplies the complete
`reusable_preprocessing` payload plus `k` (the actual fitted center count) and
`enumeration_prefix`. Users choose only the new column name; the count and prefix
are copied from the fitted model. In elbow mode, the actual count corresponds to
`selected_k`, not the original manual `k` setting.

The creator's output enumeration specification is:

```json
{
  "source_parameter_name": "k",
  "source_type": "prefixed_range",
  "prefix_parameter_name": "enumeration_prefix"
}
```

Clients generate categories by concatenating the prefix with numbers 1 through
`k`, without inspecting nested centers. The creator validates that these
identifiers exactly match its replay model. It also requires the original data
model, datasets, filters, and clustering features. Replay center coordinates must
be finite numerical values. Assignment uses generated
numeric order, including for more than nine clusters or prefixes containing
underscores.

Compatibility: this intentionally replaces zero-based identifiers and scalar
`code` creator requests. Replay payloads must satisfy the current model directly;
there is no schema-version field, migration, or legacy payload support. Update
clients and service together; rollback requires restoring both the old service
and its matching consumers/model payloads.

Privacy compatibility: successful report and replay field shapes are unchanged.
Manual requests previously returning small-cluster centers now fail. Elbow can
select a different initialization or k and return fewer inertia entries than
the requested range. Clients must handle analysis errors and sparse eligible
candidate ranges. Independent creator fitting still uses its existing numerical
method and the worker's existing row checks, without a creator-specific group floor.
Rolling back these protections restores disclosure risks and requires privacy
review.
