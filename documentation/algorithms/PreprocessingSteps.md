# Preprocessing Steps

## Table of contents

- [Overview](#overview)
- [Inputs](#inputs)
  - [Required inputs](#required-inputs)
  - [Parameters](#parameters)
- [Preprocessing method](#preprocessing-method)
- [Federated computation](#federated-computation)
  - [Aggregated quantities](#aggregated-quantities)
  - [Federated flow](#federated-flow)
- [Technical decisions](#technical-decisions)
- [Outputs](#outputs)
- [Validation against state-of-the-art implementation](#validation-against-state-of-the-art-implementation)
- [Limitations and assumptions](#limitations-and-assumptions)

## Overview

Preprocessing steps transform selected variables before an algorithm is fitted or
evaluated. They are configured per request and run before the main statistical or
machine-learning method.

Steps are organized by domain and identified by `PreprocessingStep` inheritance.
Recursive discovery exposes the complete set through the preprocessing registry
and `GET /specifications/preprocessing`; folder location does not affect their
availability.

| Step | Purpose | Runtime module |
| --- | --- | --- |
| Missing Values Handler | Drop or impute missing values per variable. | [missing_values/missing_values_handler.py](../../exaflow/algorithms/exareme3/missing_values/missing_values_handler.py) |
| Outlier Winsorizer | Clip numerical outliers using configured bounds. | [outliers/outlier_winsorizer.py](../../exaflow/algorithms/exareme3/outliers/outlier_winsorizer.py) |
| Nominal Column Creator | Create a nominal column from filter rules. | [feature_engineering/nominal_column_creator.py](../../exaflow/algorithms/exareme3/feature_engineering/nominal_column_creator.py) |
| Binary Column Creator | Mark rows matching a filter with `1` and all others with `0`. | [feature_engineering/binary_column_creator.py](../../exaflow/algorithms/exareme3/feature_engineering/binary_column_creator.py) |
| Standard Scaler | Create numerical columns standardized using pooled sufficient statistics, retaining the sources. | [feature_engineering/standard_scaler.py](../../exaflow/algorithms/exareme3/feature_engineering/standard_scaler.py) |
| Asinh | Create pointwise inverse-hyperbolic-sine outputs, retaining the sources. | [feature_engineering/asinh_transformer.py](../../exaflow/algorithms/exareme3/feature_engineering/asinh_transformer.py) |
| Square Root | Create nonnegative-source square-root outputs, retaining the sources. | [feature_engineering/sqrt_transformer.py](../../exaflow/algorithms/exareme3/feature_engineering/sqrt_transformer.py) |
| Log1p | Create nonnegative-source log-one-plus outputs, retaining the sources. | [feature_engineering/log1p_transformer.py](../../exaflow/algorithms/exareme3/feature_engineering/log1p_transformer.py) |
| Min-Max Scaler | Create numerical columns scaled using pooled minima and maxima, retaining the sources. | [feature_engineering/minmax_scaler.py](../../exaflow/algorithms/exareme3/feature_engineering/minmax_scaler.py) |
| Max-Abs Scaler | Create numerical columns divided by pooled absolute maxima, retaining the sources. | [feature_engineering/maxabs_scaler.py](../../exaflow/algorithms/exareme3/feature_engineering/maxabs_scaler.py) |
| Robust Scaler | Create median/IQR-scaled numerical columns using refined histogram quartiles, retaining the sources. | [feature_engineering/robust_scaler.py](../../exaflow/algorithms/exareme3/feature_engineering/robust_scaler.py) |
| Longitudinal Transformer | Convert two-visit records into first, second, or difference variables. | [longitudinal/longitudinal_transformer.py](../../exaflow/algorithms/exareme3/longitudinal/longitudinal_transformer.py) |
| KMeans Column Creator | Assign a categorical cluster using stored centers or an independently fitted model. | [cluster/kmeans_cluster_creator.py](../../exaflow/algorithms/exareme3/cluster/kmeans_cluster_creator.py) |
| PCA Column Creator | Create selected numerical component scores using a stored or independently fitted model. | [decomposition/pca_column_creator.py](../../exaflow/algorithms/exareme3/decomposition/pca_column_creator.py) |

Related reports and transformations share their domain: the outlier report
sits beside winsorization, and K-means sits beside its cluster column creator.
The report imports validation from the winsorizer that owns the clipping rules.
The cluster column creator imports replay models and fingerprint helpers from
K-means, which owns the fitted result contract.

## Inputs

### Required inputs

Each step selects columns using its required, ordered `variables` list.
The list can reference raw columns in `inputdata.variables` and outputs of
earlier steps. The worker applies column changes to the selected inputs and
adds declared outputs to the working table. Row drops apply to the whole
working table. Missing Values Handler and Longitudinal Transformer select
every current workflow column. The longitudinal transformer also uses dataset,
subject, and visit identifiers to match records.

### Parameters

| Step | Parameter | Description |
|---|---|---|
| Missing Values Handler | `strategies` | Per-variable strategy: `drop`, `mean`, `median`, `most_frequent`, or `constant`. |
| Missing Values Handler | `fill_values` | Replacement values for variables using `constant`. |
| Outlier Winsorizer | `strategies` | Per-variable outlier clipping strategy. |
| Outlier Winsorizer | `tails` | Per-variable tail selection. |
| Outlier Winsorizer | `folds` | Per-variable clipping threshold. |
| Binary Column Creator | `filter` | One required filter selecting rows assigned code `1`. |
| Nominal Column Creator | `rules`, `default_enumeration` | Category filters over the selected variables and a required, nonblank category for unmatched rows. |
| Standard Scaler | `new_column_names` | One new name per source, in the same order; sources are retained. |
| Asinh / Square Root / Log1p | `new_column_names` | One output name per selected variable, in the same order. |
| Min-Max / Max-Abs Scaler | `new_column_names` | One output name per selected variable, in the same order. |
| Min-Max Scaler | `feature_range` | Finite increasing lower and upper output bounds; defaults to `[0, 1]`. |
| Robust Scaler | `new_column_names` | One output name per selected variable, in the same order. |
| Longitudinal Transformer | `visit1`, `visit2` | Visit identifiers to align. |
| Longitudinal Transformer | `strategies` | Per-variable strategy: `first`, `second`, or `diff`. |
| Column creators | `new_column_names` | Ordered names for the created columns. |
| KMeans Column Creator | `k`, `enumeration_prefix` | Cluster count and category prefix, consistent with the reusable model when provided. |
| KMeans Column Creator | `reusable_preprocessing` | Optional replay payload returned by a fitted K-means analysis. |
| KMeans Column Creator | `init_method`, `n_init`, `tol`, `maxiter`, `random_state` | Fitting controls for independent execution. |
| PCA Column Creator | `reusable_preprocessing` | Optional PCA recipe. Select the same features in the step's `variables` list. |
| PCA Column Creator | `selected_components` | Ordered component identifiers for the generated columns. |

## Preprocessing method

### Missing values

Missing values can be dropped or replaced. Mean, median, and most-frequent
imputation are computed from the data available at each site. Constant
imputation uses user-provided scalar values.

### Outlier winsorization

Numerical variables can be clipped with Gaussian, IQR, MAD, or quantile bounds.
See [Outlier Winsorizer](outlier_winsorizer.md) for the detailed clipping
rules.

### Nominal column creation

Each row receives the category from its matching rule or `default_enumeration`
if no rule matches. A row matching multiple rules causes the request to fail.
The output metadata includes the category keys from `rules` and the default.

### Binary column creation

Run `binary_column_creator` after `missing_values_handler`. Select one or more
continuous, discrete, nominal, ordinal or binary columns. Supply one unused
name in `new_column_names` and one `filter`. The step retains the source columns
and adds a binary column with integer `1` for matches and `0` for every other row.
It uses the same filter operators as Nominal Column Creator. For example, a
numeric threshold can use `greater_or_equal` and a compound condition can nest
`AND` and `OR` groups. All referenced columns must be selected by the step.

For example, to model category `3` against all other categories, include
`alzheimerbroadcategory` in the input and missing-value step, then append this step.

```json
{
  "name": "binary_column_creator",
  "variables": ["alzheimerbroadcategory"],
  "parameters": {
    "new_column_names": ["case_flag"],
    "filter": {"id": "alzheimerbroadcategory", "operator": "equal", "value": 3}
  }
}
```

For logistic regression, set `y` to `["case_flag"]` and `positive_class` to `1`.

### Standard scaling

`standard_scaler` subtracts the pooled mean and divides by population standard
deviation (`ddof=0`). It appends one caller-named numerical output per source
and retains the sources. Configure the earlier Missing Values Handler to drop
or fill missing values in the selected sources so the scaled columns are
complete. Constant scales use one. See
[Standard Scaler](standard_scaler.md) for the numerical and privacy contracts.

### Pointwise numerical transformations

`asinh_transformer`, `sqrt_transformer`, and `log1p_transformer` append real
numerical outputs using local computations. Asinh accepts finite negative
values. Square root and log1p require nonnegative values. Configure the earlier
Missing Values Handler to drop or fill missing values in the selected sources.
See [Asinh](asinh_transformer.md),
[Square Root](sqrt_transformer.md), and [Log1p](log1p_transformer.md).

### Extrema-based scaling

`minmax_scaler` uses pooled minima and maxima; `maxabs_scaler` uses pooled
absolute maxima. Both retain sources and append one complete numerical output
per source. Configure the earlier Missing Values Handler to drop or fill missing
values in the selected sources. Before fitting, the runtime checks the total
rows on each worker after earlier steps. See [Min-Max Scaler](minmax_scaler.md)
and [Max-Abs Scaler](maxabs_scaler.md) for parameters and integration.

### Robust scaling

`robust_scaler` subtracts an estimated pooled median and divides by estimated
pooled IQR. It reuses iteratively refined histograms and retains source columns.
Configure the earlier Missing Values Handler to drop or fill missing values in
the selected sources. Exactly zero IQR uses one. See
[Robust Scaler](robust_scaler.md) for its approximation and output contracts.

### Longitudinal transformation

For two selected visits, records are matched by dataset and subject identifier.
Variables can retain the first visit value, retain the second visit value, or
use the difference:

```text
diff = value_at_visit2 - value_at_visit1
```

For the `diff` strategy, variable values are transformed to `visit2 - visit1`,
but the original variable code is preserved.

### KMeans cluster creation

KMeans cluster creation can replay centers from a previous K-means analysis or
fit directly on explicit clustering variables. It creates one categorical column with one category
per fitted cluster for downstream algorithms that accept categorical covariates.
The replay payload must match the data model, datasets, filters, and clustering
variables of the current analysis.

### PCA component creation

PCA column creation uses the features in a saved recipe or fits directly on
the selected numerical variables. It produces one numerical score column
per `selected_components` entry. Supply one output name per component in
the same order.

## Federated computation

Preprocessing is applied without sharing row-level data. Most transformations
are computed independently at each site. Steps that require alignment, such as
longitudinal matching, use the requested fixed identifier columns. Standard,
extrema-based, and robust scaling fit pooled statistics through aggregation;
independent PCA and K-means fitting also require aggregate computation.

### Aggregated quantities

| Quantity | Purpose |
|---|---|
| Local means, medians, and modes | Impute missing values with per-site summaries. |
| Local outlier bounds | Clip numerical variables before downstream computation. |
| Pooled observed sums and counts | Fit the standard scaler's global mean without exchanging observations. |
| Pooled squared and residual deviation sums | Fit its corrected two-pass population variance. |
| None for Asinh / Square Root / Log1p | Pointwise computation uses only local observations and fitted feature schema. |
| Pooled minima and maxima | Fit min-max scaling without transferring observations. |
| Pooled maximum absolute values | Fit max-absolute scaling without additional count reductions. |
| Pooled histogram bounds and counts | Fit robust-scaling quartiles through iterative refinement without exchanging observations. |
| Dataset, subject, and visit identifiers | Match records for longitudinal transformations. |
| Updated metadata | Preserve transformed variable types, names, and ranges. |

### Federated flow

The following outlines available operations, not a fixed execution order: only
requested steps run, in request-list order.

```text
Input:
    selected variables
    preprocessing configuration

Step 1:
    Validate preprocessing parameters against selected variables and metadata.

Step 2:
    Apply missing-value strategies:
        drop rows or fill missing values
        validate constant fill values

Step 3:
    Apply outlier winsorization when configured:
        compute local bounds
        clip selected numerical variables
        update metadata bounds

Step 4:
    Apply longitudinal transformation when configured:
        filter to the selected visits
        match records by subject and dataset
        compute first, second, or difference variables
        update variable names and metadata

Step 5:
    Apply model-derived column creation when configured:
        replay a stored PCA/K-means model or fit on selected variables
        create the declared numerical scores or categorical cluster column

Step 6:
    Apply scaling when configured:
        standard: aggregate sums/counts, then centered deviation statistics
        min-max: aggregate minima and maxima
        max-absolute: aggregate absolute maxima
        robust: aggregate refined-histogram quartiles
        retain the sources and append ordered numerical columns

Step 7:
    Pass transformed data and metadata to the downstream algorithm.

Output:
    transformed data, transformed variable selections, and transformed metadata
```

## Technical decisions

- Missing-value imputation statistics are local, not combined global statistics.
- Mean and median imputation are restricted to numerical variables.
- Constant categorical fills must be compatible with metadata categories.
- Outlier winsorizer bounds are local and can differ across sites.
- Standard, Min-Max, Max-Abs, and Robust Scalers fit pooled statistics. The minimum
  row count applies to each worker's full input after earlier steps.
- Longitudinal `diff` is restricted to numerical variables.
- Longitudinal transformation requires exactly one strategy for every selected
  workflow variable.
- KMeans and PCA column creators can replay stored models or fit independently.
- KMeans cluster outputs are categorical covariates, not clinical diagnoses.
- Preprocessing runs in request order. Each built-in step other than Missing
  Values Handler requires it earlier in the list. Supply a strategy for every
  workflow column available to the handler.

## Outputs

Each step other than Missing Values Handler must produce complete values in
the columns it creates or replaces. For longitudinal reshaping, this applies
to the transformed analysis columns in the paired result. The worker rejects
an incomplete result before applying it.

Column creators declare an `outputs` object containing `new_column_names_param`
and ordered `columns`. Each definition produces one column unless its optional
`column_count_param` references a required integer or list request parameter.
In that case it repeats by the supplied positive integer or nonempty list's
length, according to the referenced parameter specification. The names
parameter is a required list whose length equals the total expanded count.
The categorical and K-means creators each produce one column and accept
`new_column_names: ["chosen_name"]`. The PCA creator derives its score column
count from `selected_components`. Standard, Min-Max, and Max-Abs Scalers derive
their output count from the step's `variables` list using
`column_count_from_variables`.

Each column declares a CDE `type` (`continuous`, `discrete`, `nominal`, `ordinal`, or `binary`). Numerical columns serialize `enumerations: null`. Fixed definitions serialize `column_count_param: null`; unused enumeration-source references are also null.
Nominal columns require a source rule:
`dict_keys` uses `source_parameter_name` and can include an
`additional_value_parameter_name`; `prefixed_range` additionally requires
`prefix_parameter_name` and generates one-based categories from the count.
The nominal creator uses the keys of `rules` and `default_enumeration`.
Binary output codes are fixed. The specification has no enumeration source
and the derived CDE always declares integer codes `[0, 1]` in that order,
even if only one value occurs.
K-means uses its fitted count and prefix. See the
[API output contract](../api-specification.md#preprocessingoutputsspecificationdto)
for the complete schema and a mixed fixed/dynamic numerical example.

The controller and worker transformation hooks validate declared names, types,
and metadata consistently. Existing metadata fields are preserved. Fixed and
dynamic definitions can be mixed: consume one name per fixed entry and the
specified number per dynamic entry, in declaration order. All repetitions
inherit their definition's type and enumeration rule, using independent
metadata dictionaries. `min` is optional UI metadata for count parameters;
positive counts are enforced at runtime regardless. No literal `column_count`
field is supported. Existing steps that modify columns without creating
new ones do not declare this output container.

This replaces scalar `code` requests and the former `output` metadata. Consumers
must migrate together; no legacy aliases are provided.

| Field | Description |
|---|---|
| Transformed data | Rows and values after preprocessing. |
| Transformed `x` and `y` | Variable selections after renaming or filtering. |
| Transformed metadata | Metadata updated for type promotions, bounds, and renamed variables. |

## Validation against state-of-the-art implementation

Missing-value behavior is aligned with common imputation strategies such as
`sklearn.impute.SimpleImputer`, with the important distinction that summary
statistics are computed per site. Winsorization is aligned with standard
Gaussian, IQR, MAD, and quantile clipping rules. Pooled standard scaling is
aligned with `sklearn.preprocessing.StandardScaler` with `ddof=0`, including
missing values, empty participants, constant features, and numerical stability
regressions. Longitudinal transformation is a
deterministic record-alignment and arithmetic transformation validated by
focused preprocessing and downstream algorithm tests.

## Limitations and assumptions

- Preprocessing can change the estimand of downstream statistical tests.
- Local imputation and local winsorization can produce different transformed
  values at different sites.
- Longitudinal transformation requires reliable subject and visit identifiers.
- Difference transformations require numerical variables.
- Preprocessing should be chosen to match the scientific interpretation of the
  downstream analysis.
