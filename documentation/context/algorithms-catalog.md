# Complete Algorithms, Preprocessing & Fedloom Catalog

- **Scope:** Authoritative lookup tables for all **30 Exareme3 algorithms**,
  **13 preprocessing steps**, **Fedloom exports**, and validator layout
  exceptions.

## Exareme3 Algorithms (`exaflow/algorithms/exareme3/`) — 30 Total

All inherit `Algorithm`, set `enabled=True`, `AlgorithmType.EXAREME3`,
`requires_validation_datasets=False`, default `enable_lazy_aggregation`.
Legend: **Agg** = `AGGREGATION_SERVER`; **Min** = UDF `check_min_rows`;
**Id** = `identical_results`; **Pre** = `required_preprocessing` (`MV` =
`missing_values_handler`); **DS** = `add_dataset_variable`.

| Spec Name | Class | Path (`exareme3/...`) | Agg/Min/Id/Pre/DS | Fedloom Core | Key Traits |
| --- | --- | --- | --- | --- | --- |
| `kmeans` | `KMeans` | `cluster/kmeans.py` | Y/Y/Y/MV/N | `cluster.kmeans.KMeans` | `manual`/`elbow` k; interval counts; HMAC-signed replay |
| `pca` | `PCA` | `decomposition/pca.py` | Y/Y/Y/MV/N | `decomposition.pca.PCA` | Unsigned `PCAReusablePreprocessing` recipe |
| `cox_regression_classical` | `ClassicalCoxRegression` | `linear_model/cox_regression_classical.py` | Y/Y/Y/MV/N | `ClassicalCoxRegression` | `y`=time, `x`=event+covs; binary `event_var`+`positive_class`; Breslow |
| `cox_regression_stacked` | `StackedCoxRegression` | `linear_model/cox_regression_stacked.py` | Y/Y/Y/MV/N | `StackedCoxRegression` | Same + `time_grid_strategy`, `n_time_bins` |
| `linear_regression` | `LinearRegression` | `linear_model/linear_regression.py` | Y/Y/Y/MV/N | `Pipeline` + `OLS` | `f_stat_status` (`finite`/`perfect_fit`/`undefined`) |
| `linear_regression_cv` | `LinearRegressionCV` | `linear_model/linear_regression_cv.py` | Y/Y/Y/MV/N | `Pipeline`, `OLS`, `CrossValidator`, `RegressionScorer` | `n_splits` 2..20; `root_mean_sq_error`; `[null,null]` on non-finite fold |
| `linear_svm` | `LinearSVM` | `linear_model/linear_svm.py` | Y/Y/N/MV/N | **None** (`sklearn.svm.SVC`) | Averages worker params on controller; `gamma`/`C` in `[0,1]` |
| `logistic_regression` | `LogisticRegression` | `linear_model/logistic_regression.py` | Y/Y/Y/MV/N | `Pipeline` + `LogisticRegression` | `y`: `binary`/`ordinal`/`nominal`; one-vs-rest `positive_class` |
| `logistic_regression_cv` | `LogisticRegressionCV` | `linear_model/logistic_regression_cv.py` | Y/Y/Y/MV/N | `+ CrossValidator`, `ClassificationScorer` | `n_splits` 2..20; 101-threshold ROC/AUC; categorical `y` |
| `lmm` | `LMM` | `mixed_effects/lmm.py` | Y/Y/**N**/MV/N | `mixed_effects.LMM` | 1-2 `grouping_var` from `x`; `P(>|t|)` |
| `glmm_binary` | `GLMMBinary` | `mixed_effects/glmm_binary.py` | Y/Y/**N**/MV/N | `mixed_effects.GLMMBinary` | Binary `y` + `positive_class`; 1-2 `grouping_var`; `P(>|z|)` |
| `glmm_ordinal` | `GLMMOrdinal` | `mixed_effects/glmm_ordinal.py` | Y/Y/**N**/MV/N | `mixed_effects.GLMMOrdinal` | Ordinal `y`; optional `category_order` == declared; `cutpoints` |
| `naive_bayes_categorical` | `NaiveBayesCategorical` | `naive_bayes/naive_bayes_categorical.py` | Y/Y/Y/MV/N | `Pipeline`, `OrdinalEncoder`, `CategoricalNB` | Categorical `x` & `y` |
| `naive_bayes_categorical_cv` | `NaiveBayesCategorical` *(dup)* | `naive_bayes/naive_bayes_categorical_cv.py` | Y/Y/Y/MV/N | `+ CrossValidator`, `MulticlassClassificationScorer` | `n_splits` 2..20; `NBResult` |
| `naive_bayes_gaussian` | `NaiveBayesGaussian` | `naive_bayes/naive_bayes_gaussian.py` | Y/Y/Y/MV/N | `GaussianNB` | Categorical `y`, numerical `x` |
| `naive_bayes_gaussian_cv` | `NaiveBayesGaussianCV` | `naive_bayes/naive_bayes_gaussian_cv.py` | Y/Y/Y/MV/N | `+ CrossValidator`, `MulticlassClassificationScorer` | `n_splits` 2..20; `var_smoothing=1e-9`; `NBResult` |
| `outlier_report` | `OutlierReport` | `outliers/outlier_report.py` | **N**/**N**/N/MV/**Y** | `OutlierReport`, `WinsorizationHelper` | Local per-dataset report; masks `< min_rows` |
| `anova_oneway` | `AnovaOneWay` | `statistics/anova_oneway.py` | Y/Y/Y/MV/N | `AnovaOneWay` | Tukey HSD (`tuckey_test`), `min_max_per_group`, `ci_info` |
| `anova_twoway` | `AnovaTwoWay` | `statistics/anova_twoway.py` | Y/Y/Y/MV/N | `AnovaTwoWay` | 2 categorical `x`; `sstype` in `{1, 2}` |
| `binned_mann_whitney_u_test` | `BinnedMannWhitneyUTest` | `statistics/binned_mann_whitney_u_test.py` | Y/Y/Y/MV/N | `BinnedMannWhitneyUTest` | `groupA != groupB`, `alt_hypothesis`, `num_bins` 2..200 (40) |
| `chi_squared` | `ChiSquared` | `statistics/chi_squared.py` | Y/Y/**N**/MV/N | `ChiSquared` | Not in `AlgorithmName`; UDF returns 6-tuple |
| `describe` | `Describe` | `statistics/describe.py` | Y/**N**/N/**none**/**Y** | `DescriptiveStatistics` | Per-dataset + `"all datasets"` (incl. quartiles); masks `< min_rows` |
| `fisher_exact` | `FisherExact` | `statistics/fisher_exact.py` | Y/Y/**N**/MV/N | `FisherExact` | Not in `AlgorithmName`; binary `x` & `y`; UDF returns 4-tuple |
| `histogram` | `Histogram` | `statistics/histogram.py` | Y/Y/Y/MV/N | `DescriptiveStatistics.hist` | `bins` 1..100 (20); `simple`/`wilkinson`; masks `< min_rows` |
| `pearson_correlation` | `PearsonCorrelation` | `statistics/pearson_correlation.py` | Y/Y/Y/MV/N | `DescriptiveStatistics.corrcoef` | Optional `x` (defaults to `y`); `alpha` 0..1 (0.95) |
| `quartiles` | `QuartilesAlgorithm` | `statistics/quartiles.py` | Y/Y/Y/**none**/N | `Percentile` | Not in `AlgorithmName`; `[0.25,0.5,0.75]`, `num_bins` 2..100 (20) |
| `standardized_mean_difference` | `StandardizedMeanDifference` | `statistics/standardized_mean_difference.py` | Y/Y/Y/MV/N | `StandardizedMeanDifference` | Pairwise Cohen's d (`>= min_rows`); `InsufficientDataError` if `< 2` groups |
| `ttest_independent` | `TTestIndependent` | `statistics/ttest_independent.py` | Y/Y/Y/MV/N | `TTestIndependent` | Equal-variance pooled t-test; `groupA`/`groupB` |
| `ttest_onesample` | `TTestOneSample` | `statistics/ttest_onesample.py` | Y/Y/Y/MV/N | `TTestOneSample` | `mu` (`-10..10`, default `0.0`) |
| `ttest_paired` | `TTestPaired` | `statistics/ttest_paired.py` | Y/Y/Y/MV/N | `TTestPaired` | Difference `x - y` |

## Exareme3 Preprocessing Steps — 13 Total

| Spec Name | Class (`exareme3/...`) | Effect | `check_min_rows` | Agg | Outputs / Updates | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `missing_values_handler` | `MissingValuesHandler` (`missing_values/`) | `FILTER` | N | N | `updated_variables` = non-`drop` | `requires_all`; `ReqPre=[]`; `{drop,mean,median,most_frequent,constant}`; exempt from completeness |
| `longitudinal_transformer` | `LongitudinalTransformer` (`longitudinal/`) | `RESHAPE` | N | N | Reshapes in-place | `requires_all`; `required_input_variables=[dataset,subjectid,visitid]`; `visit1 != visit2`; `{first,second,diff}` |
| `outlier_winsorizer` | `OutlierWinsorizer` (`outliers/`) | `PRESERVE` | N | N | `updated_variables = variables` | Local `WinsorizationHelper`; promotes `discrete->continuous`; writes worker `min`/`max` |
| `nominal_column_creator` | `NominalColumnCreator` (`feature_engineering/`) | `PRESERVE` | N | N | 1 `NOMINAL` (`DICT_KEYS`) | 12-op `AND`/`OR` rules + `default_enumeration`; rejects `>1` match; `Int64` `1..K` |
| `kmeans_cluster_creator` | `KMeansClusterCreator` (`cluster/`) | `PRESERVE` | `self._centers is None` | Y | 1 `NOMINAL` (`PREFIXED_RANGE`) | Fits `KMeans` or replays HMAC-verified centers; `Int64` `1..k` |
| `pca_column_creator` | `PCAColumnCreator` (`decomposition/`) | `PRESERVE` | **Y** | Y | `CONTINUOUS` (`column_count_param="selected_components"`) | Always re-fits `PCA.fit_transform` |
| `standard_scaler` | `StandardScalerStep` (`feature_engineering/`) | `PRESERVE` | **Y** | Y | `CONTINUOUS` (`from_variables`) | Pooled mean, `ddof=0` std |
| `minmax_scaler` | `MinMaxScalerStep` (`feature_engineering/`) | `PRESERVE` | **Y** | Y | `CONTINUOUS` (`from_variables`) | Finite strictly increasing `feature_range` |
| `maxabs_scaler` | `MaxAbsScalerStep` (`feature_engineering/`) | `PRESERVE` | **Y** | Y | `CONTINUOUS` (`from_variables`) | Pooled max abs |
| `robust_scaler` | `RobustScalerStep` (`feature_engineering/`) | `PRESERVE` | **Y** | Y | `CONTINUOUS` (`from_variables`) | Histogram quartiles median/IQR |
| `asinh_transformer` | `AsinhTransformerStep` (`feature_engineering/`) | `PRESERVE` | N | N | `CONTINUOUS` (`from_variables`) | Local `AsinhTransformer` |
| `log1p_transformer` | `Log1pTransformerStep` (`feature_engineering/`) | `PRESERVE` | N | N | `CONTINUOUS` (`from_variables`) | Local `Log1pTransformer` (nonnegative only) |
| `sqrt_transformer` | `SqrtTransformerStep` (`feature_engineering/`) | `PRESERVE` | N | N | `CONTINUOUS` (`from_variables`) | Local `SqrtTransformer` (nonnegative only) |

*(All steps except `missing_values_handler` require `missing_values_handler`.)*

## Fedloom Library Inventory

Package root: `exaflow/algorithms/fedloom/`.

Root `__all__` exports 34 symbols, plus `exceptions.py` (157 `FedErrorReason`s)
and root `pipeline.py` (`Pipeline`, `PipelineStep`).

| Domain | Modules & Key Symbols | Root Exported? | Docs (`fedloom/docs/`) |
| --- | --- | --- | --- |
| `cluster` | `kmeans.py`: `KMeans`, `KMeansResults`, `KMeansSelectionResults`, `assign_clusters`, `NoEligibleKMeansModelError` | **No** | `kmeans.md` |
| `compose` | `ColumnTransformer`, `make_column_selector`, `Passthrough` | Yes (all 3) | 3 pages |
| `decomposition` | `pca.py`: `PCA`, `canonicalize_component_signs` | Yes (`PCA`) | `pca.md` |
| `feature_engineering` | `AsinhTransformer`, `Log1pTransformer`, `SqrtTransformer`, `StandardScaler`, `RobustScaler`, `MinMaxScaler`, `MaxAbsScaler`, `OneHotEncoder`, `OrdinalEncoder` (+ internal `transformer.py`, `numerical_utils.py`) | Yes (all 9) | 9 pages |
| `linear_model` | `OLS`, `LogisticRegression`, `ClassicalCoxRegression`, `StackedCoxRegression` (+ `*Results`) | Yes (all 4) | 4 pages |
| `mixed_effects` | `LMM`, `GLMMBinary`, `GLMMOrdinal` (+ `mixed_effects_utils.py`) | Yes (all 3) | 3 pages |
| `model_selection` + `cross_validation` | `CrossValidator`, `KFoldSplitter`, `RegressionScorer`, `ClassificationScorer`, `MulticlassClassificationScorer` | 4 of 5 (**omits `MulticlassClassificationScorer`**) | 3 pages |
| `naive_bayes` | `CategoricalNB`, `GaussianNB` | **No** | 2 pages |
| `outliers` | `OutlierReport`, `WinsorizationHelper`, `OutlierRule`, `OutlierBounds` | Yes (`OutlierReport`) | `outlier_report.md` |
| `sql` | `SQL`, `SQLStart`, `SQLAfter*`, `SQLResults` | **No** | None |
| `statistics` | 15 modules; `statistics/__init__.py` exports 12 (**omits** `ChiSquared`, `CrossTabTable`, `FisherExact`, `*Histogram` helpers, `PrimitiveStatistics`) | 8 only (**also omits** `Describe`, `GroupedHistogram`, `PearsonCorrelation`, `Percentile`) | 15 pages (`primitive_statistics` none) |
| `utils`, `validation` | `AggregationClient`, `Estimator`, `Transformer`, `Splitter`, `Scorer`, `NumpyAggregator`; `ArrayPolicy`, `ParameterRule`, 18 `check_*` helpers | No | `input_validation.md` |

## Known Existing-Algorithm Validator Layout Exceptions

Do not rename or fabricate fixtures unless asked:

- `kmeans`: input-based prod tests without `kmeans_expected.json`.
- `linear_regression_cv`, `logistic_regression_cv`: prod tests at
  `test_linearregression_cv.py` and `test_logisticregression_cv.py`.
- `logistic_regression_cv`: standalone core tests in `test_classification_cv.py`.
- 21 display-style app docs mapped in `PREFERRED_DOC_PATHS`
  (`.agents/skills/exaflow-algorithm-validate/scripts/validate_algorithms.py`).
