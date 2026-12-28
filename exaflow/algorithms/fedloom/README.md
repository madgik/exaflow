# Fedloom

Fedloom provides federated statistical models, tests, transformations, and
model-selection components that operate on local arrays, dataframes, and
aggregated quantities. Callers provide the data and aggregation client.

The method pages below are the canonical descriptions of library inputs,
results, mathematical methods, aggregation flow, numerical decisions, and
limitations. Shared validation helpers are described in
[input validation](docs/input_validation.md).

For development conventions, architecture, diagnostic reasons, documentation
standards, and focused checks, read the [library guide](AGENTS.md).

## pipeline (package root: `pipeline.py`)

- [PIPELINE](docs/pipeline.md)

## cluster

- [KMEANS](docs/kmeans.md)

## compose

- [COLUMN_TRANSFORMER](docs/column_transformer.md)
- [MAKE_COLUMN_SELECTOR](docs/make_column_selector.md)
- [PASSTHROUGH](docs/passthrough.md)

## decomposition

- [PCA](docs/pca.md)

## linear_model

- [COX_REGRESSION_CLASSICAL](docs/cox_regression_classical.md)
- [COX_REGRESSION_STACKED](docs/cox_regression_stacked.md)
- [LOGISTIC_REGRESSION](docs/logistic_regression.md)
- [OLS](docs/ols.md)

## mixed_effects

- [LMM](docs/lmm.md)
- [GLMM_BINARY](docs/glmm_binary.md)
- [GLMM_ORDINAL](docs/glmm_ordinal.md)

## model_selection

- [CROSS_VALIDATOR](docs/cross_validator.md)
- [KFOLD_SPLITTER](docs/kfold_splitter.md)
- [SCORERS](docs/scorers.md)

## naive_bayes

- [GAUSSIAN_NAIVE_BAYES](docs/gaussian_naive_bayes.md)
- [CATEGORICAL_NAIVE_BAYES](docs/categorical_naive_bayes.md)

## feature_engineering

- [ONE_HOT_ENCODER](docs/one_hot_encoder.md)
- [ORDINAL_ENCODER](docs/ordinal_encoder.md)
- [ROBUST_SCALER](docs/robust_scaler.md)
- [STANDARD_SCALER](docs/standard_scaler.md)
- [ASINH_TRANSFORMER](docs/asinh_transformer.md)
- [SQRT_TRANSFORMER](docs/sqrt_transformer.md)
- [LOG1P_TRANSFORMER](docs/log1p_transformer.md)
- [MINMAX_SCALER](docs/minmax_scaler.md)
- [MAXABS_SCALER](docs/maxabs_scaler.md)

## outliers

- [OUTLIER_REPORT](docs/outlier_report.md)

## statistics

- [CROSS_TABULATION](docs/cross_tabular_table.md)

- [CHI_SQUARED](docs/chi_squared.md)

- [FISHER_EXACT](docs/fisher_exact.md)

- [PERCENTILES_AND_QUARTILES](docs/quartiles.md)

- [DESCRIBE](docs/describe.md)

- [DESCRIPTIVE_STATISTICS](docs/descriptive_statistics.md)

- [PEARSON_CORRELATION](docs/pearson_correlation.md)

- [TTEST_INDEPENDENT](docs/ttest_independent.md)

- [TTEST_ONE_SAMPLE](docs/ttest_one_sample.md)

- [TTEST_PAIRED](docs/ttest_paired.md)

- [ANOVA_ONE_WAY](docs/anova_one_way.md)

- [ANOVA_TWO_WAY](docs/anova_two_way.md)

- [HISTOGRAM](docs/histogram.md)

- [BINNED_MANN_WHITNEY_U_TEST](docs/binned_mann_whitney_u_test.md)

- [STANDARDIZED_MEAN_DIFFERENCE](docs/standardized_mean_difference.md)

## sql

- `sql/sql.py` (`SQL`, `SQLResults`, fluent query builder; no dedicated doc page yet)

## utils & internal helpers

- `utils/agg_client.py` (`AggregationClient`), `utils/interfaces.py` (`Estimator`, `Transformer`, `Splitter`, `Scorer`), `utils/aggregators/numpy_aggregator.py` (`NumpyAggregator`), `statistics/primitive_statistics.py` (`PrimitiveStatistics`)
