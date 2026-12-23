# XGBoost

Binary logistic classification uses boosted trees trained across sites. A site
can train and evaluate when it holds separate datasets for each role.

## Inputs

Select one or more numeric or categorical predictors, one outcome declared as
`binary` and the integer code of the positive category
(`positive_class`). Supply disjoint dataset labels in `datasets` and
`validation_datasets`. The only supported preprocessing step is the optional
`missing_values_handler`. It supports drop, constant, mean, median and most
frequent. Each site handles training and validation rows separately after
filtering. Learned replacements for validation use that site's validation
observations, so evaluation reflects batch imputation. Dropping rows or using
fixed replacements avoids learning from validation data. Each role must meet
its privacy minimum after preprocessing. Remaining missing values, unknown codes
and non-finite predictors fail the analysis.

## Method and aggregated quantities

Each site one-hot encodes categories in the declared order and maps the positive
outcome to one. Starting at probability 0.5, each training site fits
`local_rounds` trees (default 1) per round to the same current ensemble.
CPU histogram training uses 32 bins, a learning rate from 0.00001 to 1 inclusive
(default 0.1), maximum depth 1–6 (default 6), nonnegative seed (default 0) and minimum child
weight equal to one quarter of the site row threshold. Both round counts
must be positive. The default `num_rounds` is 5.

### Federated flow

```text
Check each selected site's role counts and schema.
For each round, append local trees in site ID order with equal weight.
Score the final ensemble locally on validation datasets.
Pool validation log loss weighted by each site's evaluation count.
```

Only model updates, metadata and aggregate metrics cross sites. Labels, rows
and predictions stay local. Model sharing still requires privacy review.

## Outputs and validation

The result contains `n_train`, `n_evaluation`, `rounds_completed`, `log_loss`
and `evaluation_by_worker`. Each entry contains `worker_id`, `n_evaluation`,
`log_loss` and ROC `auc`. For single-class validation, AUC is null and
`auc_unavailable_reason` is `single_class`. Its loss still contributes to the
pooled mean. Probabilities are clipped to [1e-15, 1 − 1e-15].

The [reference case](../../tests/prod_env_tests/expected/xgboost_expected.json)
uses `EDSD_1` and `EDSD_2` for training, `EDSD_3` and `EDSD_4` for validation,
and `positive_class: 1` for the Female level of `gender`. A separate
prediction-margin computation checks the five-round bagged model. Sites
contribute equal numbers of trees regardless of row count. Results can differ
from pooled XGBoost. There is no combined AUC.
