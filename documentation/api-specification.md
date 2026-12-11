# Exaflow API Specification

This document describes the Exaflow API contract used by clients that discover
available analyses, render request forms, validate user input, and execute an
analysis.

## Table of Contents

- [1) API Flow](#1-api-flow)
- [2) Endpoints](#2-endpoints)
- [3) Algorithm Specification DTOs](#3-algorithm-specification-dtos)
- [4) Metadata Endpoints Used By The UI](#4-metadata-endpoints-used-by-the-ui)
- [5) Analysis Request DTOs](#5-analysis-request-dtos)
- [6) Building A Valid Analysis Request](#6-building-a-valid-analysis-request)
- [7) Error And Status Mapping](#7-error-and-status-mapping)
- [8) Source Of Truth](#8-source-of-truth)

______________________________________________________________________

Dataset roles are request-defined: `datasets` and `validation_datasets` use the
same available dataset catalog for the selected data model and must not overlap.
Different datasets may be held by the same worker or by several workers. An
algorithm must support a validation flow to accept validation datasets; its
existing requiredness rules still apply. These interfaces target fresh deployments without compatibility aliases.

## 1) API Flow

The intended client flow is:

1. Call `GET /specifications/inputdata`, `GET /specifications/preprocessing`,
   and `GET /specifications/algorithms` to discover the DTO specifications used
   to build an analysis request.
1. Call metadata endpoints to populate data model, dataset, variable, CDE, and filter controls.
1. Build an `AnalysisRequestDTO` from the selected `AlgorithmSpecificationDTO`.
1. Run client-side checks that mirror the server validator.
1. Submit `POST /analysis`.
1. Display either the analysis result or the server validation/error message.

The most important rule: the `/specifications/*` endpoints are the runtime
source of truth for common inputdata fields, preprocessing steps, algorithm
availability, and per-algorithm form shape. Do not hardcode request
requirements that are already expressed by the specification DTOs.

______________________________________________________________________

## 2) Endpoints

| Endpoint | Purpose | Main UI Use |
| --- | --- | --- |
| `GET /specifications/inputdata` | Returns common source inputdata specifications. | Build the shared data model, dataset, filter, and source variable controls. |
| `GET /specifications/preprocessing` | Returns enabled preprocessing step specifications. | Build ordered preprocessing forms. |
| `GET /specifications/algorithms` | Returns enabled algorithm specifications. | Build algorithm catalog and dynamic algorithm forms. |
| `POST /analysis` | Executes an analysis request. | Submit the validated request payload. |
| `GET /datasets` | Returns available datasets grouped by data model. | Populate data model and dataset selectors. |
| `GET /datasets_locations` | Returns dataset-to-worker mapping per data model. | Optional diagnostics or data location display. |
| `GET /datasets_variables` | Returns available variables per dataset and data model. | Inform variable availability in the UI. |
| `GET /cdes_metadata` | Returns CDE metadata per data model. | Validate variables, types, filters, and enum-derived parameters. |
| `GET /data_models_attributes` | Returns data model metadata/attributes. | Display data-model-level metadata. |

______________________________________________________________________

## 3) Algorithm Specification DTOs

`GET /specifications/algorithms` returns `AlgorithmSpecificationsDTO`, a root
JSON array of enabled `AlgorithmSpecificationDTO` objects.

Example:

```json
[
  {
    "name": "linear_regression",
    "desc": "Short description.",
    "documentation": "Longer explanation.",
    "label": "Linear Regression",
    "y": {},
    "x": {},
    "requires_validation_datasets": false,
    "parameters": {},
    "required_preprocessing": [],
    "type": "exareme3"
  }
]
```

### `AlgorithmSpecificationsDTO`

| Field | Type | Meaning | Validation / UI Notes |
| --- | --- | --- | --- |
| root | `AlgorithmSpecificationDTO[]` | The enabled algorithms available in the current deployment. | Treat this list as authoritative; deployments may expose different algorithms. |

### `AlgorithmSpecificationDTO`

| Field | Type | Meaning | Validation / UI Notes |
| --- | --- | --- | --- |
| `name` | `string` | Stable algorithm id. | Send this exact value in `AnalysisRequestDTO.algorithm.name`. |
| `desc` | `string` | Short algorithm description. | Use in compact UI surfaces such as algorithm lists. |
| `documentation` | `string` | Longer algorithm documentation. | Use in details/help views. |
| `label` | `string` | Human-readable algorithm name. | Use as display label. |
| `y` | `AlgorithmInputDataSpecificationDTO` | Algorithm-defined primary variable slot. | Usually dependent, outcome, or primary variables. Match CDEs on `types` only. |
| `x` | `AlgorithmInputDataSpecificationDTO \| null` | Optional algorithm-defined secondary variable slot. | Usually independent, covariate, or input variables. If absent, do not render/send `algorithm.x`. |
| `requires_validation_datasets` | `boolean` | Whether `inputdata.validation_datasets` is required. | If false, validation datasets are rejected. |
| `parameters` | `object \| null` | Map of parameter name to `ParameterSpecificationDTO`. | Request parameter keys outside this map are rejected. |
| `required_preprocessing` | `string[]` | Preprocessing step ids that must be included in execution requests. | The server rejects requests that omit any listed step. |
| `type` | `string` | Algorithm backend type, for example `exareme3`. | Informational for clients; execution still uses `POST /analysis`. |

During request validation, the server uses this DTO to decide which variables
are required, which CDEs are valid for each variable slot, which parameters are
accepted, which preprocessing steps are accepted, and how parameter values are
validated. Preprocessing specifications are exposed separately by
`GET /specifications/preprocessing`.

### `AnalysisInputDataSpecificationDTO`

| Field | Type | Meaning | Validation / UI Notes |
| --- | --- | --- | --- |
| `data_model` | `InputDataSpecificationDTO` | Specification for request field `inputdata.data_model`. | Engine-provided and required. |
| `datasets` | `InputDataSpecificationDTO` | Specification for request field `inputdata.datasets`. | Engine-provided and required. |
| `filters` | `InputDataSpecificationDTO` | Specification for request field `inputdata.filters`. | Optional query-builder filter JSON. |
| `variables` | `InputDataSpecificationDTO` | Specification for request field `inputdata.variables`. | Source columns available to preprocessing and algorithms. |
| `validation_datasets` | `InputDataSpecificationDTO \| null` | Validation dataset slot. | Required only when the selected algorithm has `requires_validation_datasets=true`. |

### `AlgorithmInputDataSpecificationDTO`

Variable slot on `GET /specifications/algorithms` (`y` and `x`). `types` carries the accepted CDE types (`CDEType` values) directly.

Example:

```json
{
  "label": "Variable",
  "desc": "Variable used by the algorithm.",
  "required": true,
  "types": ["continuous", "discrete"],
  "min_count": 1,
  "max_count": 1
}
```

| Field | Type | Meaning | Validation / UI Notes |
| --- | --- | --- | --- |
| `label` | `string` | UI label for the input slot. | Use in form labels and validation messages. |
| `desc` | `string` | Short input description. | Use as helper text. |
| `types` | `string[]` | Allowed CDE types. | Slots match CDEs one-to-one against CDE `type` values (`continuous`, `discrete`, `nominal`, `ordinal`, `binary`): numerical slots list `["continuous", "discrete"]`, `nominal` accepts only `nominal` CDEs, `ordinal` accepts only `ordinal` CDEs, and `binary` accepts only `binary` CDEs. A slot that accepts several categorical kinds lists each of them, e.g. `["nominal", "ordinal", "binary"]`. A nominal CDE is never accepted by an `ordinal`-only or `binary`-only slot, even with two levels. Categorical CDEs without enumerations are rejected. See [Data Types, Storage and Variable Coding](data-types-and-coding.md). |
| `required` | `boolean` | Whether the slot is required when `min_count` is not set. | Effective minimum is `min_count` if present, otherwise `1` when required and `0` when optional. |
| `min_count` | `integer \| null` | Minimum number of selected values. | Must be non-negative. |
| `max_count` | `integer \| null` | Maximum number of selected values. | `null` means no explicit maximum; when set, must be non-negative and not less than `min_count`. |

### `InputDataSpecificationDTO`

Engine request fields on `GET /specifications/inputdata` (`data_model`, `datasets`, `filters`, `variables`, `validation_datasets`). These are not CDE slots, so `types` lists engine request value types (`InputDataType`) rather than CDE types.

| Field | Type | Meaning | Validation / UI Notes |
| --- | --- | --- | --- |
| `label` | `string` | UI label for the request field. | Use in form labels and validation messages. |
| `desc` | `string` | Short field description. | Use as helper text. |
| `types` | `string[]` | Allowed request value types. | `text` for data model, dataset, and variable names. `jsonObject` for filters. |
| `required` | `boolean` | Whether the field is required when `min_count` is not set. | Effective minimum is `min_count` if present, otherwise `1` when required and `0` when optional. |
| `min_count` | `integer \| null` | Minimum number of selected values. | Must be non-negative. |
| `max_count` | `integer \| null` | Maximum number of selected values. | `null` means no explicit maximum. |

### `ParameterSpecificationDTO`

Algorithm parameters and preprocessing parameters use the same specification.

Example:

```json
{
  "label": "Parameter label",
  "desc": "What the parameter controls.",
  "types": ["text"],
  "required": true,
  "multiple": false,
  "default": null,
  "enums": null,
  "dict_keys_enums": null,
  "dict_values_type": null,
  "dict_values_enums": null,
  "min": null,
  "max": null,
  "variable_types": null
}
```

| Field | Type | Meaning | Validation / UI Notes |
| --- | --- | --- | --- |
| `label` | `string` | UI label and server error reference. | Use in form controls and error messages. |
| `desc` | `string` | Short parameter description. | Use as helper text. |
| `types` | `string[]` | Allowed request value types. | Supported values are `text`, `int`, `real`, `boolean`, and `dict`. |
| `required` | `boolean` | Whether the parameter must be submitted. | Required values cannot be `null`, blank strings, empty lists, or empty objects. |
| `multiple` | `boolean` | Whether the submitted value must be a list. | If true, validate every list item. If false, submit one scalar/object value. |
| `default` | any | Optional default value. | Use to initialize the UI control. |
| `enums` | `ParameterEnumSpecificationDTO \| null` | Allowed values for non-dict parameters. | Do not use for dict parameters. |
| `dict_keys_enums` | `ParameterEnumSpecificationDTO \| null` | Allowed keys for dict parameters. | Valid only when `types` contains `dict`. |
| `dict_values_type` | `string \| null` | Required type for every dict value. | Valid only when `types` contains `dict`; supported values include `text`, `int`, `real`, `boolean`, and `filter`. |
| `dict_values_enums` | `ParameterEnumSpecificationDTO \| null` | Allowed values for every dict value. | Valid only when `types` contains `dict`. |
| `min` | `number \| null` | Numeric lower bound. | Apply to numeric parameter values. |
| `max` | `number \| null` | Numeric upper bound. | Apply to numeric parameter values. |
| `variable_types` | `string[] \| null` | CDE types the variable selected by this parameter must have. | Only set on parameters whose `enums.type` is `input_var_names` (e.g. Cox `event_var` requires `["binary"]`). Offer only variables whose CDE `type` matches exactly; the server rejects any other type. |

Spec-load validation:

- `dict` cannot be combined with other `types`.
- `dict_keys_enums`, `dict_values_type`, and `dict_values_enums` are valid only for `dict` parameters.
- `enums` is not valid for `dict` parameters.
- `input_var_names` enum specs require `types` to be exactly `["text"]`.
- `input_var_CDE_enums` must use one source (`x` or `y`), cannot use `multiple=true`, and requires the referenced input slot to have `max_count=1`.
- `fixed_var_CDE_enums` must use exactly one fixed CDE source.

### `ParameterEnumSpecificationDTO`

| Field | Type | Meaning | Validation / UI Notes |
| --- | --- | --- | --- |
| `type` | `string` | Enum source strategy. | Determines how `source` is interpreted. |
| `source` | `array` | Source values for the enum strategy. | Values are interpreted according to `type`. |

Enum types:

- `list`: `source` is the literal list of allowed values.
- `input_var_names`: `source` contains `x`, `y`, or both; allowed values are selected variable names from `algorithm.x` and `algorithm.y`.
- `input_var_CDE_enums`: `source` contains one value, `x` or `y`; allowed values come from the CDE enumerations of the single selected variable in that slot.
- `fixed_var_CDE_enums`: `source` contains one fixed CDE name; allowed values come from that CDE's enumerations.

### `PreprocessingStepSpecificationDTO`

| Field | Type | Meaning | Validation / UI Notes |
| --- | --- | --- | --- |
| `name` | `string` | Stable preprocessing step id. | Use as the request preprocessing step `name`. |
| `desc` | `string` | Short preprocessing description. | Use in compact UI. |
| `documentation` | `string` | Longer preprocessing explanation. | Use in details/help views. |
| `label` | `string` | Human-readable preprocessing name. | Use as display label. |
| `parameters` | `object \| null` | Map of step parameter name to `ParameterSpecificationDTO`. | Validate like algorithm parameters. |
| `outputs` | `PreprocessingOutputsSpecificationDTO \| null` | Ordered definitions of new columns. | Names come from the parameter referenced by `new_column_names_param`. |

### `PreprocessingOutputsSpecificationDTO`

| Field | Type | Meaning |
| --- | --- | --- |
| `new_column_names_param` | `string` | Name of a required text-list parameter containing new column names. |
| `columns` | `array` | Nonempty ordered list of column specifications. |

Each column declares the CDE `type` of the generated column: `continuous`,
`discrete`, `nominal`, `ordinal`, or `binary`. Categorical outputs (`nominal`,
`ordinal`, `binary`) require `enumerations`; numerical outputs (`continuous`,
`discrete`) serialize `enumerations: null`. A missing or null `column_count_param` describes one output
column. When non-null, `column_count_param` references a required request
parameter. For a single-valued integer parameter, the definition repeats by its
supplied positive value. For a parameter declared with `multiple: true`, it
repeats by the length of the supplied nonempty list. The declared parameter
specification determines which rule applies; scalar integers and lists are not
interchangeable. The integer parameter may declare `min` to guide clients, but
`min` is not required by this contract. Missing values never fall back to defaults.

For example, `column_count_param: "source_variables"` with
`source_variables: ["crp", "subjectage"]` requires two output names. No separate
numeric count is required from the caller. This extends the meaning of the
existing field without adding DTO fields; clients resolving output counts must
also handle references to list parameters. Existing integer references retain
their behavior.

Fixed and dynamic definitions can appear together, including multiple dynamic
blocks. Expand definitions in declaration order, then consume names from the
parameter referenced by `new_column_names_param` in the same order. Supply
exactly the sum of all resolved counts as nonblank, unique names; names cannot
collide with existing or earlier generated columns. There is no literal
`column_count` field and no automatic backend naming. Unset optional output and
enumeration-source fields are serialized as `null`, consistent with other
optional specification fields. For example, a fixed numerical column is returned
as `{"type": "continuous", "column_count_param": null, "enumerations": null}`. Examples below may omit unused optional fields for
brevity; clients must accept their null representation. Removing null filtering
changes the JSON shape but does not change validation or output resolution.

Repeated nominal definitions share their declared enumeration rule, with an
independent metadata dictionary for each generated column. Separate definitions
can provide different enumeration rules.

Enumeration configuration is declarative and can be resolved by clients before
running the transformation:

| Field | Meaning |
| --- | --- |
| `source_parameter_name` | Request parameter supplying category keys or a category count. |
| `source_type` | `dict_keys` or `prefixed_range`. |
| `additional_value_parameter_name` | Optional extra category parameter, supported only by `dict_keys`. |
| `prefix_parameter_name` | Required text prefix parameter for `prefixed_range`; not supported by `dict_keys`. |

`dict_keys` reads all keys from a required nonempty dictionary parameter. Include
a supplied non-null additional value once; category labels equal their values.
Category values must be nonblank strings, including string encodings of integer
categories. `prefixed_range` reads a positive integer count and produces
`prefix + "1"` through `prefix + str(count)`. Both source rules operate on request
parameters, without inspecting observed data. There is no nested-path mechanism.

For example, the output-related portion of a projection specification with one
fixed numerical column followed by a dynamic block is:

```json
{
  "parameters": {
    "n_components": {
      "label": "Number of components",
      "desc": "Number of principal component columns to create.",
      "types": ["int"],
      "required": true,
      "multiple": false,
      "min": 1
    },
    "new_column_names": {
      "label": "New column names",
      "desc": "Names assigned to the generated columns in output order.",
      "types": ["text"],
      "required": true,
      "multiple": true
    }
  },
  "outputs": {
    "new_column_names_param": "new_column_names",
    "columns": [
      {"type": "continuous"},
      {
        "column_count_param": "n_components",
        "type": "continuous"
      }
    ]
  }
}
```

For request values `n_components: 2` and
`new_column_names: ["score", "pca_1", "pca_2"]`, the first definition describes
`score`; the second describes both component columns. Two fixed numerical
outputs remain two separate definitions without `column_count_param`.

This illustrates the output contract; it does not add a PCA preprocessing step.
An actual PCA step must also validate its available-component limit. Clients may
suggest `pca_1` through `pca_k`, but the request must supply names explicitly.
Public request validation requires integer counts. Worker protobuf transport
represents numbers as doubles, so resolution also accepts exact integer-valued
floats there. Fractional, nonfinite, boolean, missing, and nonpositive counts
remain invalid. No legacy payload conversion or version fields are introduced.

Clients must understand `column_count_param` before exposing a dynamic step.
Existing fixed definitions retain their semantics. To roll back this capability,
withdraw dynamic definitions together with their resolver and client support.

A rule-based nominal column declares:

```json
{
  "type": "nominal",
  "enumerations": {
    "source_parameter_name": "rules",
    "source_type": "dict_keys",
    "additional_value_parameter_name": "default_enumeration"
  }
}
```

Compatibility: `outputs` replaces `output`; `new_column_names` replaces the
creators' scalar `code` parameter. Update clients together with the service.
Legacy specification fields and creator parameters are not supported. Roll back
service and consumer changes together if reverting this contract.

Preprocessing behavior:

- Request step names must exist in the enabled preprocessing specifications.
- Step names listed in `required_preprocessing` must be present in request
  `preprocessing`; the server does not inject required steps automatically.
- Step parameters are validated with the same rules as algorithm parameters.
- Each step then runs implementation-specific `validate_params`.
- Steps may transform selected `x`/`y` variable names and metadata before final algorithm validation.
- Steps with `output.type = new_categorical_column` expose a derived nominal
  text CDE for later preprocessing steps and final algorithm input validation.

______________________________________________________________________

## 4) Metadata Endpoints Used By The UI

| Endpoint | Data Used By UI |
| --- | --- |
| `GET /datasets` | Map keyed by data model; use the selected `inputdata.data_model` key to get valid dataset labels (such as `"EDSD_0"`; each is the label of a `dataset` enumeration in `GET /cdes_metadata`). |
| `GET /datasets_variables` | Map keyed by data model and dataset; use it to inspect variable availability. |
| `GET /cdes_metadata` | Map keyed by data model; use the selected `inputdata.data_model` key to get CDE `type`, enumerations, and `min`/`max`. |
| `GET /data_models_attributes` | Data-model-level display metadata. |
| `GET /datasets_locations` | Optional dataset location/diagnostic information. |

`GET /datasets` and `GET /cdes_metadata` do not accept a path parameter. Call
the endpoint once, then index the returned map by the selected
`inputdata.data_model`.

`GET /cdes_metadata` is the key endpoint for avoiding validator errors on
variable selections and filter values, because request validation checks CDE
existence, CDE `type` compatibility, and enum-derived parameter values against
metadata.

Each CDE is returned as `{"code", "label", "type", "enumerations", "min", "max"}`.
`type` is one of `continuous`, `discrete` (numerical, may carry `min`/`max`,
`enumerations` is `null`), `nominal`, `ordinal`, or `binary` (categorical,
`enumerations` is an ordered array of `{"code": <integer>, "label": <string>}`
objects; `binary` declares `[0, 1]`, `ordinal` declares contiguous `1..K`).
There is no `sql_type` or `is_categorical` field. Derived nominal columns created
by preprocessing (`categorical_column_creator`, `kmeans_cluster_creator`) keep
string category codes.

______________________________________________________________________

## 5) Analysis Request DTOs

`POST /analysis` accepts an `AnalysisRequestDTO`.

Example:

```json
{
  "request_id": "optional-string",
  "inputdata": {
    "data_model": "dementia:0.1",
    "datasets": ["PPMI_0"],
    "validation_datasets": ["PPMI_TEST"],
    "filters": {},
    "variables": ["age", "sex", "outcome"]
  },
  "preprocessing": [
    {
      "name": "categorical_column_creator",
      "parameters": {
        "new_column_names": ["risk_group"],
        "strategy": "filter_rules",
        "rules": {
          "high": {
            "condition": "AND",
            "rules": []
          }
        },
        "default_enumeration": "low"
      }
    }
  ],
  "algorithm": {
    "name": "linear_regression",
    "x": ["risk_group", "sex"],
    "y": ["outcome"],
    "parameters": {
      "parameter_name": "value"
    }
  }
}
```

### `AnalysisRequestDTO`

| Field | Type | Meaning | Validation / UI Notes |
| --- | --- | --- | --- |
| `request_id` | `string \| null` | Optional client request id. | Supplied strings must match `^[A-Za-z0-9_-]{1,128}$`. If omitted or null, the server generates one. |
| `inputdata` | `AnalysisInputDataDTO` | Data model, datasets, filter, and source variables loaded before preprocessing. | Required. |
| `preprocessing` | `AnalysisPreprocessingStepDTO[] \| null` | Ordered preprocessing step configuration. | Step names must exist in enabled preprocessing specs, and required preprocessing steps must be included. |
| `algorithm` | `AnalysisAlgorithmDTO` | Selected algorithm name, final algorithm `x`, `y`, and parameter values. | Required. |

**Request ID compatibility:** caller-provided IDs are restricted to 1–128 ASCII
letters, digits, underscores, or hyphens. Empty strings, whitespace, other
punctuation, Unicode, and control characters return HTTP `422` before analysis
orchestration. Accepted IDs are preserved exactly; they are not trimmed or
rewritten. Clients previously using IDs outside this format must update them.

### `AnalysisInputDataDTO`

| Field | Type | Meaning | Validation / UI Notes |
| --- | --- | --- | --- |
| `data_model` | `string` | Data model code. | Required; must exist in worker landscape metadata. |
| `datasets` | `string[]` | Training dataset labels (for example `"EDSD_0"`). | Required; every value must exist for `data_model`. |
| `validation_datasets` | `string[] \| null` | Validation dataset labels. | Required only when the algorithm spec has `requires_validation_datasets=true`; forbidden otherwise. |
| `filters` | `object \| null` | Query-builder filter JSON. | Optional; must use valid CDE ids, operators, conditions, and value types. Categorical CDEs (nominal, ordinal, binary) and `dataset` are integer columns, so rule values are integers (for example `1`), not level names. |
| `variables` | `string[]` | Source variables available before preprocessing. | Include all raw variables used by filters, preprocessing parameters, and algorithm inputs that are not created by preprocessing. |

### `AnalysisPreprocessingStepDTO`

| Field | Type | Meaning | Validation / UI Notes |
| --- | --- | --- | --- |
| `name` | `string` | Preprocessing step id. | Must exist in enabled preprocessing specs. |
| `parameters` | `object` | Step parameter values. | Validated against the selected step's parameter specs. |

### `AnalysisAlgorithmDTO`

| Field | Type | Meaning | Validation / UI Notes |
| --- | --- | --- | --- |
| `name` | `string` | Selected algorithm id. | Must match an enabled algorithm specification. |
| `x` | `string[] \| null` | Secondary/independent variables. | May include variables created by earlier preprocessing steps. |
| `y` | `string[] \| null` | Primary/dependent variables. | May include variables created by earlier preprocessing steps. |
| `parameters` | `object \| null` | Algorithm parameter values. | Keys must exist in selected algorithm `parameters` spec. |

______________________________________________________________________

## 6) Building A Valid Analysis Request

Build the request in this order:

1. Select an algorithm from `GET /specifications/algorithms`.
1. Select `inputdata.data_model` from metadata/data endpoints.
1. Select `inputdata.datasets` from the `GET /datasets` response at the selected `data_model` key.
1. Render `algorithm.x`, `algorithm.y`, and `algorithm.parameters` from the selected algorithm specification.
1. Render ordered preprocessing from `GET /specifications/preprocessing`.
1. Use the `GET /cdes_metadata` response at the selected `data_model` key to validate variable types, types, filters, and enum-derived options.
1. Submit `POST /analysis` with `algorithm.name` set to `AlgorithmSpecificationDTO.name`.

Inputdata checks:

- Submit `algorithm.x` and `algorithm.y` as lists, never scalars.
- Submit raw source columns under `inputdata.variables`.
- Enforce each slot's `min_count` and `max_count`.
- Reject duplicates inside `algorithm.x` or inside `algorithm.y`.
- Reject variables that appear in both `algorithm.x` and `algorithm.y`.
- Only allow CDEs present in the `GET /cdes_metadata` response for the selected `data_model`.
- Match the CDE `type` (`continuous`, `discrete`, `nominal`, `ordinal`, `binary`) directly against the slot `types`; nothing is converted between categorical types. Storage type is not a slot constraint.
- When a parameter has `variable_types`, the variable it selects must match one of them exactly.
- Do not offer categorical CDEs without enumerations; the validator rejects them.
- Include `validation_datasets` only when the selected algorithm has `requires_validation_datasets=true`.
- Require `validation_datasets` when the selected algorithm has `requires_validation_datasets=true`.

Parameter checks:

- Do not submit parameter names missing from the selected spec.
- Include every required parameter.
- Reject `null`, blank strings, empty lists, and empty objects for required/provided parameters.
- For `multiple=true`, submit a list and validate each item.
- For `multiple=false`, submit one scalar/object value.
- Enforce `types`, `min`, `max`, `enums`, and dict key/value constraints.
- For `boolean`, submit actual JSON booleans, including `false`.

Preprocessing checks:

- Only allow step names from `AlgorithmSpecificationDTO.preprocessing`.
- Validate each step's parameters using `ParameterSpecificationDTO`.
- Submit steps in the order they should run. The server does not reorder
  preprocessing steps.
- Expect preprocessing to possibly transform effective `x`, `y`, and metadata before algorithm validation.

### Filter Contract

`inputdata.filters` is optional. When present, it must be a dictionary in
query-builder style.

Group node:

```json
{
  "condition": "AND",
  "rules": [
    {
      "id": "age",
      "operator": "greater_or_equal",
      "type": "integer",
      "value": 18
    }
  ]
}
```

Rule node:

```json
{
  "id": "gender",
  "operator": "equal",
  "type": "string",
  "value": "F"
}
```

Validator requirements:

- Top-level value must be a dictionary.
- Group `condition` must be `AND` or `OR`.
- Rule `id` must be a CDE in the selected `data_model`.
- Rule `operator` must be one of: `equal`, `not_equal`, `less`, `greater`, `less_or_equal`, `greater_or_equal`, `between`, `not_between`, `is_null`, `is_not_null`, `in`, `not_in`.
- `value` may be `null`, a scalar `int`/`float`/`str`, or a list of those scalars.
- Non-null values must be convertible to the selected CDE's type.

______________________________________________________________________

## 7) Error And Status Mapping

The API returns the following error statuses:

| Status | Meaning | Client Handling |
| --- | --- | --- |
| `400` | Invalid request or filter format error. | Treat as client payload/schema issue. |
| `413` | Request body larger than 16 MiB, or gRPC message exceeded the configured size limit. | Reduce variables, factor levels, or result size and retry. |
| `422` | Request body is not JSON or does not match the request schema. | Treat as client payload/schema issue. |
| `503` | The controller is already running its maximum number of concurrent analyses. | Retry later. The limit is `max_concurrent_experiments`. |
| `460` | Semantic user-input validation error. | Show the server message near the relevant form field when possible. |
| `461` | Insufficient data for algorithm execution. | Explain that the chosen datasets/filters/variables do not leave enough usable data. |
| `462` | The accepted analysis could not produce a valid result, for example because it did not converge. | Show the server explanation without treating the input as incorrect. |
| `500` | Internal analysis execution failure. | Show a generic failure message; algorithm diagnostics are not user-input guidance. |
| `512` | Worker unresponsive during execution. | Treat as execution infrastructure failure. |
| `513` | Worker task timeout during execution. | Treat as execution timeout. |

Error responses are `text/plain`. Clients should expose the response body
message as the primary diagnostic text. Successful responses that carry data
are `application/json`.

______________________________________________________________________

## 8) Source Of Truth

- DTOs:
  - `exaflow/controller/services/api/analysis_request_dtos.py`
- Semantic validation:
  - `exaflow/controller/services/api/analysis_request_validator.py`
- Algorithm spec DTO shape:
  - `exaflow/controller/services/api/algorithm_spec_dtos.py`
- Route surface:
  - `exaflow/controller/http/endpoints.py`
- Error mapping:
  - `exaflow/controller/http/error_handlers.py`
- Algorithm/preprocessing names:
  - `exaflow/algorithms/specifications.py`

## Optional RabbitMQ transport

`POST /analysis` keeps its current body, response, and error behavior. An optional
RabbitMQ consumer accepts the same analysis JSON and publishes a correlated
success/failure envelope; see [RabbitMQ analysis submission](rabbitmq-analysis.md).

`GET /healthcheck/rabbitmq` reports `enabled`, `connected`, `consuming`,
`active_jobs`, and `last_error` (a safe error type or null). Its status is 503 when
enabled but unavailable, otherwise 200. It does not change `/livez` or worker
health checks. The aggregate HTTP/AMQP analysis limit is shared; only analysis
submissions acquire a slot.
