## One-Hot Encoder (OneHotEncoder)

> **Storage and coding.** Categorical variables are stored as integer codes (binary `[0, 1]`, ordinal contiguous `0..K-1`, nominal positive integers; `dataset` and `visitid` included; subject identifiers are discrete integers) and reach algorithms natively as integers without text conversion (including derived nominal columns). See [Variable Types, Storage, and Coding](../../../../documentation/api-specification.md#cde-types-storage-and-coding).

Implementation: [feature_engineering/one_hot_encoder.py](../feature_engineering/one_hot_encoder.py).

> **Library building block.** `OneHotEncoder` is exported by `fedloom` and `fedloom.feature_engineering` for algorithm implementations; it is not exposed as an application preprocessing step. Binary and ordinal variables are never produced from nominal ones with it.

### Name

**One-Hot Encoder (OneHotEncoder)**

### Type

**Preprocessing** (feature encoding)

### Goal (Why we need it)

One-Hot Encoding transforms **categorical features** into **binary dummy variables** (one column per category, minus the first category as reference).
In a federated setting, we want the *same* encoding scheme as centralized one-hot encoding **without sharing raw data**, using only aggregated category discovery via union operation.

### When to use

In the regression, Cox and mixed-model algorithms only `nominal` covariates are one-hot encoded; `binary` and `ordinal` covariates are integer coded (see `exareme3/utils/covariate_encoding.py`).

Use One-Hot Encoder when:

- you have **categorical features** that need numeric encoding
- you want to use categorical features in linear models (OLS, Logistic Regression)
- categories are unordered (nominal data)
- you can accept the increase in dimensionality
- you want to avoid imposing ordinal relationships

### When NOT to use

Avoid / be careful when:

- categories are ordered/ordinal (use Ordinal Encoder instead)
- very high cardinality features (creates too many columns)
- categories are rare (creates sparse columns with little information)
- you need the intercept term (this implementation drops first category)
- tree-based models are used (they can handle categorical features directly)

______________________________________________________________________

### Inputs / Outputs

| Item | Description |
| -------------------- | ---------------------------------------------------------- |
| **data** | DataFrame with categorical and numerical features |
| **categorical_vars** | List of categorical variable names to encode |
| **numerical_vars** | Optional list of numerical variable names to pass through |
| **agg_client** | Federated aggregation client |

**Outputs**

- `dummy_categories`: dict mapping each categorical variable to its dummy categories (all except first)
- `transform(data)`: encoded design matrix as numpy array
- `get_feature_names_out()`: list of feature names in encoded output

### Key Differences from scikit-learn

| Aspect | scikit-learn OneHotEncoder | Fedloom implementation |
| -------------------- | ----------------------------- | ----------------------------- |
| Data access | Full centralized data | Data remains local per client |
| Category discovery | Local observation | Federated union aggregation |
| Drop strategy | Configurable (first/if_binary)| Always drops first |
| Sparse output | Supported | Dense only |
| Unknown categories | Error or ignore | Implicitly ignored (zero) |
| Performance | CPU/memory bound | Network + aggregation bound |

### Approximation vs Exactness

| Component | scikit-learn | Library |
| ------------------- | ------------ | ---------------- |
| Category discovery | Exact | Exact (via union)|
| Encoding | Exact | Exact |
| Dummy creation | Exact | Exact |
| Drop first category | Exact | Exact |

______________________________________________________________________
