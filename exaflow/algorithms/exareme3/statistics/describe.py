from typing import Dict
from typing import List
from typing import Optional
from typing import Union

import pandas as pd
from pydantic import BaseModel
from pydantic import field_validator

from exaflow.algorithms import specifications as specs
from exaflow.algorithms.exareme3.utils.algorithm import Algorithm
from exaflow.algorithms.exareme3.utils.registry import exareme3_udf
from exaflow.algorithms.fedloom.statistics.descriptive_stats import (
    DescriptiveStatistics,
)
from exaflow.column_names import DATASET_COL
from exaflow.datatypes import CATEGORICAL_STAT_TYPES
from exaflow.datatypes import StatType

DATASET_VAR_NAME = DATASET_COL


class NumericalDescriptiveStats(BaseModel):
    num_dtps: int
    num_na: int
    num_total: int
    mean: Optional[float] = None
    std: Optional[float] = None
    min: Optional[float] = None
    q1: Optional[float] = None
    q2: Optional[float] = None
    q3: Optional[float] = None
    max: Optional[float] = None
    # Federated median across all datasets, set only on the global summary.
    # Per-dataset medians live in ``q2`` (exact, computed locally).
    median: Optional[float] = None


class NominalDescriptiveStats(BaseModel):
    num_dtps: int
    num_na: int
    num_total: int
    counts: Dict[str, int]

    @field_validator("counts", mode="before")
    @classmethod
    def _stringify_count_keys(cls, counts: Dict) -> Dict[str, int]:
        # Level codes are native integers; JSON object keys are text.
        return {str(code): count for code, count in counts.items()}


class Variable(BaseModel):
    variable: str
    # Per-dataset rows carry native integer dataset codes; the global summary
    # row carries a non-code text sentinel ("all datasets").
    dataset: Union[int, str]
    data: Union[NominalDescriptiveStats, NumericalDescriptiveStats, None]

    @classmethod
    def from_record(cls, rec):
        data = rec["data"]
        if data is None:
            return cls(**rec)
        if "counts" in data:
            rec["data"] = NominalDescriptiveStats(**data)
        else:
            rec["data"] = NumericalDescriptiveStats(**data)
        return cls(**rec)


class Result(BaseModel):
    featurewise: List[Variable]


class Describe(Algorithm):
    @classmethod
    def get_specification(cls) -> specs.AlgorithmSpecification:
        return specs.AlgorithmSpecification(
            name="describe",
            desc="Summary statistics for numerical and categorical variables.",
            documentation=(
                "Computes descriptive summaries for selected numerical and "
                "nominal variables. Results are reported feature-wise for each "
                "dataset and as a global summary across all datasets.\n\n"
                "For numerical variables, per-dataset summaries include the "
                "number of non-missing values, number of missing values, total "
                "number of rows, mean, standard deviation, minimum, first "
                "quartile, median, third quartile, and maximum. Global "
                "numerical summaries include non-missing values, missing "
                "values, total rows, mean, standard deviation, minimum, "
                "maximum, and federated quartiles (q1, q2/median, q3) "
                "estimated across all datasets.\n\n"
                "For nominal variables, summaries include non-missing values, "
                "missing values, total rows, and counts per category. Category "
                "counts are aggregated across datasets for the global summary.\n\n"
                "Missing values are handled independently per variable. "
                "Dataset-level results that do not satisfy the minimum "
                "row-count privacy threshold are returned without summary "
                "data. Global summaries are computed from aggregated "
                "sufficient statistics and category counts without sharing "
                "raw data."
            ),
            label="Descriptive Statistics",
            enabled=True,
            y=specs.InputDataSpecification(
                label="Variables",
                desc="Variables to summarize.",
                types=[
                    specs.StatType.CONTINUOUS,
                    specs.StatType.DISCRETE,
                    specs.StatType.NOMINAL,
                    specs.StatType.ORDINAL,
                    specs.StatType.BINARY,
                ],
                required=True,
            ),
            x=specs.InputDataSpecification(
                label="Additional variables",
                desc="Optional additional variables to summarize.",
                types=[
                    specs.StatType.CONTINUOUS,
                    specs.StatType.DISCRETE,
                    specs.StatType.NOMINAL,
                    specs.StatType.ORDINAL,
                    specs.StatType.BINARY,
                ],
                required=False,
            ),
            type=specs.AlgorithmType.EXAREME3,
            components=[specs.ComponentType.AGGREGATION_SERVER],
        )

    @property
    def add_dataset_variable(self) -> bool:
        return True

    def run(self):
        x_vars = self.x or []
        y_vars = self.y or []
        variable_names = [v for v in (x_vars + y_vars) if v != DATASET_VAR_NAME]
        numerical_vars = [
            var
            for var in variable_names
            if self.metadata[var]["type"] not in CATEGORICAL_STAT_TYPES
        ]
        nominal_vars = [
            var
            for var in variable_names
            if self.metadata[var]["type"] in CATEGORICAL_STAT_TYPES
        ]
        nominal_levels = {}
        for var in nominal_vars:
            enums = self.metadata[var].get("enumerations") or {}
            nominal_levels[var] = [code for code in enums.keys()]

        integer_vars = [
            var
            for var in numerical_vars
            if self.metadata.get(var, {}).get("type") == StatType.DISCRETE
        ]

        local_results = self.run_local_udf(
            func=local_step,
            kw_args={
                "variable_names": variable_names,
                "numerical_vars": numerical_vars,
                "nominal_vars": nominal_vars,
                "nominal_levels": nominal_levels,
                "integer_vars": integer_vars,
            },
        )

        recs = [rec for worker_res in local_results for rec in worker_res["recs"]]

        recs = _ordered_dataset_records(
            records=recs,
            variables=variable_names,
            datasets=self.inputdata.datasets,
        )
        recs += local_results[0]["global_recs"]

        return Result(featurewise=[Variable.from_record(rec) for rec in recs])


@exareme3_udf(with_aggregation_server=True, check_min_rows=False)
def local_step(
    agg_client,
    data,
    variable_names,
    numerical_vars,
    nominal_vars,
    nominal_levels,
    integer_vars,
):
    from exaflow.worker import config as worker_config

    min_row_count = worker_config.privacy.minimum_row_count
    if DATASET_VAR_NAME in data.columns:
        ds = data[DATASET_VAR_NAME]
        if isinstance(ds, pd.DataFrame):
            data[DATASET_VAR_NAME] = ds.iloc[:, 0]

    descriptive_stats = DescriptiveStatistics(agg_client=agg_client)
    result = descriptive_stats.describe(
        data=data,
        numerical_vars=numerical_vars,
        nominal_vars=nominal_vars,
        min_row_count=min_row_count,
        nominal_levels=nominal_levels,
        group_column=DATASET_VAR_NAME,
        integer_vars=integer_vars,
    )
    return {
        "recs": [
            dict(variable=rec["variable"], dataset=rec["group"], data=rec["data"])
            for rec in result.recs
        ],
        "global_recs": [
            dict(variable=rec["variable"], dataset="all datasets", data=rec["data"])
            for rec in result.global_recs
        ],
    }


def _ordered_dataset_records(*, records, variables, datasets):
    by_variable_and_dataset = {
        (record["variable"], record["dataset"]): record for record in records
    }
    return [
        by_variable_and_dataset.get(
            (variable, dataset),
            {"variable": variable, "dataset": dataset, "data": None},
        )
        for variable in dict.fromkeys(variables)
        for dataset in dict.fromkeys(datasets)
    ]
