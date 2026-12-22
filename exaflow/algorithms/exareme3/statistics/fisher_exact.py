from typing import List

from pydantic import BaseModel

from exaflow.algorithms import specifications as specs
from exaflow.algorithms.exareme3.utils.algorithm import Algorithm
from exaflow.algorithms.exareme3.utils.positive_class import (
    require_binary_positive_class,
)
from exaflow.algorithms.exareme3.utils.registry import exareme3_udf
from exaflow.algorithms.exareme3.utils.stat_types import declared_levels
from exaflow.algorithms.fedloom.statistics.fisher_exact import (
    FisherExact as FedloomFisherExact,
)
from exaflow.algorithms.fedloom.utils.aggregators.numpy_aggregator import (
    NumpyAggregator,
)
from exaflow.worker_communication import BadUserInput


class FisherExactResult(BaseModel):
    odds_ratio: float
    p_value: float
    x_labels: List[int]
    y_labels: List[int]


class FisherExact(Algorithm):
    @classmethod
    def get_specification(cls) -> specs.AlgorithmSpecification:
        return specs.AlgorithmSpecification(
            name="fisher_exact",
            desc="Fisher's exact test for association between two binary categorical variables.",
            documentation=(
                "Tests association between two categorical variables by "
                "building a 2x2 contingency table and applying Fisher's exact "
                "test. Each selected variable must have exactly two observed "
                "levels after rows with missing values are excluded.\n\n"
                "Set positive_class_x for the factor and positive_class_y for "
                "the outcome. Each is a required integer code, 0 or 1. The "
                "selected factor level is the second row and the selected "
                "outcome level is the second column. The odds ratio compares "
                "the odds of the selected outcome in the selected factor group "
                "with those in the other group. The result includes a two-sided "
                "p-value and the row and column codes in table order.\n\n"
                "Reference behavior is aligned with scipy.stats.fisher_exact "
                "for a 2x2 contingency table. The method computes the table "
                "from aggregated category counts without sharing raw data."
            ),
            label="Fisher's Exact Test",
            enabled=True,
            required_preprocessing=["missing_values_handler"],
            y=specs.InputDataSpecification(
                label="Outcome",
                desc="Binary outcome variable (exactly two levels).",
                types=[specs.StatType.BINARY],
                required=True,
                max_count=1,
            ),
            x=specs.InputDataSpecification(
                label="Factor",
                desc="Binary factor variable (exactly two levels).",
                types=[specs.StatType.BINARY],
                required=True,
                max_count=1,
            ),
            parameters={
                f"positive_class_{slot}": specs.ParameterSpecification(
                    label=f"Positive {role} class",
                    desc=f"Selects the positive level of the {role}.",
                    types=[specs.ParameterType.INT],
                    required=True,
                    multiple=False,
                    enums=specs.ParameterEnumSpecification(
                        type=specs.ParameterEnumType.INPUT_VAR_CDE_ENUMS,
                        source=[slot],
                    ),
                )
                for slot, role in (("x", "factor"), ("y", "outcome"))
            },
            type=specs.AlgorithmType.EXAREME3,
            components=[specs.ComponentType.AGGREGATION_SERVER],
        )

    def run(self):
        y_var = self.y[0]
        x_var = self.x[0]
        positive_class_x = self.get_parameter("positive_class_x")
        positive_class_y = self.get_parameter("positive_class_y")
        require_binary_positive_class(
            self.metadata,
            x_var,
            positive_class_x,
            role="factor",
            parameter="positive_class_x",
        )
        require_binary_positive_class(
            self.metadata,
            y_var,
            positive_class_y,
            role="outcome",
            parameter="positive_class_y",
        )

        results = self.run_local_udf(
            func=fisher_exact_local_step,
            kw_args={
                "factor": x_var,
                "outcome": y_var,
                "positive_class_x": positive_class_x,
                "positive_class_y": positive_class_y,
            },
        )

        res = results[0]
        odds_ratio, p_value = res[0], res[1]
        x_labels, y_labels = res[2], res[3]
        return FisherExactResult(
            odds_ratio=odds_ratio,
            p_value=p_value,
            x_labels=x_labels,
            y_labels=y_labels,
        )


@exareme3_udf(with_aggregation_server=True)
def fisher_exact_local_step(
    agg_client, data, metadata, factor, outcome, positive_class_x, positive_class_y
):
    aggregator = NumpyAggregator(agg_client)
    factor_categories = declared_levels(metadata, factor)
    outcome_categories = declared_levels(metadata, outcome)
    # Reindexing the contingency table would silently discard undeclared codes.
    for variable, levels, positive in (
        (factor, factor_categories, positive_class_x),
        (outcome, outcome_categories, positive_class_y),
    ):
        if levels[0] == positive:
            levels.reverse()
        column = data[variable]
        if not (column.isna() | column.isin(levels)).all():
            raise BadUserInput(
                f"Variable '{variable}' contains undeclared binary codes."
            )
    model = FedloomFisherExact(aggregator=aggregator)
    res = model.compute(
        dataset=data,
        factor=factor,
        outcome=outcome,
        factor_categories=factor_categories,
        outcome_categories=outcome_categories,
        dropna=True,
    )
    return (res[0], res[1], res.x_labels, res.y_labels)
