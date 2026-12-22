"""Generate logistic requests while computing references on the source codes."""

import random

from tests.testcase_generators.design_matrix import declared_levels
from tests.testcase_generators.testcase_generator import DB
from tests.testcase_generators.testcase_generator import TestCaseGenerator


class LogisticCaseGenerator(TestCaseGenerator):
    def __init__(self, *, cv=False):
        # The random generator groups all enumerated sources in its nominal pool.
        super().__init__(
            {
                "inputdata": {
                    "y": {"types": ["nominal"], "multiple": False, "required": True},
                    "x": {
                        "types": ["numerical"] if cv else ["numerical", "nominal"],
                        "multiple": True,
                        "required": True,
                    },
                },
                "parameters": {"n_splits": {"types": ["int"], "min": 2, "max": 20}}
                if cv
                else {},
            }
        )

    def generate_input(self):
        request = super().generate_input()
        (source,) = request["inputdata"]["y"]
        levels = declared_levels(DB().get_metadata(source))
        request["parameters"]["positive_class"] = random.choice(levels)
        return request

    def generate_test_case(self):
        case = super().generate_test_case()
        request = case["input"]
        data = request["inputdata"]
        x = list(data.pop("x"))
        (source,) = data.pop("y")
        data["variables"] = [*x, source]
        params = request.pop("parameters")
        outcome = source
        request["preprocessing"] = None
        if DB().get_metadata(source)["type"] != "binary":
            outcome = f"{source}_binary"
            code = params["positive_class"]
            request["preprocessing"] = [
                {
                    "name": "binary_column_creator",
                    "variables": [source],
                    "parameters": {
                        "new_column_names": [outcome],
                        "filter": {"id": source, "operator": "equal", "value": code},
                    },
                }
            ]
            params["positive_class"] = 1
        request["algorithm"] = {"x": x, "y": [outcome], "parameters": params}
        return case
