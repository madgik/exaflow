"""Resolve declared preprocessing columns without inspecting observation data."""

from numbers import Integral

from exaflow.algorithms.specifications import PreprocessingOutputEnumerationSource
from exaflow.datatypes import CATEGORICAL_STAT_TYPES
from exaflow.datatypes import StatType


def resolve_output_metadata(
    specification, parameters, existing_metadata, *, variables=()
):
    # worker_communication imports exaflow, which imports the preprocessing base.
    from exaflow.worker_communication import BadUserInput

    outputs = specification.outputs
    if outputs is None:
        return {}

    def positive_count(source, parameter_name):
        # Protobuf Struct transports integer parameters as doubles.
        if isinstance(source, float) and source.is_integer():
            source = int(source)
        if isinstance(source, bool) or not isinstance(source, Integral) or source < 1:
            raise BadUserInput(f"'{parameter_name}' must be a positive integer.")
        return source

    def output_width(column):
        if column.column_count_from_variables:
            return positive_count(len(variables), "variables")
        parameter_name = column.column_count_param
        if parameter_name is None:
            return 1
        source = parameters.get(parameter_name)
        if specification.parameters[parameter_name].multiple:
            if not isinstance(source, list) or not source:
                raise BadUserInput(f"'{parameter_name}' must be a nonempty list.")
            return len(source)
        return positive_count(source, parameter_name)

    widths = [output_width(column) for column in outputs.columns]
    output_count = sum(widths)
    names = parameters.get(outputs.new_column_names_param)
    if (
        not isinstance(names, list)
        or len(names) != output_count
        or any(not isinstance(name, str) or not name.strip() for name in names)
    ):
        raise BadUserInput(
            f"'{outputs.new_column_names_param}' must contain exactly "
            f"{output_count} nonblank column names."
        )
    if len(set(names)) != len(names):
        raise BadUserInput("New column names must be unique.")
    validate_output_collisions(specification.name, names, existing_metadata)

    def value(parameter_name):
        return parameters.get(
            parameter_name, specification.parameters[parameter_name].default
        )

    resolved = {}
    expanded_columns = (
        column for column, width in zip(outputs.columns, widths) for _ in range(width)
    )
    for name, column in zip(names, expanded_columns):
        metadata = {
            "code": name,
            "label": name,
            "type": column.type.value,
        }
        if column.type == StatType.BINARY:
            metadata["enumerations"] = {0: "0", 1: "1"}
        elif column.enumerations is not None:
            enums = column.enumerations
            source = value(enums.source_parameter_name)
            if enums.source_type == PreprocessingOutputEnumerationSource.DICT_KEYS:
                if not isinstance(source, dict) or not source:
                    raise BadUserInput(
                        f"'{enums.source_parameter_name}' must be a nonempty dictionary."
                    )
                categories = list(source)
                if enums.additional_value_parameter_name is not None:
                    additional = value(enums.additional_value_parameter_name)
                    if additional is not None and additional not in categories:
                        categories.append(additional)
            else:
                prefix = value(enums.prefix_parameter_name)
                source = positive_count(source, enums.source_parameter_name)
                if not isinstance(prefix, str):
                    raise BadUserInput("Enumeration prefix must be text.")
                categories = [f"{prefix}{index}" for index in range(1, source + 1)]
            if any(
                not isinstance(category, str) or not category.strip()
                for category in categories
            ):
                raise BadUserInput("Enumeration values must be nonblank strings.")
            metadata["enumerations"] = {
                index: category for index, category in enumerate(categories, start=1)
            }
        resolved[name] = metadata
    return resolved


def validate_output_collisions(step_name, output_names, existing_columns):
    from exaflow.worker_communication import BadUserInput

    for name in output_names:
        if name in existing_columns:
            raise BadUserInput(
                f"Preprocessing step '{step_name}' cannot create variable "
                f"'{name}' because it already exists."
            )


def validate_output_metadata(expected, metadata, variables):
    names = list(expected)
    if [name for name in variables if name in expected] != names:
        raise ValueError("Transformed columns do not match the declared output order.")
    for name, declared in expected.items():
        actual = metadata.get(name, {})
        if any(actual.get(key) != value for key, value in declared.items()):
            raise ValueError(
                f"Metadata for output column '{name}' contradicts its specification."
            )
        if declared["type"] not in CATEGORICAL_STAT_TYPES and actual.get(
            "enumerations"
        ):
            raise ValueError(
                f"Numerical output column '{name}' cannot have enumerations."
            )
