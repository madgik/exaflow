"""Resolve declared preprocessing columns without inspecting observation data."""

from copy import deepcopy
from numbers import Integral

from exaflow.algorithms.specifications import InputDataStatType
from exaflow.algorithms.specifications import PreprocessingOutputEnumerationSource


def resolve_output_metadata(specification, parameters, existing_metadata):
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
        parameter_name = column.source_variables_param or column.column_count_param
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
    for name in names:
        if name in existing_metadata:
            raise BadUserInput(
                f"Preprocessing step '{specification.name}' cannot create CDE "
                f"'{name}' because it already exists."
            )

    def value(parameter_name):
        return parameters.get(
            parameter_name, specification.parameters[parameter_name].default
        )

    resolved = {}
    expanded_columns = (
        (column, index)
        for column, width in zip(outputs.columns, widths)
        for index in range(width)
    )
    for name, (column, index) in zip(names, expanded_columns):
        if column.source_variables_param is not None:
            source_name = parameters[column.source_variables_param][index]
            if not isinstance(source_name, str) or not source_name.strip():
                raise BadUserInput("Source variables must be nonblank column names.")
            source = existing_metadata.get(source_name)
            if source is None:
                raise BadUserInput(
                    "Source-derived outputs require existing source variables."
                )
            if not isinstance(source, dict):
                source = source.model_dump()
            nominal = source.get("is_categorical", False)
            sql_type = source.get("sql_type")
            if sql_type not in {"int", "real", "text"} or (
                not nominal and sql_type == "text"
            ):
                raise BadUserInput(
                    "Unsupported source metadata for a generated column."
                )
            metadata = {
                "code": name,
                "label": name,
                "sql_type": sql_type
                if nominal or column.numerical_type is None
                else column.numerical_type.value,
                "is_categorical": nominal,
            }
            if nominal:
                enums = source.get("enumerations")
                if not isinstance(enums, dict) or not enums:
                    raise BadUserInput(
                        "Categorical source outputs require approved enumerations."
                    )
                metadata["enumerations"] = deepcopy(enums)
            resolved[name] = metadata
            continue
        nominal = column.stattype == InputDataStatType.NOMINAL
        metadata = {
            "code": name,
            "label": name,
            "sql_type": column.type.value,
            "is_categorical": nominal,
        }
        if nominal:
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
                    if additional is not None:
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
            metadata["enumerations"] = {category: category for category in categories}
        resolved[name] = metadata
    return resolved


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
        if not declared["is_categorical"] and actual.get("enumerations"):
            raise ValueError(
                f"Numerical output column '{name}' cannot have enumerations."
            )
