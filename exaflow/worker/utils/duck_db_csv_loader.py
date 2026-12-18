from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from string import ascii_lowercase
from string import ascii_uppercase
from typing import NamedTuple

import duckdb

from exaflow.column_names import DATASET_COL
from exaflow.datatypes import StatType
from exaflow.datatypes import validate_enumeration_codes
from exaflow.worker import config as worker_config
from exaflow.worker.utils.logger import init_logger

LOGGER = init_logger("WORKER DATA LOADER")


def _quote_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _sanitize_name(name: str) -> str:
    sanitized = name
    for ch in (":", "-", "."):
        sanitized = sanitized.replace(ch, "_")
    return sanitized


def _reset_metadata_tables(conn: duckdb.DuckDBPyConnection):
    tables = [row[0] for row in conn.execute("SHOW TABLES").fetchall()]
    for table in tables:
        conn.execute(f"DROP TABLE IF EXISTS {_quote_identifier(table)}")

    conn.execute(
        """
        CREATE TABLE data_models (
            data_model_id INTEGER,
            code TEXT,
            version TEXT,
            label TEXT,
            status TEXT,
            properties TEXT
        )
        """
    )

    conn.execute(
        """
        CREATE TABLE datasets (
            dataset_id INTEGER,
            data_model_id INTEGER,
            code INTEGER,
            label TEXT,
            status TEXT,
            csv_path TEXT,
            properties TEXT
        )
        """
    )


def _collect_all_variables(metadata: dict) -> list[dict]:
    def _walk(node: dict) -> list[dict]:
        collected = list(node.get("variables", []) or [])
        for group in node.get("groups", []) or []:
            collected.extend(_walk(group))
        return collected

    return _walk(metadata)


def _build_column_types(metadata: dict) -> dict[str, str]:
    """Map each variable code to its DuckDB column type.

    continuous is DOUBLE and discrete is INTEGER (subject identifiers are
    discrete whole numbers). Every categorical variable (nominal, ordinal,
    binary, the dataset CDE and visitid included) is stored as INTEGER codes,
    the readable name living in the enumeration label. Categorical
    enumerations must satisfy the integer coding contract: binary declares
    the codes [0, 1], ordinal contiguous 0..K-1, nominal from 1 upwards.
    Anything else is rejected: there is no text fallback.
    """
    valid_types = [member.value for member in StatType]
    column_types: dict[str, str] = {}
    for var in _collect_all_variables(metadata):
        code = var.get("code")
        if not code:
            continue
        stat_type = var.get("type")
        if stat_type not in valid_types:
            raise ValueError(
                f"The variable '{code}' has invalid type '{stat_type}'; "
                f"valid types are: {valid_types}."
            )
        if stat_type == StatType.CONTINUOUS:
            column_type = "DOUBLE"
        elif stat_type == StatType.DISCRETE:
            column_type = "INTEGER"
        else:
            # Categorical variables are stored as integer codes; there is no text
            # fallback. The contract check names the type and the offending
            # codes; wrap it with the variable code so the failing element is
            # identifiable in the error message.
            try:
                validate_enumeration_codes(stat_type, var.get("enumerations"))
            except ValueError as exc:
                raise ValueError(f"Variable '{code}': {exc}") from exc
            column_type = "INTEGER"
        column_types[code] = column_type
    return column_types


def _load_variables_metadata(
    conn: duckdb.DuckDBPyConnection, table_prefix: str, metadata: dict
):
    table_name = f"{table_prefix}_variables_metadata"
    conn.execute(f"DROP TABLE IF EXISTS {_quote_identifier(table_name)}")
    conn.execute(
        f"CREATE TABLE {_quote_identifier(table_name)} (code TEXT, metadata TEXT)"
    )
    rows = [
        [variable["code"], json.dumps(_reformat_metadata(variable))]
        for variable in _collect_all_variables(metadata)
    ]
    if rows:
        conn.executemany(
            f"INSERT INTO {_quote_identifier(table_name)} VALUES (?, ?)", rows
        )


def _dataset_labels(metadata: dict) -> dict[int, str]:
    """Dataset code -> readable name, from the dataset variable enumerations."""
    for variable in _collect_all_variables(metadata):
        if variable.get("code") == DATASET_COL:
            enumerations = variable.get("enumerations") or []
            if isinstance(enumerations, dict):
                labels = dict(enumerations)
            else:
                labels = {enum["code"]: enum.get("label", "") for enum in enumerations}
            # Datasets are identified by label across the federation.
            if len(set(labels.values())) != len(labels):
                code = metadata.get("code")
                version = metadata.get("version")
                raise ValueError(
                    f"Data model '{code}:{version}' declares the same dataset "
                    "label for more than one dataset code."
                )
            return labels
    return {}


def _build_dataset_properties(csv_columns: list[str], cde_codes: set[str]) -> dict:
    """CSV header columns that are CDEs, in header order."""
    variables = [column for column in csv_columns if column in cde_codes]
    return {"tags": [], "properties": {"variables": variables}}


def _reformat_metadata(metadata: dict) -> dict:
    new_key_assign = {
        "minValue": "min",
        "maxValue": "max",
    }
    reformatted = dict(metadata)
    for old_key, new_key in new_key_assign.items():
        if old_key in reformatted:
            reformatted[new_key] = reformatted.pop(old_key)

    if "enumerations" in reformatted and isinstance(reformatted["enumerations"], list):
        reformatted["enumerations"] = [
            {
                "code": enumeration["code"],
                "label": enumeration.get("label", ""),
            }
            for enumeration in reformatted["enumerations"]
        ]

    return reformatted


_SOURCE_CSV_COL = "__source_csv_idx"


class PrimaryDataTable(NamedTuple):
    dataset_csv_map: dict[int, Path]
    """Dataset code -> the CSV file that defines it."""
    csv_columns: dict[Path, list[str]]
    """Each CSV's header columns, in header order ([] if unreadable)."""


def _create_primary_data_table(
    conn: duckdb.DuckDBPyConnection,
    table_prefix: str,
    csv_paths: list[Path],
    metadata: dict | None = None,
) -> PrimaryDataTable:
    """Create the primary data table and return what the loader needs from it.

    Each CSV is read once into a staging table tagged with its source index,
    so dataset codes are derived without re-reading the files. The header
    columns read here are returned too, so dataset variables reuse them.
    """
    if not csv_paths:
        raise ValueError("No CSV files provided to create the primary data table.")

    column_types = _build_column_types(metadata) if metadata else {}
    binary_columns = {
        var["code"]
        for var in _collect_all_variables(metadata or {})
        if var.get("code") and var.get("type") == StatType.BINARY
    }
    # Ordinal enumerations are validated to the contiguous codes 0..K-1, so the
    # highest declared code is cardinality - 1.
    ordinal_cardinalities = {
        var["code"]: len(var.get("enumerations") or [])
        for var in _collect_all_variables(metadata or {})
        if var.get("code") and var.get("type") == StatType.ORDINAL
    }

    table_name = f"{table_prefix}__primary_data"
    conn.execute(f"DROP TABLE IF EXISTS {_quote_identifier(table_name)}")

    # Header sniffing has a fixed per-file cost and DuckDB releases the GIL.
    with ThreadPoolExecutor() as pool:
        column_map = dict(zip(csv_paths, pool.map(_read_csv_columns, csv_paths)))
    combined_columns: list[str] = []
    for columns in column_map.values():
        for column in columns:
            if column not in combined_columns:
                combined_columns.append(column)

    # Include variables defined in metadata but absent from all CSVs.
    if column_types:
        for col in column_types:
            if col not in combined_columns:
                combined_columns.append(col)

    if not combined_columns:
        raise ValueError(
            "Unable to determine the column names for the provided CSV files."
        )

    select_statements = []
    params: list[str] = []
    for source_idx, csv_path in enumerate(csv_paths):
        csv_columns = column_map[csv_path]

        # Build a per-CSV types= clause.  DuckDB's types= parameter only
        # accepts columns that actually exist in the CSV file, so we must
        # restrict it to the intersection of csv_columns and column_types.
        types_clause = ""
        if column_types:
            type_entries = []
            for col in csv_columns:
                if col in column_types:
                    escaped = col.replace("'", "''")
                    csv_type = (
                        "VARCHAR"
                        if col in binary_columns or col in ordinal_cardinalities
                        else column_types[col]
                    )
                    type_entries.append(f"'{escaped}': '{csv_type}'")
            if type_entries:
                types_clause = ", types={" + ", ".join(type_entries) + "}"

        select_fields = []
        for column in combined_columns:
            quoted_column = _quote_identifier(column)
            if column not in csv_columns:
                # Use a typed NULL so the column has the correct DuckDB type.
                col_type = column_types.get(column, "VARCHAR")
                select_fields.append(f"CAST(NULL AS {col_type}) AS {quoted_column}")
            elif column in binary_columns:
                # Reading as INTEGER directly would round fractional values.
                integer_value = f"TRY_CAST({quoted_column} AS INTEGER)"
                select_fields.append(
                    f"CASE WHEN {quoted_column} IS NULL THEN NULL "
                    f"WHEN regexp_full_match({quoted_column}, '-?[0-9]+') "
                    f"AND {integer_value} IN (0, 1) THEN {integer_value} "
                    f"ELSE error(?) END AS {quoted_column}"
                )
                params.append(
                    f"Binary column '{column}' must contain only codes 0 and 1."
                )
            elif column in ordinal_cardinalities:
                # Same strict integer-literal check as binary, bounded by the
                # declared codes 0..K-1, so undeclared levels fail loudly.
                max_code = ordinal_cardinalities[column] - 1
                integer_value = f"TRY_CAST({quoted_column} AS INTEGER)"
                select_fields.append(
                    f"CASE WHEN {quoted_column} IS NULL THEN NULL "
                    f"WHEN regexp_full_match({quoted_column}, '-?[0-9]+') "
                    f"AND {integer_value} BETWEEN 0 AND {max_code} THEN "
                    f"{integer_value} ELSE error(?) END AS {quoted_column}"
                )
                params.append(
                    f"Ordinal column '{column}' must contain only declared "
                    f"codes 0 to {max_code}."
                )
            else:
                select_fields.append(quoted_column)

        select_fields.append(f'{source_idx} AS "{_SOURCE_CSV_COL}"')
        select_statements.append(
            "SELECT "
            + ", ".join(select_fields)
            + f" FROM read_csv_auto(?, HEADER=TRUE{types_clause})"
        )
        params.append(str(csv_path))

    staging_table = f"{table_name}__staging"
    query = " UNION ALL ".join(select_statements)
    conn.execute(
        f"CREATE TEMP TABLE {_quote_identifier(staging_table)} AS {query}", params
    )
    try:
        conn.execute(
            f"CREATE TABLE {_quote_identifier(table_name)} AS "
            f'SELECT * EXCLUDE ("{_SOURCE_CSV_COL}") '
            f"FROM {_quote_identifier(staging_table)}"
        )
        dataset_csv_map = _datasets_from_staging_table(
            conn, staging_table, csv_paths, column_map
        )
        return PrimaryDataTable(dataset_csv_map=dataset_csv_map, csv_columns=column_map)
    finally:
        conn.execute(f"DROP TABLE IF EXISTS {_quote_identifier(staging_table)}")


def _read_csv_columns(csv_path: Path) -> list[str]:
    # Use DuckDB's sniffer to automatically detect delimiters (e.g. semicolon)
    # limit=0 reads only the header/schema without scanning the whole file
    try:
        # Own connection: the module-level default connection is not thread-safe.
        with duckdb.connect() as conn:
            return conn.read_csv(str(csv_path), header=True).columns
    except Exception as e:
        LOGGER.warning("Failed to read the header of CSV file %s: %s", csv_path, e)
        return []


def _read_data_model_csvs(data_model_dir: Path) -> list[Path]:
    return sorted(
        csv_path for csv_path in data_model_dir.glob("*.csv") if csv_path.is_file()
    )


def _datasets_from_staging_table(
    conn: duckdb.DuckDBPyConnection,
    staging_table: str,
    csv_paths: list[Path],
    column_map: dict[Path, list[str]],
) -> dict[int, Path]:
    codes_per_csv: dict[int, set[int]] = {idx: set() for idx in range(len(csv_paths))}
    if any(DATASET_COL in columns for columns in column_map.values()):
        rows = conn.execute(
            f'SELECT DISTINCT "{DATASET_COL}", "{_SOURCE_CSV_COL}" '
            f"FROM {_quote_identifier(staging_table)}"
        ).fetchall()
        for dataset_code, source_idx in rows:
            # The dataset column is read as INTEGER; None means an empty cell.
            if dataset_code is not None:
                codes_per_csv[source_idx].add(int(dataset_code))

    datasets: dict[int, Path] = {}
    for idx, csv_path in enumerate(csv_paths):
        if DATASET_COL not in column_map[csv_path]:
            LOGGER.warning(
                "CSV file %s is missing a 'dataset' column. Skipping it when deriving assigned datasets.",
                csv_path,
            )
            continue
        if not codes_per_csv[idx]:
            LOGGER.warning(
                "CSV file %s does not contain any non-empty 'dataset' values.",
                csv_path,
            )
            continue
        for dataset_code in codes_per_csv[idx]:
            if dataset_code in datasets and datasets[dataset_code] != csv_path:
                raise ValueError(
                    f"Dataset '{dataset_code}' is defined in multiple CSV files inside {csv_path.parent}"
                )
            datasets[dataset_code] = csv_path
    return datasets


class DataModelNameCollisionError(ValueError):
    """Two loadable data models map to the same DuckDB tables."""


def _preflight_data_models(folder_path: Path):
    candidate_dirs = [folder_path]
    candidate_dirs.extend(
        sorted(path for path in folder_path.glob("*/") if path.is_dir())
    )

    models = []
    directories_by_prefix = {}
    for data_model_dir in candidate_dirs:
        meta_path = Path(data_model_dir) / "CDEsMetadata.json"
        if not meta_path.exists():
            continue

        with open(meta_path) as fp:
            metadata = json.load(fp)

        code = metadata.get("code")
        version = metadata.get("version")
        if not code or not version:
            continue

        csv_paths = _read_data_model_csvs(data_model_dir)
        if not csv_paths:
            continue
        model_id = f"{code}:{version}"
        table_prefix = _sanitize_name(model_id)
        key = table_prefix.translate(str.maketrans(ascii_uppercase, ascii_lowercase))
        if key in directories_by_prefix:
            other_id, other_dir = directories_by_prefix[key]
            raise DataModelNameCollisionError(
                f"Data models {other_id!r} ({other_dir}) and {model_id!r} "
                f"({data_model_dir}) share a DuckDB table name."
            )
        directories_by_prefix[key] = (model_id, data_model_dir)
        models.append((metadata, code, version, table_prefix, csv_paths))
    return models


def load_all_csvs_from_data_folder(request_id: str) -> str:
    db_path = worker_config.duckdb.path
    folder_path = Path(worker_config.data_path).expanduser()
    if not folder_path.exists():
        raise FileNotFoundError(f"Data folder '{folder_path}' does not exist")

    LOGGER.info(
        "[%s] Loading data folder %s into DuckDB %s",
        request_id,
        folder_path,
        db_path,
    )
    models = _preflight_data_models(folder_path)
    conn = duckdb.connect(str(db_path), read_only=False)
    try:
        conn.begin()
        _reset_metadata_tables(conn)
        data_model_id = 0
        dataset_id = 0

        for metadata, code, version, table_prefix, csv_paths in models:
            data_model_id += 1
            dataset_labels = _dataset_labels(metadata)

            primary_data = _create_primary_data_table(
                conn, table_prefix, csv_paths, metadata
            )
            dataset_csv_map = primary_data.dataset_csv_map
            csv_columns = primary_data.csv_columns
            _load_variables_metadata(conn, table_prefix, metadata)
            properties = {}
            properties["cdes"] = metadata
            conn.execute(
                "INSERT INTO data_models VALUES (?, ?, ?, ?, ?, ?)",
                [
                    data_model_id,
                    code,
                    version,
                    metadata.get("label", code),
                    "ENABLED",
                    json.dumps(properties),
                ],
            )

            cde_codes = set(_build_column_types(metadata))

            undeclared_datasets = sorted(
                ds_code for ds_code in dataset_csv_map if ds_code not in dataset_labels
            )
            if undeclared_datasets:
                raise ValueError(
                    f"Data model '{code}:{version}' CSV files contain undeclared "
                    f"dataset codes: {undeclared_datasets}."
                )

            assigned_datasets = [
                ds_code for ds_code in dataset_labels if ds_code in dataset_csv_map
            ]

            for dataset_code in assigned_datasets:
                dataset_id += 1
                dataset_csv_path = dataset_csv_map[dataset_code]
                if not csv_columns[dataset_csv_path]:
                    LOGGER.warning(
                        "Could not read the header of CSV file %s for dataset '%s'. "
                        "Its variables will be reported as unknown.",
                        dataset_csv_path,
                        dataset_code,
                    )
                dataset_properties = _build_dataset_properties(
                    csv_columns[dataset_csv_path], cde_codes
                )
                conn.execute(
                    "INSERT INTO datasets VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [
                        dataset_id,
                        data_model_id,
                        dataset_code,
                        dataset_labels[dataset_code],
                        "ENABLED",
                        str(dataset_csv_path),
                        json.dumps(dataset_properties),
                    ],
                )
        conn.commit()
    finally:
        conn.close()

    LOGGER.info("[%s] Data folder %s loaded", request_id, folder_path)
    return "Folder import finished"
