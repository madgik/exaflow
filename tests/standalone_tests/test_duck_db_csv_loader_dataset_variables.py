import csv
import json
from unittest.mock import MagicMock

import duckdb
import pytest
from grpc_health.v1 import health_pb2

from exaflow.worker import config as worker_config
from exaflow.worker.utils import duck_db_csv_loader
from exaflow.worker.utils.duck_db_csv_loader import _build_dataset_properties
from exaflow.worker.utils.duck_db_csv_loader import _read_csv_columns
from exaflow.worker.utils.duck_db_csv_loader import load_all_csvs_from_data_folder
from exaflow.worker.worker_info import duckdb_adapter
from exaflow.worker.worker_info.worker_info_db import get_dataset_infos

METADATA = {
    "code": "testmodel",
    "version": "0.1",
    "label": "Test model",
    "variables": [
        {
            "code": "dataset",
            "type": "nominal",
            "enumerations": [
                {"code": 1, "label": "full"},
                {"code": 2, "label": "partial_a"},
                {"code": 3, "label": "partial_b"},
            ],
        },
        {
            "code": "gender",
            "type": "binary",
            "enumerations": [
                {"code": 0, "label": "M"},
                {"code": 1, "label": "F"},
            ],
        },
    ],
    "groups": [
        {
            "code": "measurements",
            "variables": [
                {"code": "age", "type": "discrete"},
                {"code": "score", "type": "continuous"},
            ],
        }
    ],
}


def _write_csv(path, header, rows):
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


@pytest.fixture
def data_folder(tmp_path, monkeypatch):
    data_path = tmp_path / "data"
    model_dir = data_path / "testmodel_v_0_1"
    model_dir.mkdir(parents=True)
    (model_dir / "CDEsMetadata.json").write_text(json.dumps(METADATA))

    # Has every CDE.
    _write_csv(
        model_dir / "full.csv",
        ["dataset", "gender", "age", "score"],
        [["1", "1", "30", "1.5"]],
    )
    # Lacks "age" and has a column ("row_id") that is not a CDE.
    # Two datasets share this CSV, so both get the same variables.
    _write_csv(
        model_dir / "partial.csv",
        ["row_id", "score", "dataset", "gender"],
        [["1", "2.0", "2", "0"], ["2", "3.0", "3", "1"]],
    )

    duckdb_path = tmp_path / "db.duckdb"
    monkeypatch.setattr(worker_config, "data_path", str(data_path))
    monkeypatch.setattr(worker_config.duckdb, "path", str(duckdb_path))
    monkeypatch.setattr(duckdb_adapter, "_duckdb_path", duckdb_path)
    return model_dir, duckdb_path


@pytest.fixture
def loaded_data_folder(data_folder):
    load_all_csvs_from_data_folder("test-request")
    return data_folder[1]


def _stored_properties(duckdb_path):
    with duckdb.connect(str(duckdb_path), read_only=True) as conn:
        rows = conn.execute("SELECT code, properties FROM datasets").fetchall()
    return {code: json.loads(properties) for code, properties in rows}


def test_build_dataset_properties_keeps_header_order_and_drops_non_cdes():
    properties = _build_dataset_properties(
        ["row_id", "score", "dataset", "gender"], {"dataset", "gender", "age", "score"}
    )
    assert properties == {
        "tags": [],
        "properties": {"variables": ["score", "dataset", "gender"]},
    }


def test_loader_fills_dataset_properties_from_csv_header(loaded_data_folder):
    stored = _stored_properties(loaded_data_folder)

    assert stored[1] == {
        "tags": [],
        "properties": {"variables": ["dataset", "gender", "age", "score"]},
    }


def test_loader_lists_only_present_cdes_for_partial_dataset(loaded_data_folder):
    stored = _stored_properties(loaded_data_folder)

    expected = {"tags": [], "properties": {"variables": ["score", "dataset", "gender"]}}
    assert stored[2] == expected
    assert stored[3] == expected


def test_dataset_infos_expose_loaded_variables(loaded_data_folder):
    infos = {info.code: info for info in get_dataset_infos("testmodel:0.1")}

    assert infos[1].variables == ["dataset", "gender", "age", "score"]
    assert infos[2].variables == ["score", "dataset", "gender"]
    assert infos[3].variables == ["score", "dataset", "gender"]


@pytest.mark.parametrize("invalid_code", ["2", "0.5"])
def test_invalid_binary_code_does_not_replace_loaded_data(data_folder, invalid_code):
    model_dir, db_path = data_folder
    load_all_csvs_from_data_folder("initial-load")
    _write_csv(model_dir / "full.csv", ["dataset", "gender"], [["1", invalid_code]])

    with pytest.raises(duckdb.InvalidInputException, match="Binary column 'gender'"):
        load_all_csvs_from_data_folder("invalid-reload")

    with duckdb.connect(str(db_path), read_only=True) as conn:
        assert conn.execute(
            "SELECT gender FROM testmodel_0_1__primary_data WHERE dataset = 1"
        ).fetchone() == (1,)


def test_read_csv_columns_warns_with_path_when_header_unreadable(tmp_path, monkeypatch):
    warning = MagicMock()
    monkeypatch.setattr(duck_db_csv_loader.LOGGER, "warning", warning)
    missing_csv = tmp_path / "missing.csv"

    assert _read_csv_columns(missing_csv) == []

    warning.assert_called_once()
    assert missing_csv in warning.call_args.args


def test_loader_warns_with_dataset_and_path_when_header_unreadable(
    data_folder, monkeypatch
):
    model_dir, duckdb_path = data_folder
    partial_csv = model_dir / "partial.csv"
    real_create_table = duck_db_csv_loader._create_primary_data_table

    def create_table_with_unreadable_partial_header(*args, **kwargs):
        result = real_create_table(*args, **kwargs)
        return result._replace(csv_columns={**result.csv_columns, partial_csv: []})

    monkeypatch.setattr(
        duck_db_csv_loader,
        "_create_primary_data_table",
        create_table_with_unreadable_partial_header,
    )
    warning = MagicMock()
    monkeypatch.setattr(duck_db_csv_loader.LOGGER, "warning", warning)

    load_all_csvs_from_data_folder("test-request")

    warned_args = [call.args for call in warning.call_args_list]
    for dataset_code in (2, 3):
        assert any(partial_csv in args and dataset_code in args for args in warned_args)
    assert not any(1 in args for args in warned_args)
    stored = _stored_properties(duckdb_path)
    assert stored[2]["properties"]["variables"] == []
    assert stored[1]["properties"]["variables"] == [
        "dataset",
        "gender",
        "age",
        "score",
    ]


@pytest.mark.parametrize("other_code", ["test-model", "TEST_MODEL", "test_model"])
def test_worker_rejects_colliding_model_names_without_reset(
    data_folder, other_code, caplog
):
    from exaflow.worker.grpc_server import WorkerService

    model_dir, db_path = data_folder
    (model_dir / "CDEsMetadata.json").write_text(
        json.dumps({**METADATA, "code": "test_model"})
    )
    load_all_csvs_from_data_folder("test-request")
    original = _stored_properties(db_path)
    other_dir = model_dir.parent / "alternate"
    other_dir.mkdir()
    alternate_metadata = json.loads(json.dumps(METADATA))
    alternate_metadata["code"] = other_code
    alternate_metadata["variables"][0]["enumerations"].append(
        {"code": 4, "label": "other"}
    )
    (other_dir / "CDEsMetadata.json").write_text(json.dumps(alternate_metadata))
    _write_csv(other_dir / "other.csv", ["dataset", "age"], [["4", "27"]])

    health_servicer = MagicMock()
    WorkerService(health_servicer=health_servicer)

    assert (
        health_servicer.set.call_args.args[1]
        == health_pb2.HealthCheckResponse.NOT_SERVING
    )
    assert "Failed to load data folder on startup" in caplog.text
    assert "DataModelNameCollisionError" in caplog.text
    assert f"{other_code}:0.1" in caplog.text
    assert model_dir.name in caplog.text
    assert other_dir.name in caplog.text
    assert _stored_properties(db_path) == original

    alternate_metadata["code"] = "distinct"
    (other_dir / "CDEsMetadata.json").write_text(json.dumps(alternate_metadata))
    load_all_csvs_from_data_folder("test-request")
    assert set(_stored_properties(db_path)) == {*original, 4}


def test_loader_stores_dataset_as_integer_with_label(loaded_data_folder):
    with duckdb.connect(str(loaded_data_folder), read_only=True) as conn:
        dataset_type = conn.execute(
            "SELECT typeof(dataset) FROM testmodel_0_1__primary_data LIMIT 1"
        ).fetchone()[0]
        gender_type = conn.execute(
            "SELECT typeof(gender) FROM testmodel_0_1__primary_data LIMIT 1"
        ).fetchone()[0]
        datasets = conn.execute(
            "SELECT code, label FROM datasets ORDER BY code"
        ).fetchall()

    assert dataset_type == "INTEGER"
    assert gender_type == "INTEGER"
    assert datasets == [(1, "full"), (2, "partial_a"), (3, "partial_b")]


def test_loader_rejects_two_dataset_codes_with_the_same_label(data_folder):
    model_dir, _ = data_folder
    metadata = json.loads(json.dumps(METADATA))
    metadata["variables"][0]["enumerations"][2]["label"] = "partial_a"
    (model_dir / "CDEsMetadata.json").write_text(json.dumps(metadata))

    with pytest.raises(ValueError, match="same dataset label"):
        load_all_csvs_from_data_folder("test-request")


def test_loader_rejects_undeclared_dataset_code_and_preserves_existing_data(
    data_folder,
):
    model_dir, db_path = data_folder
    load_all_csvs_from_data_folder("initial-load")
    _write_csv(
        model_dir / "undeclared.csv",
        ["dataset", "gender", "age", "score"],
        [["99", "1", "45", "4.5"]],
    )

    with pytest.raises(ValueError, match=r"undeclared dataset codes: \[99\]"):
        load_all_csvs_from_data_folder("invalid-undeclared")

    with duckdb.connect(str(db_path), read_only=True) as conn:
        codes = [
            row[0]
            for row in conn.execute(
                "SELECT code FROM datasets ORDER BY code"
            ).fetchall()
        ]
    assert codes == [1, 2, 3]
