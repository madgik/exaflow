import asyncio
import json
import logging
import shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from unittest.mock import Mock
from uuid import uuid4

import duckdb
import grpc
import pandas as pd
import pyarrow as pa
import pytest

from exaflow import AttrDict
from exaflow.controller.worker_client.app import WorkerClient
from exaflow.controller.worker_client.tasks_handler import WorkerTasksHandler
from exaflow.protos.worker import worker_pb2
from exaflow.protos.worker import worker_pb2_grpc
from exaflow.worker import _ensure_flower_config
from exaflow.worker import config
from exaflow.worker import grpc_server
from exaflow.worker.flower.export import cleanup_exports
from exaflow.worker.flower.export import export_inputs
from exaflow.worker.flower.flower_service import prepare_flower
from exaflow.worker_communication import BadUserInput
from exaflow.worker_communication import CommonDataElement
from exaflow.worker_communication import FlowerPreparation
from exaflow.worker_communication import InsufficientDataError


@pytest.fixture
def inputs(tmp_path):
    data = pd.DataFrame(
        {
            "dataset": [13] * 10 + [14] * 10,
            "x": range(20),
            "y": [0.0, 1.0] * 10,
            "private": "omit",
        }
    )
    return dict(
        frames={"training": data.iloc[:10].copy(), "validation": data.iloc[10:].copy()},
        config=AttrDict(
            {
                "identifier": "w1",
                "privacy": {"minimum_row_count": 10},
                "flower": {"scratch_root": tmp_path},
            }
        ),
        context_id=str(uuid4()),
        algorithm={
            "name": "xgboost",
            "x": ["x"],
            "y": ["y"],
            "parameters": {"positive_class": 1},
        },
        metadata={
            "x": CommonDataElement(code="x", label="X", type="discrete"),
            "y": CommonDataElement(
                code="y", label="Y", type="binary", enumerations={0: "No", 1: "Yes"}
            ),
            "private": CommonDataElement(
                code="private", label="Private", type="discrete"
            ),
        },
        expires_at=(datetime.now(timezone.utc) + timedelta(minutes=1)).isoformat(),
    )


def test_export_resumes_interrupted_deletion(inputs, tmp_path):
    pending = tmp_path / f".delete-{uuid4()}"
    pending.mkdir()
    (pending / "training.arrow").touch()
    unrelated = tmp_path / ".delete-unrelated"
    unrelated.mkdir()
    link = tmp_path / f".delete-{uuid4()}"
    link.symlink_to(unrelated, target_is_directory=True)

    export_inputs(**inputs)

    assert not pending.exists()
    assert unrelated.is_dir()
    assert link.is_symlink()


def test_local_role_files_and_receipt(inputs, tmp_path):
    receipt = export_inputs(**inputs)
    assert receipt == {"worker_id": "w1", "roles": ["training", "validation"]}
    folder = tmp_path / inputs["context_id"]
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest == {
        "worker_id": "w1",
        "rows": {"training": 10, "validation": 10},
        "algorithm": inputs["algorithm"],
        "metadata": {
            "x": inputs["metadata"]["x"].model_dump(),
            "y": {
                **inputs["metadata"]["y"].model_dump(),
                "enumerations": [
                    {"code": 0, "label": "No"},
                    {"code": 1, "label": "Yes"},
                ],
            },
        },
        "context_id": folder.name,
        "expires_at": inputs["expires_at"],
        "minimum_row_count": 10,
    }
    for role, start in [("training", 0), ("validation", 10)]:
        table = pa.ipc.open_file(str(folder / f"{role}.arrow")).read_all()
        assert table.schema == pa.schema([("x", pa.int64()), ("y", pa.int64())])
        assert table.to_pydict() == {
            "x": list(range(start, start + 10)),
            "y": [0, 1] * 5,
        }


def test_arrow_types_follow_selected_variables(inputs, tmp_path):
    inputs["algorithm"]["x"] = ["group", "x", "rank"]
    inputs["metadata"]["x"] = CommonDataElement(code="x", label="X", type="continuous")
    for name, kind in [("rank", "ordinal"), ("group", "nominal")]:
        for frame in inputs["frames"].values():
            frame[name] = 1
        inputs["metadata"][name] = CommonDataElement(
            code=name,
            label=name,
            type=kind,
            enumerations={
                code: str(code) for code in ([0, 1] if kind == "ordinal" else [1, 2])
            },
        )
    export_inputs(**inputs)
    path = tmp_path / inputs["context_id"] / "training.arrow"
    assert pa.ipc.open_file(str(path)).schema == pa.schema(
        [("group", "int64"), ("x", "double"), ("rank", "int64"), ("y", "int64")]
    )


@pytest.mark.parametrize("value", [None, 0.1, 3])
def test_bad_validation_data_leaves_no_training_file(inputs, tmp_path, value):
    inputs["frames"]["validation"].loc[19, "y"] = value
    with pytest.raises(BadUserInput):
        export_inputs(**inputs)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("role", ["training", "validation"])
@pytest.mark.parametrize("remaining", [0, 9])
def test_each_role_must_meet_minimum(inputs, tmp_path, role, remaining):
    inputs["frames"][role] = inputs["frames"][role].iloc[:remaining]
    with pytest.raises(InsufficientDataError, match="after data preparation"):
        export_inputs(**inputs)
    assert not list(tmp_path.iterdir())


@pytest.fixture
def preparation(inputs):
    return FlowerPreparation(
        context_id=inputs["context_id"],
        expires_at=inputs["expires_at"],
        inputdata={
            "data_model": "m:1",
            "variables": ["x", "y"],
            "datasets": [],
            "validation_datasets": [14],
            "filters": {"id": "x", "operator": "greater", "value": 9},
        },
        algorithm=inputs["algorithm"],
        source_metadata=inputs["metadata"],
        preprocessing=[],
        metadata={key: inputs["metadata"][key] for key in ("x", "y")},
    )


@pytest.mark.parametrize(
    "settings", [{}, {"flower": {}}, {"flower": {"scratch_root": ""}}]
)
def test_disabled_worker_rejects_preparation(monkeypatch, preparation, settings):
    worker = AttrDict(settings)
    _ensure_flower_config(worker)
    assert worker.flower.scratch_root is None
    monkeypatch.setattr(config, "flower", worker.flower)
    load = Mock()
    monkeypatch.setattr(
        grpc_server.duck_db_csv_loader, "load_all_csvs_from_data_folder", load
    )
    service = grpc_server.WorkerService()
    load.assert_called_once_with(request_id="startup")
    context = Mock()
    request = worker_pb2.PrepareFlowerRequest(
        request_id="request", preparation=preparation.model_dump_json().encode()
    )
    service.PrepareFlower(request, context)
    context.abort.assert_called_once_with(
        grpc.StatusCode.INTERNAL, "Flower preparation is disabled"
    )


def test_worker_initializes_flower_directory(tmp_path):
    root = tmp_path / "flower" / "worker"
    worker = AttrDict({"flower": {"scratch_root": str(root)}})
    _ensure_flower_config(worker)
    assert worker.flower.scratch_root == root
    assert worker.flower.cleanup_interval == 60
    assert not list(root.iterdir())


@pytest.mark.parametrize("interval", [0, -1, "0", "never", 0.5, True])
def test_invalid_cleanup_interval_fails_startup(tmp_path, interval):
    settings = {"scratch_root": str(tmp_path), "cleanup_interval": interval}
    with pytest.raises(ValueError, match="flower.cleanup_interval"):
        _ensure_flower_config(AttrDict({"flower": settings}))


def test_cleanup_retries_on_next_interval(tmp_path, monkeypatch, caplog):
    settings = {"scratch_root": str(tmp_path), "cleanup_interval": "37"}
    worker = AttrDict({"flower": settings})
    _ensure_flower_config(worker)
    monkeypatch.setattr(config, "flower", worker.flower)
    server = Mock()
    server.wait_for_termination.side_effect = [True, True, False]
    cleanup = Mock(side_effect=[PermissionError(), None])
    monkeypatch.setattr(grpc_server, "cleanup_exports", cleanup)
    grpc_server._wait_for_termination(server)
    server.wait_for_termination.assert_called_with(timeout=37)
    assert cleanup.call_count == 2
    cleanup.assert_called_with(tmp_path)
    assert "Flower export cleanup failed" in caplog.text


def test_disabled_worker_waits_without_cleanup(monkeypatch):
    monkeypatch.setattr(config.flower, "scratch_root", None)
    cleanup = Mock()
    monkeypatch.setattr(grpc_server, "cleanup_exports", cleanup)
    server = Mock()
    grpc_server._wait_for_termination(server)
    server.wait_for_termination.assert_called_once_with()
    cleanup.assert_not_called()


def test_invalid_flower_directory_fails_startup(tmp_path):
    path = tmp_path / "file"
    path.touch()
    with pytest.raises(FileExistsError):
        _ensure_flower_config(AttrDict({"flower": {"scratch_root": str(path)}}))


def test_unwritable_flower_directory_fails_startup(tmp_path, monkeypatch):
    probe = Mock(side_effect=PermissionError)
    monkeypatch.setattr("exaflow.worker.TemporaryDirectory", probe)
    with pytest.raises(PermissionError):
        _ensure_flower_config(AttrDict({"flower": {"scratch_root": str(tmp_path)}}))
    probe.assert_called_once_with(dir=tmp_path)


def test_expired_preparation_fails_before_loading(monkeypatch, preparation, tmp_path):
    monkeypatch.setattr(config.flower, "scratch_root", tmp_path)
    preparation.expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    with pytest.raises(BadUserInput, match="expired"):
        prepare_flower("request", preparation)
    assert not list(tmp_path.iterdir())


def test_prepare_flower_rpc_filters_validation_rows(monkeypatch, tmp_path, preparation):
    db_path = str(tmp_path / "worker.db")
    monkeypatch.setattr(config.duckdb, "path", db_path)
    monkeypatch.setattr(config, "identifier", "worker1")
    monkeypatch.setattr(config.flower, "scratch_root", tmp_path)
    monkeypatch.setattr(config.privacy, "minimum_row_count", 10)
    monkeypatch.setattr(
        grpc_server.duck_db_csv_loader,
        "load_all_csvs_from_data_folder",
        lambda request_id: None,
    )
    with duckdb.connect(db_path) as db:
        db.execute(
            "CREATE TABLE m_1__primary_data AS SELECT dataset, x, x % 2 AS y "
            "FROM (VALUES (13), (14)) t(dataset) CROSS JOIN range(20) r(x)"
        )
    with ThreadPoolExecutor(max_workers=1) as pool:
        server = grpc.server(pool)
        worker_pb2_grpc.add_WorkerServiceServicer_to_server(
            grpc_server.WorkerService(), server
        )
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        address = f"127.0.0.1:{port}"
        client = WorkerClient(address)
        handler = WorkerTasksHandler(
            address, logging.getLogger(__name__), worker_id="worker1"
        )
        monkeypatch.setattr(handler, "_client", lambda: client)
        try:
            receipt = asyncio.run(handler.prepare_flower("req", preparation, 10))
            assert receipt.worker_id == "worker1"
            assert list(receipt.roles) == ["validation"]
            folder = tmp_path / str(preparation.context_id)
            manifest = json.loads((folder / "manifest.json").read_text())
            assert manifest["rows"] == {"validation": 10}
            assert (
                manifest["metadata"] == preparation.model_dump(mode="json")["metadata"]
            )
            assert not (folder / "training.arrow").exists()
            table = pa.ipc.open_file(str(folder / "validation.arrow")).read_all()
            assert sorted(table["x"].to_pylist()) == list(range(10, 20))

            preparation.context_id = uuid4()
            preparation.inputdata.filters["value"] = 10
            with pytest.raises(InsufficientDataError):
                asyncio.run(handler.prepare_flower("req", preparation, 10))
            assert not (tmp_path / str(preparation.context_id)).exists()
        finally:
            client.close()
            server.stop(0).wait()


@pytest.mark.parametrize("levels", [None, {}, {7: "First", 2: "Second"}])
def test_cde_json_preserves_level_order_and_integer_codes(levels):
    cde = CommonDataElement(code="x", label="X", type="ordinal", enumerations=levels)
    assert cde.model_dump()["enumerations"] == levels
    expected = (
        None
        if levels is None
        else [{"code": code, "label": label} for code, label in levels.items()]
    )
    assert cde.model_dump(mode="json")["enumerations"] == expected
    assert CommonDataElement.model_validate_json(cde.model_dump_json()) == cde


@pytest.mark.parametrize(
    "strategy,expected",
    [
        ("drop", None),
        ("constant", (7, 7)),
        ("mean", (2, 102)),
        ("median", (1, 101)),
        ("most_frequent", (1, 101)),
    ],
)
def test_role_specific_preprocessing(
    monkeypatch, tmp_path, preparation, strategy, expected
):
    monkeypatch.setattr(config.flower, "scratch_root", tmp_path)
    monkeypatch.setattr(config, "identifier", "worker")
    monkeypatch.setattr(config.privacy, "minimum_row_count", 3)
    path = str(tmp_path / "worker.db")
    monkeypatch.setattr(config.duckdb, "path", path)
    with duckdb.connect(path) as db:
        db.execute(
            "CREATE TABLE m_1__primary_data AS SELECT dataset, "
            "CASE WHEN i IS NULL THEN NULL ELSE (dataset-13)*100+i END AS x, "
            "0 AS y FROM (VALUES (13), (14)) t(dataset) "
            "CROSS JOIN (VALUES (1), (1), (4), (NULL)) r(i)"
        )
    preparation.inputdata.datasets = [13]
    preparation.inputdata.filters = None
    params = {"strategies": {"x": strategy, "y": "drop"}}
    if strategy == "constant":
        params["fill_values"] = {"x": 7}
    if strategy in ("mean", "median"):
        preparation.metadata["x"] = CommonDataElement(
            code="x", label="X", type="continuous"
        )
    preparation.preprocessing = [
        {
            "name": "missing_values_handler",
            "variables": ["x", "y"],
            "parameters": params,
        }
    ]
    prepare_flower("req", preparation)
    folder = tmp_path / str(preparation.context_id)
    for i, role in enumerate(["training", "validation"]):
        table = pa.ipc.open_file(str(folder / f"{role}.arrow")).read_all()
        values = [i * 100 + x for x in (1, 1, 4)]
        if expected:
            values.append(expected[i])
        assert sorted(table["x"].to_pylist()) == sorted(values)
    if strategy == "drop":
        monkeypatch.setattr(config.privacy, "minimum_row_count", 4)
        preparation.context_id = uuid4()
        with pytest.raises(InsufficientDataError):
            prepare_flower("req", preparation)
        assert not (tmp_path / str(preparation.context_id)).exists()


def test_generated_feature_export(monkeypatch, tmp_path, preparation):
    monkeypatch.setattr(config.flower, "scratch_root", tmp_path)
    monkeypatch.setattr(config, "identifier", "worker")
    monkeypatch.setattr(config.privacy, "minimum_row_count", 3)
    path = str(tmp_path / "worker.db")
    monkeypatch.setattr(config.duckdb, "path", path)
    with duckdb.connect(path) as db:
        db.execute(
            "CREATE TABLE m_1__primary_data AS SELECT 13 AS dataset, "
            "i*i AS x, i%2 AS y FROM range(4) r(i)"
        )
    preparation.inputdata.datasets = [13]
    preparation.inputdata.validation_datasets = None
    preparation.inputdata.filters = None
    preparation.algorithm = {"name": "distributed_mean", "y": ["root"]}
    preparation.preprocessing = [
        {
            "name": "missing_values_handler",
            "variables": ["x", "y"],
            "parameters": {"strategies": {"x": "drop", "y": "drop"}},
        },
        {
            "name": "sqrt_transformer",
            "variables": ["x"],
            "parameters": {"new_column_names": ["root"]},
        },
    ]
    preparation.metadata = {
        "root": CommonDataElement(code="root", label="Root", type="continuous")
    }
    prepare_flower("req", preparation)
    folder = tmp_path / str(preparation.context_id)
    assert pa.ipc.open_file(str(folder / "training.arrow")).read_all().to_pydict() == {
        "root": [0.0, 1.0, 2.0, 3.0]
    }
    assert not (folder / "validation.arrow").exists()


def test_manifest_ready_before_first_arrow_write(tmp_path, inputs, monkeypatch):
    context = inputs["context_id"]
    stage = tmp_path / f".stage-{context}"

    def interrupt_write(*args):
        assert not (tmp_path / context).exists()
        assert not (stage / "manifest.tmp").exists()
        manifest = json.loads((stage / "manifest.json").read_bytes())
        assert manifest["context_id"] == context
        assert manifest["expires_at"] == inputs["expires_at"]
        raise OSError("Interrupted Arrow write")

    monkeypatch.setattr(pa.ipc, "new_file", interrupt_write)
    with pytest.raises(OSError, match="Interrupted Arrow write"):
        export_inputs(**inputs)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("prefix", [".stage-", ""])
def test_cleanup_uses_manifest_expiry(tmp_path, inputs, prefix):
    def create_export(deadline, *, mismatch=False):
        context = str(uuid4())
        folder = tmp_path / f"{prefix}{context}"
        folder.mkdir()
        manifest = {
            "context_id": str(uuid4()) if mismatch else context,
            "expires_at": deadline,
        }
        (folder / "manifest.json").write_text(json.dumps(manifest))
        return folder

    past = (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat()
    expired = create_export(past)
    live = create_export(inputs["expires_at"])
    mismatched = create_export(past, mismatch=True)
    export_inputs(**inputs)
    assert not expired.exists()
    assert live.is_dir()
    assert mismatched.is_dir()


def test_invalid_manifest_is_preserved_and_reported(tmp_path, inputs, caplog):
    folder = tmp_path / f".stage-{uuid4()}"
    folder.mkdir()
    (folder / "manifest.json").write_text("{")
    export_inputs(**inputs)
    assert folder.is_dir()
    assert f"Skipping invalid Flower manifest for {folder.name}" in caplog.text


def test_unreadable_manifest_does_not_block_worker(
    tmp_path, inputs, monkeypatch, caplog
):
    folder = tmp_path / str(uuid4())
    folder.mkdir()
    path = folder / "manifest.json"
    read = type(path).read_bytes

    def deny_manifest(self):
        if self == path:
            raise PermissionError()
        return read(self)

    monkeypatch.setattr(type(path), "read_bytes", deny_manifest)
    monkeypatch.setattr(config.flower, "scratch_root", tmp_path)
    monkeypatch.setattr(
        grpc_server.duck_db_csv_loader, "load_all_csvs_from_data_folder", Mock()
    )
    grpc_server.WorkerService()
    assert f"Flower cleanup failed for {folder.name} (PermissionError)" in caplog.text
    export_inputs(**inputs)
    assert folder.is_dir()
    assert (tmp_path / inputs["context_id"] / "manifest.json").is_file()


@pytest.mark.parametrize("startup", [True, False])
def test_cleanup_resumes_after_partial_deletion(tmp_path, monkeypatch, caplog, startup):
    folder = tmp_path / str(uuid4())
    folder.mkdir()
    manifest = {"context_id": folder.name, "expires_at": "2000-01-01T00:00:00+00:00"}
    (folder / "manifest.json").write_text(json.dumps(manifest))
    (folder / "training.arrow").touch()
    pending = tmp_path / f".delete-{folder.name}"
    other = tmp_path / f".delete-{uuid4()}"
    other.mkdir()
    remove = shutil.rmtree

    def fail_one(path):
        if path == pending:
            (path / "manifest.json").unlink(missing_ok=True)
            raise PermissionError()
        remove(path)

    with monkeypatch.context() as patch:
        patch.setattr(shutil, "rmtree", fail_one)
        cleanup_exports(tmp_path)
    assert not folder.exists()
    assert not other.exists()
    assert (pending / "training.arrow").is_file()
    assert f"Flower cleanup failed for {folder.name} (PermissionError)" in caplog.text
    cleanup_exports(tmp_path, startup=startup)
    assert not pending.exists()


def test_sweep_tolerates_concurrent_client_cleanup(tmp_path, monkeypatch):
    folder = tmp_path / str(uuid4())
    folder.mkdir()
    manifest = {"context_id": folder.name, "expires_at": "2000-01-01T00:00:00+00:00"}
    (folder / "manifest.json").write_text(json.dumps(manifest))
    remove = shutil.rmtree

    def finish_before_sweep(path):
        remove(path)
        remove(path)

    monkeypatch.setattr(shutil, "rmtree", finish_before_sweep)
    cleanup_exports(tmp_path)
    assert not folder.exists()


def test_only_startup_cleans_uninitialized_staging(tmp_path, inputs, monkeypatch):
    stage = tmp_path / f".stage-{uuid4()}"
    stage.mkdir()
    (stage / "manifest.tmp").write_text("{")
    published = tmp_path / str(uuid4())
    published.mkdir()
    unrelated = tmp_path / ".stage-unrelated"
    unrelated.mkdir()
    link = tmp_path / f".stage-{uuid4()}"
    link.symlink_to(published, target_is_directory=True)

    export_inputs(**inputs)
    assert stage.is_dir()
    monkeypatch.setattr(config.flower, "scratch_root", tmp_path)
    monkeypatch.setattr(
        grpc_server.duck_db_csv_loader, "load_all_csvs_from_data_folder", Mock()
    )
    grpc_server.WorkerService()
    assert not stage.exists()
    assert unrelated.is_dir()
    assert published.is_dir()
    assert link.is_symlink()
    assert (tmp_path / inputs["context_id"] / "manifest.json").is_file()
