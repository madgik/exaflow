"""Real coordinator and Flower apps with local DuckDB workers and in-process RPCs."""

import asyncio
import json
import os
import shutil
import socket
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import duckdb
import pytest
from invoke import Context

import tasks
from exaflow import AttrDict
from exaflow.controller.services import algorithm_execution_strategy_factory as factory
from exaflow.controller.services import analysis_service
from exaflow.controller.services import specifications as catalog
from exaflow.controller.services.api.analysis_request_dtos import AnalysisRequestDTO
from exaflow.controller.services.flower import client
from exaflow.controller.services.flower import strategy
from exaflow.controller.services.worker_landscape_aggregator.worker_landscape_aggregator import (
    dataset_codes,
)
from exaflow.protos.worker import worker_pb2
from exaflow.worker import _ensure_flower_config
from exaflow.worker import config
from exaflow.worker.flower.flower_service import prepare_flower
from exaflow.worker.utils.duck_db_csv_loader import _collect_all_variables
from exaflow.worker.utils.duck_db_csv_loader import _reformat_metadata
from exaflow.worker_communication import CommonDataElement
from exaflow.worker_communication import FlowerPreparation

ROOT = Path(__file__).resolve().parents[2]
FLOWER = ROOT / "exaflow-flower"
WORKERS = {"worker1": ["EDSD_1", "EDSD_3"], "worker2": ["EDSD_2", "EDSD_4"]}


@pytest.fixture
def coordinator(tmp_path, monkeypatch):
    if not os.getenv("FLOWER_LOCAL_TEST"):
        pytest.skip("Set FLOWER_LOCAL_TEST=1 after syncing both environments")
    project = tmp_path / "project"
    shutil.copytree(
        FLOWER,
        project,
        ignore=shutil.ignore_patterns(".venv", "__pycache__", "*.fab", ".pytest_cache"),
    )
    shutil.copytree(
        project / "tests/apps/distributed_mean",
        project / "exaflower/algorithms/distributed_mean",
    )
    monkeypatch.setattr(tasks, "FLOWER_DIR", project)
    monkeypatch.setattr(tasks, "DEPLOYMENT_CONFIG_FILE", tmp_path / "deployment.toml")
    monkeypatch.setattr(
        tasks, "FLOWER_CONFIG_FILE", tmp_path / "flower" / "coordinator.toml"
    )
    monkeypatch.setattr(tasks, "WORKERS_CONFIG_DIR", tmp_path / "workers")
    monkeypatch.setattr(tasks, "CONTROLLER_CONFIG_DIR", tmp_path / "controller")
    monkeypatch.setattr(
        tasks, "CONTROLLER_WORKERS_CONFIG_FILE", tmp_path / "workers.json"
    )

    deployment = tasks.toml.load(ROOT / ".deployment.sample.toml")
    deployment["aggregation_server"]["enabled"] = False
    flower = deployment["flower"]
    flower.update(enabled=True, scratch_root=str(tmp_path))
    sockets = [socket.socket() for _ in range(5)]
    try:
        for sock in sockets:
            sock.bind(("127.0.0.1", 0))
        port, link, *nodes = [sock.getsockname()[1] for sock in sockets]
    finally:
        for sock in sockets:
            sock.close()
    flower["coordinator"].update(port=port, poll_interval=1, message_timeout=75)
    flower["superlink"]["port"] = link
    deployment["workers"] = [
        {"id": worker, "grpc_port": 5671 + i, "supernode_port": nodes[i]}
        for i, worker in enumerate([*WORKERS, "unused"])
    ]
    tasks.DEPLOYMENT_CONFIG_FILE.write_text(tasks.toml.dumps(deployment))
    ctx = Context()
    tasks.create_configs(ctx)
    tasks.start_flower(ctx)
    try:
        controller = tasks.toml.load(tasks.CONTROLLER_CONFIG_DIR / "controller.toml")
        yield controller["flower"]["coordinator_url"]
    finally:
        tasks.kill_flower(ctx)


def test_local_execution(coordinator, monkeypatch, tmp_path):
    settings = catalog.flower.model_copy(
        update={"enabled": True, "coordinator_url": coordinator, "timeout": 180}
    )
    monkeypatch.setattr(catalog, "flower", settings)
    for module in (client, strategy):
        monkeypatch.setattr(module, "settings", settings)
    asyncio.run(client.reset())
    monkeypatch.setattr(
        catalog,
        "FLOWER_ALGORITHM_FOLDERS",
        str(tmp_path / "project/exaflower/algorithms"),
    )
    for name, spec in catalog.Specifications().enabled_algorithms.items():
        if spec.type == catalog.AlgorithmType.FLOWER:
            monkeypatch.setitem(catalog.specifications.enabled_algorithms, name, spec)
    case = json.loads(
        (ROOT / "tests/prod_env_tests/expected/xgboost_expected.json").read_text()
    )["test_cases"][0]
    payload = case["input"]
    variables = payload["inputdata"]["variables"]
    payload["preprocessing"] = [
        {
            "name": "missing_values_handler",
            "variables": variables,
            "parameters": {"strategies": dict.fromkeys(variables, "drop")},
        }
    ]
    request = AnalysisRequestDTO.model_validate(payload)
    landscape = Mock()
    landscape.get_all_available_datasets_per_data_model.return_value = {
        "dementia:0.1": sum(WORKERS.values(), [])
    }
    landscape.get_worker_specific_datasets.side_effect = lambda w, m, ds: [
        d for d in ds if d in WORKERS[w]
    ]
    directory = ROOT / "tests/test_data/dementia_v_0_1"
    metadata = json.loads((directory / "CDEsMetadata.json").read_text())
    cdes = {
        item["code"]: CommonDataElement.model_validate(_reformat_metadata(item))
        for item in _collect_all_variables(metadata)
        if item["code"] in [*request.inputdata.variables, "dataset"]
    }
    landscape.get_cdes.return_value = cdes
    landscape.get_dataset_codes.side_effect = lambda model, labels: dataset_codes(
        cdes, labels
    )
    training_codes = [
        code
        for code, label in cdes["dataset"].enumerations.items()
        if label in request.inputdata.datasets
    ]
    monkeypatch.setattr(
        analysis_service, "get_worker_landscape_aggregator", lambda: landscape
    )
    controller = Mock(worker_landscape_aggregator=landscape, task_timeout=60)
    monkeypatch.setattr(factory, "get_controller", lambda: controller)

    async def invoke(worker, flower_config, request_id, preparation, timeout):
        with monkeypatch.context() as patch:
            patch.setattr(config, "identifier", worker, raising=False)
            patch.setattr(config, "flower", flower_config)
            patch.setattr(config.duckdb, "path", str(tmp_path / f"{worker}.db"))
            args = FlowerPreparation.model_validate_json(preparation.model_dump_json())
            return worker_pb2.PrepareFlowerResponse(**prepare_flower(request_id, args))

    handlers = []
    total = count = 0
    for worker, datasets in WORKERS.items():
        paths = [
            str(directory / f"edsd{d.removeprefix('EDSD_')}.csv") for d in datasets
        ]
        with duckdb.connect(str(tmp_path / f"{worker}.db")) as db:
            db.execute(
                "CREATE TABLE dementia_0_1__primary_data AS SELECT dataset, gender, lefthippocampus, righthippocampus FROM read_csv_auto(?)",
                [paths],
            )
            subtotal, n = db.execute(
                "SELECT sum(lefthippocampus), count(*) FROM dementia_0_1__primary_data "
                "WHERE dataset IN (SELECT unnest(?))",
                [training_codes],
            ).fetchone()
            total += subtotal
            count += n
        worker_config = AttrDict(tasks._load_worker_config(worker))
        _ensure_flower_config(worker_config)
        handlers.append(
            SimpleNamespace(
                worker_id=worker,
                prepare_flower=partial(invoke, worker, worker_config.flower),
            )
        )
    controller.get_worker_tasks_handlers.return_value = handlers
    actual = json.loads(asyncio.run(analysis_service.run_analysis(request)))
    for worker in WORKERS:
        assert not list((tmp_path / worker).glob("*/manifest.json"))
    expected = case["output"]
    for key in ("n_train", "n_evaluation", "rounds_completed", "log_loss"):
        assert actual[key] == pytest.approx(expected[key], abs=1e-6)
    assert [row["worker_id"] for row in actual["evaluation_by_worker"]] == list(WORKERS)
    for row, metrics in zip(
        actual["evaluation_by_worker"], expected["evaluation_by_worker"], strict=True
    ):
        assert "auc_unavailable_reason" not in row
        for key, value in metrics.items():
            assert row[key] == pytest.approx(value, abs=1e-6)

    mean = AnalysisRequestDTO.model_validate(
        {
            "inputdata": {
                "data_model": "dementia:0.1",
                "datasets": ["EDSD_1", "EDSD_2"],
                "variables": ["lefthippocampus"],
            },
            "algorithm": {"name": "distributed_mean", "y": ["lefthippocampus"]},
        }
    )
    actual = json.loads(asyncio.run(analysis_service.run_analysis(mean)))
    assert actual == {"mean": pytest.approx(total / count), "count": count}
    for worker in WORKERS:
        assert not list((tmp_path / worker).glob("*/manifest.json"))
