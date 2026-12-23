import json
import tomllib
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
import xgboost as xgb
from exaflower.algorithms.utils import exchange
from exaflower.algorithms.utils import load_data
from exaflower.algorithms.xgboost.client_app import evaluate_local
from exaflower.algorithms.xgboost.client_app import train_local
from exaflower.algorithms.xgboost.server_app import execute as execute_xgboost
from exaflower.algorithms.xgboost.server_app import result
from exaflower.client_app import app
from exaflower.registry import Run
from exaflower.registry import resolve
from exaflower.server_app import execute
from flwr.app import Context
from flwr.app import RecordDict

from tests.fixtures import prepare
from tests.reference import verify_result

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["flwr"]["app"][
    "config"
]


@pytest.fixture(autouse=True)
def flower_process_identity(monkeypatch):
    monkeypatch.setattr(
        "flwr.app.message.message.TaskIdentity",
        SimpleNamespace(run_id=1, node_id=0, task_id=1),
    )


class LocalGrid:
    """Deliver real Flower messages in reverse order to exercise deterministic merging."""

    def __init__(self, root, roles):
        self.config = {
            **DEFAULTS,
            "message-timeout": 45,
            "context-id": str(uuid4()),
            "roles": json.dumps({w: list(rows) for w, rows in roles.items()}),
            "algorithm": "xgboost",
            "parameters": json.dumps(
                resolve("xgboost").with_defaults(
                    {"positive_class": 1, "num_rounds": 2, "local_rounds": 2}
                )
            ),
        }
        self.run = Run.model_validate(self.config)
        self.nodes = {}
        self.actions = []
        self.tree_counts = []
        for i, (worker, rows) in enumerate(roles.items(), 1):
            folder = root / worker
            prepare(folder, self.run.context_id, worker, 10 * i, rows)
            self.nodes[i] = Context(
                run_id=1,
                node_id=i,
                state=RecordDict(),
                run_config=self.config,
                node_config={"worker-id": worker, "scratch-root": str(folder)},
            )

    def get_node_ids(self):
        return self.nodes.keys()

    def send_and_receive(self, messages, *, timeout):
        assert timeout == self.run.message_timeout
        for message in reversed(messages):
            assert message.metadata.ttl == timeout
            node = message.metadata.dst_node_id
            action = message.metadata.message_type
            self.actions.append((node, action))
            if action == "evaluate":
                model = xgb.Booster(params={"nthread": 1})
                model.load_model(bytearray(message.content["data"]["model"]))
                self.tree_counts.append(model.num_boosted_rounds())
            yield app(message, self.nodes[node])


def test_load_data_uses_selected_role_and_resolved_parameters(tmp_path):
    grid = LocalGrid(tmp_path, {"a": {"training": 40, "validation": 20}})
    info = exchange(grid, "query", {1: {}}, grid.run.message_timeout)[1]
    message = SimpleNamespace(content={"data": info})
    table, manifest, parameters = load_data(grid.nodes[1], message, "validation")
    assert table.num_rows == 20
    assert manifest.worker_id == "a"
    assert manifest.algorithm.parameters == {"positive_class": 1}
    assert parameters == grid.run.parameters


def test_multiple_local_rounds(tmp_path):
    grid = LocalGrid(
        tmp_path,
        {
            "worker1": {"training": 100, "validation": 40},
            "worker2": {"training": 200, "validation": 80},
        },
    )
    output = execute(grid, grid.run)["result"]
    assert grid.tree_counts == [8, 8]
    verify_result(output, 2, 2)


def test_separate_roles(tmp_path):
    grid = LocalGrid(tmp_path, {"a": {"validation": 30}, "b": {"training": 75}})
    output = execute(grid, grid.run)["result"]
    assert output["n_train"] == 75
    assert output["n_evaluation"] == 30
    assert (1, "train") not in grid.actions
    assert (2, "evaluate") not in grid.actions
    assert grid.tree_counts == [4]


def test_single_class(tmp_path):
    grid = LocalGrid(tmp_path, {"a": {"training": 40}})
    data = np.ones((40, 2)), np.ones(40)
    tree = train_local(data, b"", grid.run.parameters, 2.5)[0]
    metrics = evaluate_local(data, tree)
    counts = {"a": {"training": 40, "validation": 40}}
    output = result(counts, 1, {"a": metrics})
    entry = output.model_dump(mode="json", exclude_unset=True)["evaluation_by_worker"][
        0
    ]
    assert entry["auc"] is None
    assert entry["auc_unavailable_reason"] == "single_class"
    assert np.isfinite(output.log_loss)


def test_wrong_evaluation_count():
    counts = {"a": {"training": 40}, "b": {"validation": 30}}
    metrics = {"b": {"n_evaluation": 29, "log_loss": 0.3, "auc": 0.8}}
    with pytest.raises(ValueError, match="Evaluation row count"):
        result(counts, 1, metrics)


def test_missing_local_tree():
    def send(action, role, **payload):
        return {"a": {"trees": []}}

    with pytest.raises(ValueError, match="number of local trees"):
        execute_xgboost(
            send, {"a": {"training": 40}}, {"num_rounds": 1, "local_rounds": 1}
        )


def test_schema_mismatch(tmp_path):
    grid = LocalGrid(tmp_path, {"a": {"training": 80}, "b": {"validation": 40}})
    path = tmp_path / "b" / str(grid.run.context_id) / "manifest.json"
    payload = json.loads(path.read_text())
    payload["metadata"]["group"]["enumerations"].reverse()
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="Inconsistent"):
        execute(grid, grid.run)
    assert all(action == "query" for _, action in grid.actions)


def test_no_resubmission_on_timeout(tmp_path, monkeypatch):
    grid = LocalGrid(tmp_path, {"a": {"training": 60, "validation": 20}})
    calls = []

    def timeout(messages, **kwargs):
        calls.append(messages)
        return []

    monkeypatch.setattr(grid, "send_and_receive", timeout)
    with pytest.raises(TimeoutError):
        execute(grid, grid.run)
    assert len(calls) == 1


def test_spec_and_cpu_lock():
    spec = json.loads((ROOT / "exaflower/algorithms/xgboost/xgboost.json").read_text())
    assert spec["type"] == "flower" and spec["enabled"]
    for key, param in spec["parameters"].items():
        if not param["required"]:
            assert param["default"] == resolve("xgboost").defaults[key]
    packages = {
        p["name"] for p in tomllib.loads((ROOT / "uv.lock").read_text())["package"]
    }
    assert "xgboost-cpu" in packages
    assert "xgboost" not in packages
    assert not any(name.startswith(("nvidia-", "cuda-")) for name in packages)
    assert not xgb.build_info()["USE_CUDA"]
