import json
from pathlib import Path

import pytest
from exaflower.registry import discover
from exaflower.registry import installed


def write_spec(root, **updates):
    source = Path(__file__).parent / "apps/distributed_mean/distributed_mean.json"
    target = root / "distributed_mean" / source.name
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps({**json.loads(source.read_text()), **updates}))


def test_discovery_ignores_shared_utilities():
    assert "utils" not in installed()
    assert "xgboost" in installed()


def test_disabled_app_does_not_import_code(tmp_path):
    write_spec(tmp_path, enabled=False)
    assert discover(tmp_path, "absent") == {}


def test_duplicate_ids_across_subpackages(tmp_path):
    write_spec(tmp_path)
    write_spec(tmp_path / "nested")
    with pytest.raises(ValueError, match="duplicate"):
        discover(tmp_path, "tests.apps")


def test_incomplete_app_fails_discovery(tmp_path):
    write_spec(tmp_path)
    with pytest.raises(ModuleNotFoundError, match="missing_package"):
        discover(tmp_path, "missing_package")


def test_defaults_come_from_discovered_spec(tmp_path):
    write_spec(tmp_path, parameters={"scale": {"default": 2}})
    app = discover(tmp_path, "tests.apps")["distributed_mean"]
    assert app.with_defaults(None) == {"scale": 2}
    assert app.with_defaults({"scale": 0}) == {"scale": 0}
    assert app.with_defaults({"scale": None}) == {"scale": 2}
