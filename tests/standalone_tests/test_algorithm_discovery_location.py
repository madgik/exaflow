"""Algorithm discovery does not depend on the process working directory.

The default folders are resolved from the installed package, and a folder
that does not exist is an error instead of an empty algorithm catalogue.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import exaflow

REPO_ROOT = Path(exaflow.__file__).resolve().parents[1]
FLOWER_ROOT = REPO_ROOT / "exaflow-flower/exaflower/algorithms"
FOLDER_ENV_VARIABLES = (
    "EXAREME3_ALGORITHM_FOLDERS",
    "FLOWER_ALGORITHM_FOLDERS",
    "EXAFLOW_CONTROLLER_CONFIG_FILE",
)
REPORT_CODE = """
import json
import exaflow
from exaflow.controller.services.specifications import specifications

print(json.dumps({
    "algorithms": sorted(exaflow.exareme3_algorithm_classes),
    "steps": sorted(exaflow.exareme3_preprocessing_step_classes),
    "exareme3_folders": exaflow.EXAREME3_ALGORITHM_FOLDERS,
    "flower": [name for name, spec in specifications.enabled_algorithms.items()
               if spec.type.value == "flower"],
}))
"""


def _discover_from(working_directory: Path, **overrides) -> dict:
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in FOLDER_ENV_VARIABLES
    }
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["FLOWER_ENABLED"] = "true"
    env.update(overrides)
    output = subprocess.check_output(
        [sys.executable, "-c", REPORT_CODE],
        cwd=working_directory,
        env=env,
        text=True,
    )
    return json.loads(output.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def discovered_elsewhere(tmp_path_factory):
    return _discover_from(tmp_path_factory.mktemp("other_working_directory"))


def test_algorithms_are_discovered_from_another_working_directory(
    discovered_elsewhere,
):
    assert "describe" in discovered_elsewhere["algorithms"]
    assert "missing_values_handler" in discovered_elsewhere["steps"]
    assert "xgboost" in discovered_elsewhere["flower"]


def test_default_folders_point_into_the_package(discovered_elsewhere):
    package_algorithms = REPO_ROOT / "exaflow" / "algorithms"

    assert discovered_elsewhere["exareme3_folders"] == str(
        package_algorithms / "exareme3"
    )


def test_missing_algorithm_folder_is_an_error(tmp_path):
    missing = tmp_path / "missing_folder"

    with pytest.raises(FileNotFoundError, match="missing_folder"):
        exaflow.import_algorithm_modules(str(missing))


def test_folder_list_ignores_spaces_and_empty_entries(tmp_path):
    (tmp_path / "plain_module.py").write_text("VALUE = 1\n", encoding="utf-8")

    modules = exaflow.import_algorithm_modules(f" {tmp_path} , ")

    assert modules["plain_module"].VALUE == 1


def _write_flower_spec(path, **updates):
    spec = json.loads((FLOWER_ROOT / "xgboost/xgboost.json").read_text())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**spec, **updates}))


def test_flower_discovers_only_json_in_configured_folders_once(tmp_path):
    nested = tmp_path / "first/nested"
    _write_flower_spec(nested / "model.json", name="first")
    _write_flower_spec(nested / "hidden.json", name="disabled", enabled=False)
    _write_flower_spec(tmp_path / "second/model.json", name="second")
    (nested / "app.py").write_text("raise AssertionError('unexpected import')")

    report = _discover_from(
        tmp_path, FLOWER_ALGORITHM_FOLDERS=" first, , first/nested, second, "
    )
    assert report["flower"] == ["first", "second"]


def test_disabled_flower_skips_folder_validation(tmp_path):
    report = _discover_from(
        tmp_path, FLOWER_ENABLED="false", FLOWER_ALGORITHM_FOLDERS="missing"
    )
    assert report["flower"] == []


@pytest.mark.parametrize(
    "updates, error, match",
    [
        (None, FileNotFoundError, "custom"),
        ({}, ValueError, "Invalid Flower specification.*spec.json"),
        ({"type": "exareme3"}, ValueError, "Expected type 'flower'"),
        ({"components": ["AGGREGATION_SERVER"]}, ValueError, "no components"),
        ({"name": "describe"}, ValueError, "Duplicate spec 'describe'"),
        ({"name": "xgboost"}, ValueError, "Duplicate spec 'xgboost'"),
    ],
)
def test_flower_rejects_bad_catalog(tmp_path, monkeypatch, updates, error, match):
    from exaflow.controller.services import specifications as catalog

    custom = tmp_path / "custom"
    if updates is not None:
        custom.mkdir()
        if updates:
            _write_flower_spec(custom / "spec.json", **updates)
        else:
            (custom / "spec.json").write_text("{")
    monkeypatch.setattr(catalog, "FLOWER_ALGORITHM_FOLDERS", f"{FLOWER_ROOT},{custom}")
    monkeypatch.setattr(
        catalog, "flower", catalog.flower.model_copy(update={"enabled": True})
    )
    with pytest.raises(error, match=match):
        catalog.Specifications()
