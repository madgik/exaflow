import shutil
from datetime import datetime
from datetime import timezone
from uuid import uuid4

import numpy as np
import pyarrow as pa
import pytest
from exaflower.algorithms.utils import Manifest
from exaflower.algorithms.utils import delete_data
from exaflower.algorithms.utils import read_data
from exaflower.algorithms.utils import read_manifest
from exaflower.algorithms.xgboost.client_app import encode

from tests.fixtures import cohort
from tests.fixtures import prepare


@pytest.fixture
def prepared(tmp_path):
    return prepare(tmp_path, uuid4(), "worker", 10, {"training": 100})


def test_finish_marks_directory_before_removing_files(tmp_path, prepared, monkeypatch):
    folder = tmp_path / str(prepared.context_id)
    pending = tmp_path / f".delete-{prepared.context_id}"

    def interrupt(path):
        assert path == pending
        assert not folder.exists()
        (path / "manifest.json").unlink()
        raise OSError("interrupted deletion")

    monkeypatch.setattr(shutil, "rmtree", interrupt)
    with pytest.raises(OSError, match="interrupted deletion"):
        delete_data(tmp_path, prepared.context_id)
    assert (pending / "training.arrow").is_file()


def test_finish_tolerates_concurrent_deletion(tmp_path, prepared):
    delete_data(tmp_path, prepared.context_id)
    delete_data(tmp_path, prepared.context_id)
    assert not list(tmp_path.iterdir())


def test_encoding_and_roles(tmp_path, prepared):
    manifest = read_manifest(tmp_path, prepared.context_id, "worker")
    x, y = encode(
        read_data(tmp_path, manifest, "training"),
        manifest.algorithm,
        manifest.metadata,
        1,
    )
    assert x.shape == (100, 3)
    table = cohort(10, 100)
    np.testing.assert_array_equal(x[:, 1], table["group"].to_numpy() == 1)
    np.testing.assert_array_equal(x[:, 2], table["group"].to_numpy() == 2)
    np.testing.assert_array_equal(y, table["outcome"].to_numpy() == 1)
    with pytest.raises(ValueError, match="role"):
        read_data(tmp_path, manifest, "validation")


def test_ordered_inputs_and_outputs(prepared):
    payload = prepared.model_dump()
    assert "columns" not in payload
    payload["algorithm"].update(x=["group", "x"], y=["rank", "outcome"])
    payload["metadata"]["rank"] = {
        "code": "rank",
        "label": "Rank",
        "type": "ordinal",
        "enumerations": [{"code": 0, "label": "Low"}, {"code": 1, "label": "High"}],
    }
    manifest = Manifest.model_validate(payload)
    assert manifest.variables == ["group", "x", "rank", "outcome"]
    assert manifest.metadata["rank"].codes == [0, 1]
    signature = manifest.schema_signature()
    payload["algorithm"]["x"].reverse()
    assert Manifest.model_validate(payload).schema_signature() != signature


@pytest.mark.parametrize("change", ["missing", "wrong_code", "duplicate", "text_code"])
def test_invalid_manifest_metadata(prepared, change):
    payload = prepared.model_dump()
    metadata = payload["metadata"]
    if change == "missing":
        del metadata["x"]
    elif change == "wrong_code":
        metadata["x"]["code"] = "other"
    elif change == "duplicate":
        payload["algorithm"]["x"].append("x")
    else:
        metadata["group"]["enumerations"][0]["code"] = "1"
    with pytest.raises(ValueError):
        Manifest.model_validate(payload)


@pytest.mark.parametrize("change", ["expired", "context", "worker"])
def test_reject_invalid_identity_or_expiry(tmp_path, prepared, change):
    context_id = prepared.context_id
    if change == "expired":
        prepared.expires_at = datetime(2000, 1, 1, tzinfo=timezone.utc)
    elif change == "context":
        prepared.context_id = uuid4()
    else:
        prepared.worker_id = "other"
    (tmp_path / str(context_id) / "manifest.json").write_text(
        prepared.model_dump_json()
    )
    with pytest.raises(ValueError, match="expired|identity"):
        read_manifest(tmp_path, context_id, "worker")


@pytest.mark.parametrize(
    "change", ["count", "order", "unknown", "null", "category", "extra"]
)
def test_bad_files(tmp_path, prepared, change):
    table = cohort(10, 100)
    if change == "count":
        table = table.slice(1)
    elif change == "order":
        table = table.select(["group", "x", "outcome"])
    elif change == "extra":
        table = table.append_column("dataset", pa.array([1] * 100))
    elif change == "category":
        table = table.set_column(1, "group", pa.array([3] * 100))
    else:
        table = table.set_column(
            2,
            "outcome",
            pa.array([None if change == "null" else 2] * 100, type=pa.int64()),
        )
    path = tmp_path / str(prepared.context_id) / "training.arrow"
    with pa.ipc.new_file(str(path), table.schema) as writer:
        writer.write_table(table)
    with pytest.raises(ValueError):
        read_data(tmp_path, prepared, "training")
