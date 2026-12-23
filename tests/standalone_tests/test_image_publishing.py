from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("channel", ["dev_", "staging_", ""])
def test_published_images(channel):
    workflow = ROOT / ".github/workflows" / f"publish_{channel}images.yml"
    job = yaml.safe_load(workflow.read_text())["jobs"]["build_and_push"]
    assert job["strategy"]["fail-fast"] is False
    entries = job["strategy"]["matrix"]["include"]
    assert len(entries) == 4
    assert {row["image"]: row["dockerfile"] for row in entries} == {
        "exaflow_controller": "exaflow/controller/Dockerfile",
        "exaflow_worker": "exaflow/worker/Dockerfile",
        "exaflow_aggregation_server": "exaflow/aggregation_server/Dockerfile",
        "exaflow_flower": "exaflow-flower/Dockerfile",
    }
    assert all((ROOT / row["dockerfile"]).is_file() for row in entries)
    build = next(
        step["with"]
        for step in job["steps"]
        if step.get("uses", "").startswith("docker/build-push-action@")
    )
    assert build["context"] == "."
    assert build["file"] == "${{ matrix.dockerfile }}"
    assert build["push"] is True
    if channel == "dev_":
        assert build["tags"] == "madgik/${{ matrix.image }}:dev"
    elif channel == "staging_":
        assert build["tags"].splitlines() == [
            "madgik/${{ matrix.image }}:${{ github.ref_name }}-${{ github.sha }}",
            "madgik/${{ matrix.image }}:${{ github.ref_name }}",
        ]
    else:
        meta = next(step for step in job["steps"] if step.get("id") == "meta")
        assert meta["with"]["images"].splitlines() == [
            "madgik/${{ matrix.image }}",
            "${{ env.HARBOR_REGISTRY }}/medical-informatics-platform/${{ matrix.image }}",
        ]
        assert build["tags"] == "${{ steps.meta.outputs.tags }}"
        assert build["labels"] == "${{ steps.meta.outputs.labels }}"
