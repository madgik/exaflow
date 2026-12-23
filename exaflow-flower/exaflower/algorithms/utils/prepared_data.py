"""Read one worker's role-specific Arrow files from trusted local scratch."""

import shutil
from contextlib import suppress
from datetime import datetime
from datetime import timezone
from pathlib import Path
from uuid import UUID

import numpy as np
import pyarrow as pa
from pydantic import AwareDatetime
from pydantic import ConfigDict
from pydantic import Field
from pydantic import PositiveInt

from exaflower.algorithm_input import AlgorithmInput
from exaflower.algorithm_input import Name
from exaflower.algorithm_input import Role


class Manifest(AlgorithmInput):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    context_id: UUID
    worker_id: Name
    expires_at: AwareDatetime
    rows: dict[Role, PositiveInt] = Field(min_length=1)
    minimum_row_count: PositiveInt


def read_manifest(root: Path, context_id: UUID, worker_id: str) -> Manifest:
    folder = root / str(context_id)
    if folder.is_symlink() or (folder / "manifest.json").is_symlink():
        raise ValueError("Invalid scratch path")
    manifest = Manifest.model_validate_json((folder / "manifest.json").read_bytes())
    if manifest.worker_id != worker_id or manifest.context_id != context_id:
        raise ValueError("Prepared data identity mismatch")
    if manifest.expires_at <= datetime.now(timezone.utc):
        raise ValueError("Prepared data expired")
    return manifest


def delete_data(root: Path, context_id: UUID):
    # The worker can resume deletion even after the manifest is gone.
    with suppress(FileNotFoundError):
        pending = (root / str(context_id)).rename(root / f".delete-{context_id}")
        shutil.rmtree(pending)


def read_data(root: Path, manifest: Manifest, role: Role):
    if role not in manifest.rows:
        raise ValueError("Worker has no data for this role")
    path = root / str(manifest.context_id) / f"{role}.arrow"
    if path.is_symlink():
        raise ValueError("Invalid Arrow path")
    table = pa.ipc.open_file(path).read_all()
    fields = [
        (
            name,
            pa.float64()
            if manifest.metadata[name].type == "continuous"
            else pa.int64(),
        )
        for name in manifest.variables
    ]
    if table.schema != pa.schema(fields) or table.num_rows != manifest.rows[role]:
        raise ValueError("Arrow schema or row count mismatch")
    if any(column.null_count for column in table.columns):
        raise ValueError("Prepared inputs contain missing values")

    for name in manifest.variables:
        values = table[name].to_numpy()
        codes = manifest.metadata[name].codes
        if codes is not None:
            if not np.isin(values, codes).all():
                raise ValueError("Unknown category")
        elif not np.isfinite(values).all():
            raise ValueError("Non-finite model input")
    return table
