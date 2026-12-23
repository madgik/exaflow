"""Generate disjoint synthetic training and validation cohorts."""

from datetime import datetime
from datetime import timedelta
from datetime import timezone

import numpy as np
import pyarrow as pa
from exaflower.algorithms.utils import Manifest


def cohort(seed, size):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=size)
    groups = rng.choice([1, 2], size=size)
    y = x + (groups == 1) * 0.6 + rng.normal(size=size) * 0.6
    return pa.table({"x": x, "group": groups, "outcome": (y > 0).astype(np.int64)})


def prepare(root, context_id, worker, seed, rows):
    folder = root / str(context_id)
    folder.mkdir(parents=True)
    manifest = Manifest(
        context_id=context_id,
        worker_id=worker,
        rows=rows,
        expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
        minimum_row_count=10,
        algorithm={
            "name": "xgboost",
            "x": ["x", "group"],
            "y": ["outcome"],
            "parameters": {"positive_class": 1},
        },
        metadata={
            "x": {"code": "x", "label": "X", "type": "continuous"},
            "group": {
                "code": "group",
                "label": "Group",
                "type": "nominal",
                "enumerations": [{"code": 1, "label": "A"}, {"code": 2, "label": "B"}],
            },
            "outcome": {
                "code": "outcome",
                "label": "Outcome",
                "type": "binary",
                "enumerations": [
                    {"code": 0, "label": "No"},
                    {"code": 1, "label": "Yes"},
                ],
            },
        },
    )
    for role, size in rows.items():
        table = cohort(seed + (role == "validation"), size)
        with pa.ipc.new_file(str(folder / f"{role}.arrow"), table.schema) as writer:
            writer.write_table(table)
    (folder / "manifest.json").write_text(manifest.model_dump_json())
    return manifest
