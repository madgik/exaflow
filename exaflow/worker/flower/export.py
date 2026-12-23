"""Atomic Arrow IPC handoff to the local Flower sidecar."""

import json
import logging
import shutil
from contextlib import suppress
from datetime import datetime
from datetime import timezone
from uuid import UUID

import numpy as np
import pyarrow as pa

from exaflow.datatypes import CATEGORICAL_STAT_TYPES
from exaflow.datatypes import StatType
from exaflow.worker_communication import BadUserInput
from exaflow.worker_communication import InsufficientDataError

LOGGER = logging.getLogger(__name__)
STAGE_PREFIX = ".stage-"
DELETE_PREFIX = ".delete-"


def _model_table(frame, algorithm, metadata):
    arrays = {}
    for name in (algorithm.get("x") or []) + (algorithm.get("y") or []):
        cde = metadata[name]
        stat_type = StatType(cde["type"])
        values = frame[name]
        if values.isna().any():
            raise BadUserInput("Flower requires complete data.")
        if stat_type in CATEGORICAL_STAT_TYPES:
            codes = [item["code"] for item in cde["enumerations"]]
            if not values.isin(codes).all():
                raise BadUserInput("Unknown categorical code.")
        elif not np.isfinite(values).all():
            raise BadUserInput("Non-finite Flower input.")
        dtype = pa.float64() if stat_type == StatType.CONTINUOUS else pa.int64()
        arrays[name] = pa.array(values, type=dtype)
    return pa.table(arrays)


def cleanup_exports(root, *, startup=False):
    now = datetime.now(timezone.utc)
    for folder in root.iterdir():
        try:
            _cleanup_export(folder, now, startup)
        except FileNotFoundError:
            # A concurrent sweep or ClientApp can remove the directory first.
            continue
        except OSError as exc:
            LOGGER.warning(
                "Flower cleanup failed for %s (%s). Retrying next sweep.",
                folder.name,
                type(exc).__name__,
            )


def _cleanup_export(folder, now, startup):
    if folder.is_symlink() or not folder.is_dir():
        return
    staging = folder.name.startswith(STAGE_PREFIX)
    prefix = STAGE_PREFIX if staging else DELETE_PREFIX
    context = folder.name.removeprefix(prefix)
    try:
        if str(UUID(context)) != context:
            return
    except ValueError:
        return
    if folder.name.startswith(DELETE_PREFIX):
        shutil.rmtree(folder)
        return

    path = folder / "manifest.json"
    if path.is_symlink():
        return
    try:
        manifest = json.loads(path.read_bytes())
        remove = (
            manifest["context_id"] == context
            and datetime.fromisoformat(manifest["expires_at"]) <= now
        )
    except FileNotFoundError:
        # At startup no writer can still be creating the manifest.
        remove = startup and staging
    except (ValueError, KeyError, TypeError):
        LOGGER.warning("Skipping invalid Flower manifest for %s", folder.name)
        return
    if remove:
        pending = folder.rename(folder.with_name(f"{DELETE_PREFIX}{context}"))
        shutil.rmtree(pending)


def export_inputs(frames, config, context_id, algorithm, metadata, expires_at):
    root = config.flower.scratch_root
    context = str(UUID(context_id))
    now = datetime.now(timezone.utc)
    deadline = datetime.fromisoformat(expires_at)
    if deadline <= now:
        raise BadUserInput("Flower preparation deadline expired.")
    # Preprocessing can drop rows after its last minimum-row check.
    rows = {role: len(frame) for role, frame in frames.items()}
    minimum = config.privacy.minimum_row_count
    if any(count < minimum for count in rows.values()):
        raise InsufficientDataError("Insufficient rows after data preparation.")
    selected = {
        name: metadata[name].model_dump(mode="json")
        for name in (algorithm.get("x") or []) + (algorithm.get("y") or [])
    }
    manifest = {
        "worker_id": config.identifier,
        "rows": rows,
        "algorithm": algorithm,
        "metadata": selected,
        "context_id": context,
        "expires_at": expires_at,
        "minimum_row_count": minimum,
    }
    cleanup_exports(root)
    stage = root / f"{STAGE_PREFIX}{context}"
    stage.mkdir(mode=0o700)
    try:
        pending = stage / "manifest.tmp"
        pending.write_text(json.dumps(manifest))
        pending.rename(stage / "manifest.json")
        for role, frame in frames.items():
            table = _model_table(frame, algorithm, selected)
            path = stage / f"{role}.arrow"
            with pa.ipc.new_file(str(path), table.schema) as writer:
                writer.write_table(table)
        if datetime.now(timezone.utc) >= deadline:
            raise BadUserInput("Flower preparation deadline expired.")
        stage.rename(root / context)
    except BaseException:
        with suppress(FileNotFoundError):
            shutil.rmtree(stage)
        raise
    return {"worker_id": config.identifier, "roles": list(frames)}
