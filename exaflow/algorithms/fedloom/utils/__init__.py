from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa

from exaflow.algorithms.fedloom.exceptions import FedErrorReason
from exaflow.algorithms.fedloom.exceptions import FedValueError


def sort_levels(levels):
    """Sort categorical levels by numeric code when canonical, else by text."""

    def key(level):
        text = str(level)
        try:
            number = int(text)
        except ValueError:
            return (1, 0, text)
        if str(number) != text:
            return (1, 0, text)
        return (0, number, "")

    return sorted(levels, key=key)


def as_numeric_array(data, *, input_name: str, dtype=float) -> np.ndarray:
    """Preserve existing NumPy numeric conversions with safe input errors."""
    try:
        if isinstance(data, pd.Series) and isinstance(data.dtype, np.dtype):
            return data.to_numpy(dtype=dtype, copy=False)
        return np.asarray(data, dtype=dtype)
    except (TypeError, ValueError, OverflowError):
        raise FedValueError(
            FedErrorReason.NUMERIC_VALUES_REQUIRED,
            input_name=input_name,
        ) from None


def to_numpy(x) -> np.ndarray:
    """Convert input (Arrow Table/Array or list/array) to NumPy array."""
    if isinstance(x, pa.Table):
        # Prefer zero-copy Arrow->NumPy via pandas destruction when possible
        try:
            return x.to_pandas(split_blocks=True, self_destruct=True).to_numpy(
                dtype=float
            )
        except Exception:
            return x.to_pandas().to_numpy(dtype=float)
    if isinstance(x, (pa.Array, pa.ChunkedArray)):
        try:
            return x.to_numpy(zero_copy_only=True)
        except Exception:
            return x.to_numpy(zero_copy_only=False)
    return as_numeric_array(x, input_name="Input")
