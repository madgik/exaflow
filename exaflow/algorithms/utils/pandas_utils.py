from __future__ import annotations

from typing import Any

import pandas as pd

try:  # Optional dependency for workers that load Arrow tables
    import pyarrow as pa
except ImportError:  # pragma: no cover - pyarrow not available
    pa = None  # type: ignore[assignment]


def _nullable_integer_types_mapper(arrow_type):
    """Keep Arrow integers as pandas nullable integer dtypes.

    Integer-coded columns (categorical codes, dataset codes, discrete subject
    identifiers) stay integers even when they contain missing values, instead
    of widening to float. Any other Arrow type keeps the default conversion.
    """
    if pa.types.is_int32(arrow_type):
        return pd.Int32Dtype()
    if pa.types.is_int64(arrow_type):
        return pd.Int64Dtype()
    return None


def convert_to_pandas_dataframe(data: Any) -> pd.DataFrame:
    """
    Return a pandas DataFrame regardless of whether ``data`` is already a DataFrame,
    a PyArrow table, or any object exposing ``to_pandas``.

    Arrow integer columns keep pandas nullable integer dtypes (Int32/Int64),
    so missing values stay ``pd.NA`` without changing the column dtype.
    """
    if isinstance(data, pd.DataFrame):
        return data

    if pa is not None and isinstance(data, pa.Table):
        return data.to_pandas(types_mapper=_nullable_integer_types_mapper)

    to_pandas = getattr(data, "to_pandas", None)
    if callable(to_pandas):
        df = to_pandas()
        if isinstance(df, pd.DataFrame):
            return df

    # Fallback: best-effort DataFrame construction
    return pd.DataFrame(data)
