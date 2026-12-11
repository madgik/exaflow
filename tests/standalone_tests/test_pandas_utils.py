import pandas as pd
import pyarrow as pa

from exaflow.algorithms.utils.pandas_utils import convert_to_pandas_dataframe


def test_arrow_int32_with_nulls_keeps_nullable_integer_dtype():
    table = pa.table(
        {
            "code": pa.array([1, 2, None], type=pa.int32()),
            "score": pa.array([1.5, None, 3.0]),
        }
    )

    data = convert_to_pandas_dataframe(table)

    assert pd.api.types.is_integer_dtype(data["code"])
    assert data["code"].tolist() == [1, 2, pd.NA]
    # Non-integer Arrow types keep the default conversion (float64).
    assert data["score"].dtype == "float64"


def test_arrow_int64_with_nulls_keeps_nullable_integer_dtype():
    table = pa.table({"subjectid": pa.array([1, None], type=pa.int64())})

    data = convert_to_pandas_dataframe(table)

    assert pd.api.types.is_integer_dtype(data["subjectid"])
    assert data["subjectid"].tolist() == [1, pd.NA]


def test_arrow_text_columns_keep_their_default_conversion():
    table = pa.table(
        {
            "derived": pa.array(["a", None], type=pa.string()),
            "flag": pa.array([True, False]),
        }
    )

    data = convert_to_pandas_dataframe(table)

    assert data["derived"].tolist() == ["a", None]
    assert data["flag"].tolist() == [True, False]


def test_dataframe_passes_through_unchanged():
    frame = pd.DataFrame({"x": [1, 2]})

    assert convert_to_pandas_dataframe(frame) is frame


def test_convertible_object_uses_to_pandas():
    class _Convertible:
        def to_pandas(self):
            return pd.DataFrame({"x": [3]})

    assert convert_to_pandas_dataframe(_Convertible())["x"].tolist() == [3]
