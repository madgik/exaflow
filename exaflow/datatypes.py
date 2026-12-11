from enum import Enum

VARCHAR_SIZE = 500


class CDEType(str, Enum):
    """Variable type of a common data element (CDE)."""

    CONTINUOUS = "continuous"
    DISCRETE = "discrete"
    NOMINAL = "nominal"
    ORDINAL = "ordinal"
    BINARY = "binary"


CATEGORICAL_CDE_TYPES = frozenset({CDEType.NOMINAL, CDEType.ORDINAL, CDEType.BINARY})
# Algorithm input slots that accept any categorical variable list the three
# categorical types in this order; slots that accept numerical variables list
# both numerical types.
CATEGORICAL_CDE_TYPE_ORDER = (CDEType.NOMINAL, CDEType.ORDINAL, CDEType.BINARY)
NUMERICAL_CDE_TYPES = (CDEType.CONTINUOUS, CDEType.DISCRETE)
# Every categorical CDE is stored as an integer: binary declares the codes 0 and
# 1 in that order, nominal and ordinal declare contiguous codes 1..K in
# ascending order, the dataset CDE uses 1..N and visitid is integer coded; the
# enumeration label keeps the readable name. Subject identifiers are discrete
# whole numbers, not categorical codes. Derived categorical columns whose codes
# are text are not integer coded.
_INT32_MIN = -(2**31)
_INT32_MAX = 2**31 - 1


def _enumeration_codes(enumerations):
    if isinstance(enumerations, dict):
        return list(enumerations.keys())
    return [
        item["code"] if isinstance(item, dict) else item for item in enumerations or []
    ]


def is_integer_code(code) -> bool:
    """True for a genuine integer enumeration code, never a bool."""
    return isinstance(code, int) and not isinstance(code, bool)


def is_integer_coded(cde_type, enumerations) -> bool:
    """True when a CDE is an integer code column.

    `enumerations` is the CDE's enumerations (a code->label mapping or a list of
    {"code", "label"} items). Derived categorical columns whose codes are text
    (for example the categorical_column_creator output) are not integer coded.
    """
    if cde_type not in CATEGORICAL_CDE_TYPES:
        return False
    codes = _enumeration_codes(enumerations)
    return bool(codes) and all(is_integer_code(code) for code in codes)


def validate_cde_enumeration_codes(cde_type, enumerations):
    """Enforce the integer coding contract of categorical CDE enumerations.

    Codes must be integers (never bool, never text), unique and within the
    signed 32-bit INTEGER range. `binary` declares exactly [0, 1] in that
    order; `ordinal` declares contiguous codes 1..K in ascending order with
    K >= 2; `nominal` declares codes from 1 upwards. Raises ValueError with a
    readable message.
    """
    cde_type = CDEType(cde_type)
    codes = _enumeration_codes(enumerations)
    if not codes:
        raise ValueError(f"The {cde_type.value} CDE must declare enumerations.")
    if not all(is_integer_code(code) for code in codes):
        raise ValueError(
            f"The {cde_type.value} CDE enumeration codes must be integers, got {codes}."
        )
    if len(set(codes)) != len(codes):
        raise ValueError(
            f"The {cde_type.value} CDE enumeration codes are not unique: {codes}."
        )
    if any(not _INT32_MIN <= code <= _INT32_MAX for code in codes):
        raise ValueError(
            f"The {cde_type.value} CDE enumeration codes must fit the signed "
            f"32-bit INTEGER range: {codes}."
        )
    if cde_type == CDEType.BINARY:
        if codes != [0, 1]:
            raise ValueError(
                "The binary CDE must declare the codes 0 and 1 in that order, "
                f"got {codes}."
            )
    elif cde_type == CDEType.ORDINAL:
        if len(codes) < 2 or codes != list(range(1, len(codes) + 1)):
            raise ValueError(
                "The ordinal CDE must declare contiguous codes 1..K in ascending "
                f"order with K >= 2, got {codes}."
            )
    elif any(code < 1 for code in codes):
        raise ValueError(
            f"The {cde_type.value} CDE enumeration codes must start from 1, "
            f"got {codes}."
        )


class DType(Enum):
    """Members of DType represent data types in any language (python or sql).
    Each member has methods to_py and to_sql to convert its value to a concrete
    type.  There are also class methods from_py and from_sql to construct DType
    members from python/sql concrete types. The entire py2dtype and sql2dtype
    mappings are also provided as class methods for convenience."""

    INT = "INT"
    FLOAT = "FLOAT"
    STR = "STR"
    JSON = "JSON"
    BINARY = "BINARY"

    def to_py(self):
        mapping = self.dtype2py()
        return mapping[self]

    def to_sql(self):
        mapping = self.dtype2sql()
        return mapping[self]

    @classmethod
    def from_py(cls, pytype):
        mapping = cls.py2dtype()
        return mapping[pytype]

    @classmethod
    def from_sql(cls, sql_type):
        mapping = cls.sql2dtype()
        return mapping[sql_type.upper()]  # In SQL always print upper-case by convention

    @classmethod
    def from_cde(cls, cde_type):
        """Storage type of a CDE type: continuous is FLOAT, every other type
        (discrete and the categorical types) is INT. Categorical CDEs are integer
        codes; use `from_cde_variable` for derived text-coded categoricals."""
        if CDEType(cde_type) == CDEType.CONTINUOUS:
            return cls.FLOAT
        return cls.INT

    @classmethod
    def from_cde_variable(cls, cde_type, enumerations):
        """Like `from_cde`, but STR for derived categorical columns whose codes are
        text (for example the categorical_column_creator output)."""
        if cde_type in CATEGORICAL_CDE_TYPES and not is_integer_coded(
            cde_type, enumerations
        ):
            return cls.STR
        return cls.from_cde(cde_type)

    @classmethod
    def dtype2py(cls):
        mapping = {val: key for key, val in cls.py2dtype().items()}
        # Add here items for many-to-one mapping
        mapping[cls.JSON] = str
        return mapping

    @classmethod
    def dtype2sql(cls):
        return {
            cls.INT: "INT",
            cls.FLOAT: "DOUBLE",
            cls.STR: f"VARCHAR({VARCHAR_SIZE})",
            cls.BINARY: "BLOB",
        }

    @classmethod
    def py2dtype(cls):
        return {
            int: cls.INT,
            float: cls.FLOAT,
            str: cls.STR,
            bytes: cls.BINARY,
        }

    @classmethod
    def sql2dtype(cls):
        mapping = {val: key for key, val in cls.dtype2sql().items()}
        # Add here items for many-to-one mapping
        return mapping

    def __repr__(self):
        cls = type(self).__name__
        return f"{cls}.{self.name}"
