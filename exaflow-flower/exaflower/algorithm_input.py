"""Algorithm inputs shared by the coordinator and local prepared-data reader."""

import json
from typing import Annotated
from typing import Literal

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import StrictInt
from pydantic import model_validator

Role = Literal["training", "validation"]
Name = Annotated[str, Field(min_length=1)]


class AnalysisAlgorithmDTO(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: Name
    x: list[str] | None = None
    y: list[str] | None = None
    parameters: dict | None = None


class Enumeration(BaseModel):
    model_config = ConfigDict(extra="forbid")
    code: StrictInt
    label: str


class CommonDataElement(BaseModel):
    model_config = ConfigDict(extra="forbid")
    code: Name
    label: str
    type: Literal["continuous", "discrete", "nominal", "ordinal", "binary"]
    enumerations: list[Enumeration] | None = None
    min: float | None = None
    max: float | None = None

    @property
    def codes(self):
        if self.enumerations is None:
            return None
        return [entry.code for entry in self.enumerations]

    @model_validator(mode="after")
    def check_encoding(self):
        codes = self.codes
        if self.type in {"continuous", "discrete"}:
            if codes is not None:
                raise ValueError("Numeric variables cannot declare categories")
        elif not codes or len(set(codes)) != len(codes):
            raise ValueError("Expected distinct category codes")
        return self


class AlgorithmInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    algorithm: AnalysisAlgorithmDTO
    metadata: dict[str, CommonDataElement]

    @property
    def variables(self):
        return (self.algorithm.x or []) + (self.algorithm.y or [])

    @model_validator(mode="after")
    def check_metadata(self):
        names = self.variables
        if not names or len(set(names)) != len(names):
            raise ValueError("Expected distinct model columns")
        if self.metadata.keys() != set(names) or any(
            name != cde.code for name, cde in self.metadata.items()
        ):
            raise ValueError("Metadata must match the selected variables")
        return self

    def schema_signature(self):
        """Compare ordered inputs across workers without exchanging labels or rows."""
        return json.dumps(
            [
                [
                    (name, self.metadata[name].type, self.metadata[name].codes)
                    for name in slot
                ]
                for slot in (self.algorithm.x or [], self.algorithm.y or [])
            ],
            separators=(",", ":"),
        )
