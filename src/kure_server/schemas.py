from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator

from kure_server.config import ALLOWED_DIMENSIONS, MAX_INPUTS

NonEmptyText = Annotated[str, Field(min_length=1)]


class EmbeddingRequest(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    model: str
    input: NonEmptyText | Annotated[list[NonEmptyText], Field(min_length=1, max_length=MAX_INPUTS)]
    input_type: Literal["query", "document"] | None = None
    dimensions: StrictInt = 2048
    encoding_format: Literal["float", "base64"] = "float"

    @field_validator("dimensions")
    @classmethod
    def _check_dimensions(cls, v: int) -> int:
        if v not in ALLOWED_DIMENSIONS:
            raise ValueError(f"dimensions must be one of {list(ALLOWED_DIMENSIONS)}")
        return v

    @property
    def texts(self) -> list[str]:
        return [self.input] if isinstance(self.input, str) else list(self.input)
