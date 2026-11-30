from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, field_validator

from kure_server.config import ALLOWED_DIMENSIONS, MAX_DOCUMENTS, MAX_INPUTS

NonEmptyText = Annotated[str, Field(min_length=1)]


_Input = NonEmptyText | Annotated[list[NonEmptyText], Field(min_length=1, max_length=MAX_INPUTS)]


class _TextsMixin:
    """input(문자열 또는 문자열 목록)을 항상 목록으로 돌려주는 공용 프로퍼티."""

    @property
    def texts(self) -> list[str]:
        return [self.input] if isinstance(self.input, str) else list(self.input)


class EmbeddingRequest(_TextsMixin, BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    model: str
    input: _Input
    input_type: Literal["query", "document"] | None = None
    dimensions: StrictInt = 2048
    encoding_format: Literal["float", "base64"] = "float"

    @field_validator("dimensions")
    @classmethod
    def _check_dimensions(cls, v: int) -> int:
        if v not in ALLOWED_DIMENSIONS:
            raise ValueError(f"dimensions must be one of {list(ALLOWED_DIMENSIONS)}")
        return v


class SparseEmbeddingRequest(_TextsMixin, BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    model: str
    input: _Input
    input_type: Literal["query", "document"]  # 공식 API 처럼 필수
    max_nnz: StrictInt | None = Field(default=None, ge=1)
    return_tokens: StrictBool = False


class RerankRequest(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    model: str
    query: NonEmptyText
    documents: list[NonEmptyText] = Field(min_length=1, max_length=MAX_DOCUMENTS)
    top_n: StrictInt | None = Field(default=None, ge=1)
    return_documents: StrictBool = False
