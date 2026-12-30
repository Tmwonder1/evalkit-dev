"""Opaque, URL-safe page boundaries for the runs API."""

from __future__ import annotations

import base64
from typing import Self
from uuid import UUID

from fastapi import HTTPException
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field


class _Cursor(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    def encode(self) -> str:
        return base64.urlsafe_b64encode(self.model_dump_json().encode()).decode("ascii")

    @classmethod
    def decode(cls, token: str, offset: int) -> Self:
        if offset:
            raise HTTPException(422, "Cannot combine cursor with a nonzero offset")
        try:
            data = base64.b64decode(token, altchars=b"-_", validate=True)
            return cls.model_validate_json(data)
        except ValueError as exc:
            raise HTTPException(422, "Invalid pagination cursor") from exc


class RunCursor(_Cursor):
    started_at: AwareDatetime
    run_id: UUID


class ResultCursor(_Cursor):
    run_id: UUID
    position: int = Field(ge=0, le=2**31 - 1)
    repeat_index: int = Field(ge=0, le=2**31 - 1)
