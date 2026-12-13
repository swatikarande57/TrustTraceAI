"""Shared structured API response and error envelope schemas."""

from __future__ import annotations

from typing import Any, Generic, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T")


class ApiResponse(BaseModel, Generic[T]):
    """Standardized success response wrapper used across all REST endpoints."""

    success: bool = True
    message: str
    data: T | None = None


class ErrorResponse(BaseModel):
    """Standardized error response schema for documented HTTP error responses."""

    success: bool = False
    message: str
    error_code: str
    details: Any | None = Field(default=None, exclude=True)
