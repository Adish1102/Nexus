"""Pydantic contracts for the auth endpoints (Task 7.6).
`extra="forbid"` — same posture as the other Phase-7 contracts.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LoginRequest(_Model):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=1024)


class LoginResponse(_Model):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    username: str
    role: str


class MeResponse(_Model):
    username: str
    role: str
    auth_mode: str  # "jwt" | "shared_token"
