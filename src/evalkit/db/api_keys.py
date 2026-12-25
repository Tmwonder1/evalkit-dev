"""Hashed API key generation, verification, and repository management."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import uuid
from datetime import UTC, datetime
from uuid import UUID

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from evalkit.db.models import ApiKeyRecord

KEY_PREFIX_TAG = "ek_"
VISIBLE_PREFIX_LEN = 12


class ApiKeyInfo(BaseModel):
    """Non-secret metadata for a stored API key."""

    id: UUID
    name: str
    key_prefix: str
    created_at: datetime
    revoked_at: datetime | None = None
    last_used_at: datetime | None = None

    @property
    def is_active(self) -> bool:
        return self.revoked_at is None


class CreatedApiKey(BaseModel):
    """Returned once upon key creation; ``raw_key`` is never stored in plaintext."""

    info: ApiKeyInfo
    raw_key: str


def hash_api_key(raw_key: str) -> str:
    """Return the SHA-256 hex digest of an API key."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def generate_api_key() -> tuple[str, str, str]:
    """Generate ``(raw_key, key_prefix, key_hash)`` for a new API key."""
    raw_key = f"{KEY_PREFIX_TAG}{secrets.token_urlsafe(32)}"
    prefix = raw_key[:VISIBLE_PREFIX_LEN]
    return raw_key, prefix, hash_api_key(raw_key)


def _to_info(record: ApiKeyRecord) -> ApiKeyInfo:
    return ApiKeyInfo(
        id=record.id,
        name=record.name,
        key_prefix=record.key_prefix,
        created_at=record.created_at,
        revoked_at=record.revoked_at,
        last_used_at=record.last_used_at,
    )


class ApiKeyRepository:
    """Stores and verifies hashed API keys in PostgreSQL."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def create_key(self, name: str) -> CreatedApiKey:
        """Create a new API key and return its plaintext value exactly once."""
        raw_key, prefix, key_hash = generate_api_key()
        record = ApiKeyRecord(
            id=uuid.uuid4(),
            name=name.strip(),
            key_prefix=prefix,
            key_hash=key_hash,
            created_at=datetime.now(UTC),
        )
        with self._session_factory() as session, session.begin():
            session.add(record)
        return CreatedApiKey(info=_to_info(record), raw_key=raw_key)

    def verify_key(self, raw_key: str) -> ApiKeyInfo | None:
        """Validate ``raw_key`` in constant time and update ``last_used_at``."""
        candidate = raw_key.strip()
        if not candidate or not candidate.startswith(KEY_PREFIX_TAG):
            return None
        candidate_hash = hash_api_key(candidate)

        with self._session_factory() as session, session.begin():
            stmt = select(ApiKeyRecord).where(ApiKeyRecord.key_hash == candidate_hash)
            record = session.scalar(stmt)
            if record is None or record.revoked_at is not None:
                return None
            if not hmac.compare_digest(record.key_hash, candidate_hash):
                return None
            record.last_used_at = datetime.now(UTC)
            info = _to_info(record)
        return info

    def list_keys(self, *, include_revoked: bool = False) -> list[ApiKeyInfo]:
        """List stored API keys (metadata only, never hashes or secrets)."""
        stmt = select(ApiKeyRecord).order_by(ApiKeyRecord.created_at.desc())
        if not include_revoked:
            stmt = stmt.where(ApiKeyRecord.revoked_at.is_(None))
        with self._session_factory() as session:
            records = list(session.scalars(stmt).all())
        return [_to_info(record) for record in records]

    def revoke_key(self, identifier: str) -> ApiKeyInfo | None:
        """Revoke an API key by UUID or visible key prefix."""
        target = identifier.strip()
        with self._session_factory() as session, session.begin():
            record: ApiKeyRecord | None = None
            try:
                parsed_id = UUID(target)
                record = session.scalar(select(ApiKeyRecord).where(ApiKeyRecord.id == parsed_id))
            except ValueError:
                record = session.scalar(
                    select(ApiKeyRecord).where(ApiKeyRecord.key_prefix == target)
                )
            if record is None:
                return None
            if record.revoked_at is None:
                record.revoked_at = datetime.now(UTC)
            return _to_info(record)
