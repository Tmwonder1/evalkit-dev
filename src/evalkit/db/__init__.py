"""Database ORM models, session helpers, and repository layer for evalkit."""

from evalkit.db.api_keys import (
    ApiKeyInfo,
    ApiKeyRepository,
    CreatedApiKey,
    generate_api_key,
    hash_api_key,
)
from evalkit.db.models import (
    ApiKeyRecord,
    Base,
    CaseRecord,
    ResultRecord,
    RunRecord,
    ScoreRecord,
    SuiteRecord,
)
from evalkit.db.repository import STALE_RUN_REASON, RunRepository, RunSummary
from evalkit.db.session import create_db_engine, create_session_factory, normalize_database_url

__all__ = [
    "STALE_RUN_REASON",
    "ApiKeyInfo",
    "ApiKeyRecord",
    "ApiKeyRepository",
    "Base",
    "CaseRecord",
    "CreatedApiKey",
    "ResultRecord",
    "RunRecord",
    "RunRepository",
    "RunSummary",
    "ScoreRecord",
    "SuiteRecord",
    "create_db_engine",
    "create_session_factory",
    "generate_api_key",
    "hash_api_key",
    "normalize_database_url",
]
