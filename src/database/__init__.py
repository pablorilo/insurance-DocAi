# src/database/__init__.py
"""
Módulo de persistencia en PostgreSQL.
"""

from src.database.connection import get_db, init_db, engine
from src.database.models import DocumentResult, Base
from src.database.repository import DocumentRepository

__all__ = [
    "get_db",
    "init_db",
    "engine",
    "DocumentResult",
    "Base",
    "DocumentRepository",
]
