"""
API router package.

Exports all application routers for centralized registration.
"""

from .logs import router as logs_router
from .query import router as query_router
from .upload import router as upload_router

__all__ = [
    "logs_router",
    "query_router",
    "upload_router",
]