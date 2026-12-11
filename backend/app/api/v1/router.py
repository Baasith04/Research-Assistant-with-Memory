"""Version 1 API router aggregation."""

from fastapi import APIRouter

from app.api.v1.chat import router as chat_router
from app.api.v1.comparisons import router as comparisons_router
from app.api.v1.conversations import router as conversations_router
from app.api.v1.health import router as health_router
from app.api.v1.memories import router as memories_router
from app.api.v1.reports import router as reports_router
from app.api.v1.sources import router as sources_router

api_v1_router = APIRouter()
api_v1_router.include_router(health_router)
api_v1_router.include_router(sources_router)
api_v1_router.include_router(chat_router)
api_v1_router.include_router(conversations_router)
api_v1_router.include_router(memories_router)
api_v1_router.include_router(comparisons_router)
api_v1_router.include_router(reports_router)
