"""Repository for public.research_reports."""

from typing import Any, Optional
from uuid import UUID

from app.models.database import ResearchReportRecord
from app.repositories.base import BaseRepository


class ReportRepository(BaseRepository):
    """Data access methods for generated AI research reports."""

    _TABLE = "research_reports"

    def create(
        self,
        user_id: UUID,
        title: str,
        content: str,
        *,
        conversation_id: Optional[UUID] = None,
        source_references: Optional[list[dict[str, Any]]] = None,
        pdf_storage_path: Optional[str] = None,
    ) -> ResearchReportRecord:
        payload: dict[str, Any] = {
            "user_id": str(user_id),
            "conversation_id": str(conversation_id) if conversation_id else None,
            "title": title,
            "content": content,
            "source_references": source_references or [],
            "pdf_storage_path": pdf_storage_path,
        }
        rows = self._execute(
            "create research report",
            lambda: self._client.table(self._TABLE).insert(payload).execute(),
        )
        return ResearchReportRecord.model_validate(rows[0])

    def get_by_id(
        self, report_id: UUID, user_id: UUID
    ) -> Optional[ResearchReportRecord]:
        rows = self._execute(
            "get research report by id",
            lambda: self._client.table(self._TABLE)
            .select("*")
            .eq("id", str(report_id))
            .eq("user_id", str(user_id))
            .execute(),
        )
        return ResearchReportRecord.model_validate(rows[0]) if rows else None

    def list_by_user(
        self, user_id: UUID, limit: int = 50, offset: int = 0
    ) -> list[ResearchReportRecord]:
        rows = self._execute(
            "list research reports",
            lambda: self._client.table(self._TABLE)
            .select("*")
            .eq("user_id", str(user_id))
            .order("created_at", desc=True)
            .range(offset, offset + limit - 1)
            .execute(),
        )
        return [ResearchReportRecord.model_validate(row) for row in (rows or [])]

    def update_pdf_path(
        self, report_id: UUID, user_id: UUID, pdf_storage_path: str
    ) -> Optional[ResearchReportRecord]:
        rows = self._execute(
            "update report pdf path",
            lambda: self._client.table(self._TABLE)
            .update({"pdf_storage_path": pdf_storage_path})
            .eq("id", str(report_id))
            .eq("user_id", str(user_id))
            .execute(),
        )
        return ResearchReportRecord.model_validate(rows[0]) if rows else None

    def update_title(
        self, report_id: UUID, user_id: UUID, title: str
    ) -> Optional[ResearchReportRecord]:
        """Update only permitted report metadata (title) for the owning user."""
        rows = self._execute(
            "update report title",
            lambda: self._client.table(self._TABLE)
            .update({"title": title})
            .eq("id", str(report_id))
            .eq("user_id", str(user_id))
            .execute(),
        )
        return ResearchReportRecord.model_validate(rows[0]) if rows else None

    def delete(self, report_id: UUID, user_id: UUID) -> bool:
        """Delete a user-owned report without affecting sources or document chunks."""
        rows = self._execute(
            "delete research report",
            lambda: self._client.table(self._TABLE)
            .delete()
            .eq("id", str(report_id))
            .eq("user_id", str(user_id))
            .execute(),
        )
        return bool(rows)
