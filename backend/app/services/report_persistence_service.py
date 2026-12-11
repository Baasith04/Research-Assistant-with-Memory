"""Phase 8D & 8E: Research report persistence and management service."""

import hashlib
import json
import logging
import time
from collections import OrderedDict
from threading import Lock
from typing import Optional
from uuid import UUID

from app.core.exceptions import ConflictError, DatabaseError, NotFoundError
from app.models.database import ResearchReportRecord
from app.repositories.conversation_repository import ConversationRepository
from app.repositories.report_idempotency_repository import ReportIdempotencyRepository
from app.repositories.report_repository import ReportRepository
from app.schemas.comparisons import ComparisonChunkItem
from app.schemas.reports import (
    ReportSummaryResponse,
    SavedReportResponse,
    StructuredResearchReport,
)
from app.services.report_generation_service import ReportGenerationService

logger = logging.getLogger(__name__)

_REPORT_IDEMPOTENCY_TTL_SECONDS = 600.0
_REPORT_IDEMPOTENCY_MAX_ENTRIES = 256
_report_idempotency_cache: OrderedDict[
    tuple[UUID, str], tuple[float, str, SavedReportResponse]
] = OrderedDict()
_report_idempotency_lock = Lock()


def _hash_report_request(
    *,
    topic: str,
    source_ids: list[UUID],
    max_chunks_per_source: int,
    match_threshold: Optional[float],
    title: Optional[str],
    conversation_id: Optional[UUID],
) -> str:
    canonical = json.dumps(
        {
            "topic": topic.strip(),
            "source_ids": [str(s) for s in source_ids],
            "max_chunks_per_source": max_chunks_per_source,
            "match_threshold": match_threshold,
            "title": title.strip() if title else None,
            "conversation_id": str(conversation_id) if conversation_id else None,
        },
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _get_cached_report(
    key: tuple[UUID, str], request_hash: str
) -> Optional[SavedReportResponse]:
    now = time.monotonic()
    with _report_idempotency_lock:
        entry = _report_idempotency_cache.get(key)
        if entry is None:
            return None
        expires_at, stored_hash, response = entry
        if now >= expires_at:
            _report_idempotency_cache.pop(key, None)
            return None
        if stored_hash != request_hash:
            raise ConflictError(
                "Idempotency-Key was already used with a different request payload."
            )
        _report_idempotency_cache.move_to_end(key)
        return response


def _store_cached_report(
    key: tuple[UUID, str], request_hash: str, response: SavedReportResponse
) -> None:
    now = time.monotonic()
    with _report_idempotency_lock:
        _report_idempotency_cache[key] = (
            now + _REPORT_IDEMPOTENCY_TTL_SECONDS,
            request_hash,
            response,
        )
        _report_idempotency_cache.move_to_end(key)
        while len(_report_idempotency_cache) > _REPORT_IDEMPOTENCY_MAX_ENTRIES:
            _report_idempotency_cache.popitem(last=False)


def _record_to_saved_response(record: ResearchReportRecord) -> SavedReportResponse:
    try:
        parsed_report = StructuredResearchReport.model_validate(json.loads(record.content))
        parsed_refs = [
            ComparisonChunkItem.model_validate(item)
            for item in (record.source_references or [])
        ]
    except Exception as exc:
        raise DatabaseError("Stored research report data is corrupted.") from exc

    return SavedReportResponse(
        saved=True,
        id=record.id,
        user_id=record.user_id,
        conversation_id=record.conversation_id,
        title=record.title,
        report=parsed_report,
        source_references=parsed_refs,
        pdf_storage_path=record.pdf_storage_path,
        created_at=record.created_at,
        insufficient_evidence=False,
        insufficient_evidence_reason=None,
    )


class ReportPersistenceService:
    """Manages generation, saving, listing, retrieval, metadata updates, and deletion of reports."""

    def __init__(
        self,
        *,
        report_repo: ReportRepository,
        generation_service: ReportGenerationService,
        conversation_repo: Optional[ConversationRepository] = None,
        idempotency_repo: Optional[ReportIdempotencyRepository] = None,
        idempotency_wait_seconds: float = 20.0,
        idempotency_poll_interval: float = 0.25,
    ) -> None:
        self._report_repo = report_repo
        self._generation_service = generation_service
        self._conversation_repo = conversation_repo
        self._idempotency_repo = idempotency_repo
        self._idempotency_wait_seconds = max(0.0, idempotency_wait_seconds)
        self._idempotency_poll_interval = max(0.01, idempotency_poll_interval)

    def _wait_for_in_progress_key(
        self, *, user_id: UUID, idempotency_key: str, request_hash: str
    ) -> Optional[SavedReportResponse]:
        """Poll until an active in-flight idempotency key completes or times out."""
        assert self._idempotency_repo is not None
        deadline = time.monotonic() + self._idempotency_wait_seconds
        while time.monotonic() < deadline:
            row = self._idempotency_repo.get_status(
                user_id=user_id, idempotency_key=idempotency_key
            )
            if row is None:
                return None
            if row.get("request_hash") != request_hash:
                raise ConflictError(
                    "Idempotency-Key was already used with a different request payload."
                )
            status_val = row.get("status")
            if status_val == "completed" and row.get("response_payload"):
                return SavedReportResponse.model_validate(row["response_payload"])
            if status_val == "failed":
                return None
            time.sleep(self._idempotency_poll_interval)

        raise ConflictError(
            "A report request with this Idempotency-Key is currently in progress. Please retry shortly."
        )

    def _execute_generate_and_save(
        self,
        *,
        user_id: UUID,
        topic: str,
        source_ids: list[UUID],
        max_chunks_per_source: int,
        match_threshold: Optional[float],
        title: Optional[str],
        conversation_id: Optional[UUID],
    ) -> SavedReportResponse:
        if conversation_id is not None and self._conversation_repo is not None:
            conv = self._conversation_repo.get_by_id(
                conversation_id=conversation_id, user_id=user_id
            )
            if conv is None:
                raise NotFoundError("Conversation not found.")

        generated = self._generation_service.generate(
            user_id=user_id,
            topic=topic,
            source_ids=source_ids,
            max_chunks_per_source=max_chunks_per_source,
            match_threshold=match_threshold,
        )

        if generated.insufficient_evidence:
            return SavedReportResponse(
                saved=False,
                id=None,
                user_id=user_id,
                conversation_id=conversation_id,
                title=title or generated.report.title,
                report=generated.report,
                source_references=generated.report.references,
                pdf_storage_path=None,
                created_at=None,
                insufficient_evidence=True,
                insufficient_evidence_reason=generated.insufficient_evidence_reason,
            )

        final_title = (title or generated.report.title).strip()[:250]
        serialized_content = json.dumps(generated.report.model_dump(mode="json"))
        serialized_refs = [
            ref.model_dump(mode="json") for ref in generated.report.references
        ]

        record = self._report_repo.create(
            user_id=user_id,
            title=final_title,
            content=serialized_content,
            conversation_id=conversation_id,
            source_references=serialized_refs,
            pdf_storage_path=None,
        )
        return _record_to_saved_response(record)

    def generate_and_save(
        self,
        *,
        user_id: UUID,
        topic: str,
        source_ids: list[UUID],
        max_chunks_per_source: int = 4,
        match_threshold: Optional[float] = None,
        title: Optional[str] = None,
        conversation_id: Optional[UUID] = None,
        idempotency_key: Optional[str] = None,
    ) -> SavedReportResponse:
        normalized_key = idempotency_key.strip() if idempotency_key else None
        if not normalized_key:
            return self._execute_generate_and_save(
                user_id=user_id,
                topic=topic,
                source_ids=source_ids,
                max_chunks_per_source=max_chunks_per_source,
                match_threshold=match_threshold,
                title=title,
                conversation_id=conversation_id,
            )

        request_hash = _hash_report_request(
            topic=topic,
            source_ids=source_ids,
            max_chunks_per_source=max_chunks_per_source,
            match_threshold=match_threshold,
            title=title,
            conversation_id=conversation_id,
        )

        # Database-backed atomic idempotency when repository is wired
        if self._idempotency_repo is not None:
            claim = self._idempotency_repo.claim(
                user_id=user_id,
                idempotency_key=normalized_key,
                request_hash=request_hash,
            )
            if claim.outcome == "conflict":
                raise ConflictError(
                    "Idempotency-Key was already used with a different request payload."
                )
            if claim.outcome == "completed" and claim.response_payload:
                return SavedReportResponse.model_validate(claim.response_payload)
            if claim.outcome == "in_progress":
                completed = self._wait_for_in_progress_key(
                    user_id=user_id,
                    idempotency_key=normalized_key,
                    request_hash=request_hash,
                )
                if completed is not None:
                    return completed
                # Previous holder failed or cleared; attempt one re-claim.
                claim = self._idempotency_repo.claim(
                    user_id=user_id,
                    idempotency_key=normalized_key,
                    request_hash=request_hash,
                )
                if claim.outcome == "conflict":
                    raise ConflictError(
                        "Idempotency-Key was already used with a different request payload."
                    )
                if claim.outcome == "completed" and claim.response_payload:
                    return SavedReportResponse.model_validate(claim.response_payload)
                if claim.outcome != "acquired":
                    raise ConflictError(
                        "A report request with this Idempotency-Key is currently in progress. Please retry shortly."
                    )

            try:
                saved_response = self._execute_generate_and_save(
                    user_id=user_id,
                    topic=topic,
                    source_ids=source_ids,
                    max_chunks_per_source=max_chunks_per_source,
                    match_threshold=match_threshold,
                    title=title,
                    conversation_id=conversation_id,
                )
                self._idempotency_repo.mark_completed(
                    user_id=user_id,
                    idempotency_key=normalized_key,
                    report_id=saved_response.id,
                    response_payload=saved_response.model_dump(mode="json"),
                )
                return saved_response
            except Exception:
                try:
                    self._idempotency_repo.mark_failed(
                        user_id=user_id, idempotency_key=normalized_key
                    )
                except Exception:
                    logger.warning("Failed to mark report idempotency key as failed.")
                raise

        # Fallback for isolated unit tests without idempotency_repo
        cached = _get_cached_report((user_id, normalized_key), request_hash)
        if cached is not None:
            return cached
        saved_response = self._execute_generate_and_save(
            user_id=user_id,
            topic=topic,
            source_ids=source_ids,
            max_chunks_per_source=max_chunks_per_source,
            match_threshold=match_threshold,
            title=title,
            conversation_id=conversation_id,
        )
        if saved_response.saved:
            _store_cached_report((user_id, normalized_key), request_hash, saved_response)
        return saved_response

    def list_reports(
        self, *, user_id: UUID, limit: int = 50, offset: int = 0
    ) -> list[ReportSummaryResponse]:
        records = self._report_repo.list_by_user(
            user_id=user_id, limit=limit, offset=offset
        )
        return [
            ReportSummaryResponse(
                id=r.id,
                user_id=r.user_id,
                conversation_id=r.conversation_id,
                title=r.title,
                reference_count=len(r.source_references or []),
                pdf_storage_path=r.pdf_storage_path,
                created_at=r.created_at,
            )
            for r in records
        ]

    def get_report(self, *, user_id: UUID, report_id: UUID) -> SavedReportResponse:
        record = self._report_repo.get_by_id(report_id=report_id, user_id=user_id)
        if record is None:
            raise NotFoundError("Research report not found.")
        return _record_to_saved_response(record)

    def update_metadata(
        self, *, user_id: UUID, report_id: UUID, title: str
    ) -> SavedReportResponse:
        updated = self._report_repo.update_title(
            report_id=report_id, user_id=user_id, title=title
        )
        if updated is None:
            raise NotFoundError("Research report not found.")
        return _record_to_saved_response(updated)

    def delete_report(self, *, user_id: UUID, report_id: UUID) -> None:
        deleted = self._report_repo.delete(report_id=report_id, user_id=user_id)
        if not deleted:
            raise NotFoundError("Research report not found.")
