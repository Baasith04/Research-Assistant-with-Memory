"""Repository for public.user_memories and pgvector memory similarity search."""

from typing import Any, Optional
from uuid import UUID

from app.core.exceptions import ValidationError
from app.models.database import MemorySearchResult, MemoryType, UserMemoryRecord
from app.repositories.base import BaseRepository
from app.repositories.chunk_repository import EXPECTED_EMBEDDING_DIMENSIONS


class MemoryRepository(BaseRepository):
    """Data access methods for user-owned personal memories."""

    _TABLE = "user_memories"
    _RPC_MATCH = "match_user_memories"

    @staticmethod
    def _validate_embedding(embedding: Optional[list[float]]) -> None:
        if embedding is not None and len(embedding) != EXPECTED_EMBEDDING_DIMENSIONS:
            raise ValidationError(
                f"Embedding must have {EXPECTED_EMBEDDING_DIMENSIONS} dimensions, "
                f"got {len(embedding)}."
            )

    def create(
        self,
        *,
        user_id: UUID,
        memory_type: MemoryType,
        content: str,
        embedding: Optional[list[float]] = None,
        importance: int = 3,
        source_conversation_id: Optional[UUID] = None,
        is_active: bool = True,
    ) -> UserMemoryRecord:
        self._validate_embedding(embedding)
        payload: dict[str, Any] = {
            "user_id": str(user_id),
            "memory_type": memory_type,
            "content": content,
            "embedding": embedding,
            "importance": importance,
            "source_conversation_id": (
                str(source_conversation_id) if source_conversation_id else None
            ),
            "is_active": is_active,
        }
        rows = self._execute(
            "create user memory",
            lambda: self._client.table(self._TABLE).insert(payload).execute(),
        )
        return UserMemoryRecord.model_validate(rows[0])

    def get_by_id(
        self, memory_id: UUID, user_id: UUID
    ) -> Optional[UserMemoryRecord]:
        rows = self._execute(
            "get user memory by id",
            lambda: self._client.table(self._TABLE)
            .select("*")
            .eq("id", str(memory_id))
            .eq("user_id", str(user_id))
            .execute(),
        )
        return UserMemoryRecord.model_validate(rows[0]) if rows else None

    def list_by_user(
        self,
        user_id: UUID,
        *,
        active_only: bool = True,
        limit: int = 50,
        offset: int = 0,
    ) -> list[UserMemoryRecord]:
        def _query():
            q = (
                self._client.table(self._TABLE)
                .select("*")
                .eq("user_id", str(user_id))
            )
            if active_only:
                q = q.eq("is_active", True)
            return (
                q.order("updated_at", desc=True)
                .range(offset, offset + limit - 1)
                .execute()
            )

        rows = self._execute("list user memories", _query)
        return [UserMemoryRecord.model_validate(row) for row in (rows or [])]

    def update(
        self,
        memory_id: UUID,
        user_id: UUID,
        *,
        content: Optional[str] = None,
        embedding: Optional[list[float]] = None,
        memory_type: Optional[MemoryType] = None,
        importance: Optional[int] = None,
        is_active: Optional[bool] = None,
    ) -> Optional[UserMemoryRecord]:
        self._validate_embedding(embedding)
        updates: dict[str, Any] = {}
        if content is not None:
            updates["content"] = content
        if embedding is not None:
            updates["embedding"] = embedding
        if memory_type is not None:
            updates["memory_type"] = memory_type
        if importance is not None:
            updates["importance"] = importance
        if is_active is not None:
            updates["is_active"] = is_active

        if not updates:
            return self.get_by_id(memory_id=memory_id, user_id=user_id)

        rows = self._execute(
            "update user memory",
            lambda: self._client.table(self._TABLE)
            .update(updates)
            .eq("id", str(memory_id))
            .eq("user_id", str(user_id))
            .execute(),
        )
        return UserMemoryRecord.model_validate(rows[0]) if rows else None

    def delete(self, memory_id: UUID, user_id: UUID) -> bool:
        rows = self._execute(
            "delete user memory",
            lambda: self._client.table(self._TABLE)
            .delete()
            .eq("id", str(memory_id))
            .eq("user_id", str(user_id))
            .execute(),
        )
        return bool(rows)

    @staticmethod
    def build_similarity_search_params(
        *,
        user_id: UUID,
        query_embedding: list[float],
        match_threshold: float = 0.5,
        match_count: int = 5,
    ) -> dict[str, Any]:
        """Validate and construct RPC parameters for match_user_memories."""
        if len(query_embedding) != EXPECTED_EMBEDDING_DIMENSIONS:
            raise ValidationError(
                f"Query embedding must have {EXPECTED_EMBEDDING_DIMENSIONS} dimensions, "
                f"got {len(query_embedding)}."
            )
        if not 0.0 <= match_threshold <= 1.0:
            raise ValidationError("match_threshold must be between 0.0 and 1.0.")
        if match_count < 1 or match_count > 50:
            raise ValidationError("match_count must be between 1 and 50.")

        return {
            "query_embedding": query_embedding,
            "match_threshold": match_threshold,
            "match_count": match_count,
            "filter_user_id": str(user_id),
        }

    def search_similar(
        self,
        *,
        user_id: UUID,
        query_embedding: list[float],
        match_threshold: float = 0.5,
        match_count: int = 5,
    ) -> list[MemorySearchResult]:
        params = self.build_similarity_search_params(
            user_id=user_id,
            query_embedding=query_embedding,
            match_threshold=match_threshold,
            match_count=match_count,
        )
        rows = self._execute(
            "memory similarity search",
            lambda: self._client.rpc(self._RPC_MATCH, params).execute(),
        )
        return [MemorySearchResult.model_validate(row) for row in (rows or [])]
