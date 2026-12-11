"""Repositories for public.conversations and public.messages."""

from datetime import datetime, timezone
from typing import Any, Optional
from uuid import UUID

from app.models.database import ConversationRecord, MessageRecord, MessageRole
from app.repositories.base import BaseRepository


class ConversationRepository(BaseRepository):
    """Data access methods for user research conversations."""

    _TABLE = "conversations"

    def create(self, user_id: UUID, title: str = "New Conversation") -> ConversationRecord:
        rows = self._execute(
            "create conversation",
            lambda: self._client.table(self._TABLE)
            .insert({"user_id": str(user_id), "title": title})
            .execute(),
        )
        return ConversationRecord.model_validate(rows[0])

    def get_by_id(
        self, conversation_id: UUID, user_id: UUID
    ) -> Optional[ConversationRecord]:
        rows = self._execute(
            "get conversation by id",
            lambda: self._client.table(self._TABLE)
            .select("*")
            .eq("id", str(conversation_id))
            .eq("user_id", str(user_id))
            .execute(),
        )
        return ConversationRecord.model_validate(rows[0]) if rows else None

    def list_by_user(
        self, user_id: UUID, limit: int = 50, offset: int = 0
    ) -> list[ConversationRecord]:
        rows = self._execute(
            "list conversations",
            lambda: self._client.table(self._TABLE)
            .select("*")
            .eq("user_id", str(user_id))
            .order("updated_at", desc=True)
            .range(offset, offset + limit - 1)
            .execute(),
        )
        return [ConversationRecord.model_validate(row) for row in (rows or [])]

    def update_title(
        self, conversation_id: UUID, user_id: UUID, title: str
    ) -> Optional[ConversationRecord]:
        rows = self._execute(
            "update conversation title",
            lambda: self._client.table(self._TABLE)
            .update({"title": title})
            .eq("id", str(conversation_id))
            .eq("user_id", str(user_id))
            .execute(),
        )
        return ConversationRecord.model_validate(rows[0]) if rows else None

    def touch(
        self, conversation_id: UUID, user_id: UUID
    ) -> Optional[ConversationRecord]:
        """Update conversation updated_at timestamp when new messages are added."""
        now_iso = datetime.now(timezone.utc).isoformat()
        rows = self._execute(
            "touch conversation",
            lambda: self._client.table(self._TABLE)
            .update({"updated_at": now_iso})
            .eq("id", str(conversation_id))
            .eq("user_id", str(user_id))
            .execute(),
        )
        return ConversationRecord.model_validate(rows[0]) if rows else None

    def delete(self, conversation_id: UUID, user_id: UUID) -> bool:
        rows = self._execute(
            "delete conversation",
            lambda: self._client.table(self._TABLE)
            .delete()
            .eq("id", str(conversation_id))
            .eq("user_id", str(user_id))
            .execute(),
        )
        return bool(rows)


class MessageRepository(BaseRepository):
    """Data access methods for conversation messages."""

    _TABLE = "messages"

    def create(
        self,
        conversation_id: UUID,
        user_id: UUID,
        role: MessageRole,
        content: str,
        citations: Optional[list[dict[str, Any]]] = None,
    ) -> MessageRecord:
        payload = {
            "conversation_id": str(conversation_id),
            "user_id": str(user_id),
            "role": role,
            "content": content,
            "citations": citations or [],
        }
        rows = self._execute(
            "create message",
            lambda: self._client.table(self._TABLE).insert(payload).execute(),
        )
        return MessageRecord.model_validate(rows[0])

    def list_by_conversation(
        self, conversation_id: UUID, user_id: UUID, limit: int = 100
    ) -> list[MessageRecord]:
        rows = self._execute(
            "list messages",
            lambda: self._client.table(self._TABLE)
            .select("*")
            .eq("conversation_id", str(conversation_id))
            .eq("user_id", str(user_id))
            .order("created_at", desc=False)
            .limit(limit)
            .execute(),
        )
        return [MessageRecord.model_validate(row) for row in (rows or [])]

    def list_recent_by_conversation(
        self, conversation_id: UUID, user_id: UUID, limit: int = 10
    ) -> list[MessageRecord]:
        """Return the most recent messages in chronological order."""
        rows = self._execute(
            "list recent messages",
            lambda: self._client.table(self._TABLE)
            .select("*")
            .eq("conversation_id", str(conversation_id))
            .eq("user_id", str(user_id))
            .order("created_at", desc=True)
            .limit(limit)
            .execute(),
        )
        records = [MessageRecord.model_validate(row) for row in (rows or [])]
        records.reverse()
        return records
