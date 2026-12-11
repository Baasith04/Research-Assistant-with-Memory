"""Conversation management service for persistent research sessions."""

from uuid import UUID

from app.core.exceptions import NotFoundError
from app.models.database import ConversationRecord, MessageRecord
from app.repositories.conversation_repository import (
    ConversationRepository,
    MessageRepository,
)


class ConversationService:
    """Handles user-scoped conversation CRUD and message retrieval."""

    def __init__(
        self,
        *,
        conversation_repo: ConversationRepository,
        message_repo: MessageRepository,
    ) -> None:
        self._conversation_repo = conversation_repo
        self._message_repo = message_repo

    def create_conversation(self, *, user_id: UUID, title: str) -> ConversationRecord:
        return self._conversation_repo.create(user_id=user_id, title=title)

    def list_conversations(
        self, *, user_id: UUID, limit: int = 50, offset: int = 0
    ) -> list[ConversationRecord]:
        return self._conversation_repo.list_by_user(
            user_id=user_id, limit=limit, offset=offset
        )

    def get_conversation(
        self, *, user_id: UUID, conversation_id: UUID, message_limit: int = 100
    ) -> tuple[ConversationRecord, list[MessageRecord]]:
        conversation = self._conversation_repo.get_by_id(
            conversation_id=conversation_id, user_id=user_id
        )
        if conversation is None:
            raise NotFoundError("Conversation not found.")
        messages = self._message_repo.list_by_conversation(
            conversation_id=conversation_id, user_id=user_id, limit=message_limit
        )
        return conversation, messages

    def update_title(
        self, *, user_id: UUID, conversation_id: UUID, title: str
    ) -> ConversationRecord:
        updated = self._conversation_repo.update_title(
            conversation_id=conversation_id, user_id=user_id, title=title
        )
        if updated is None:
            raise NotFoundError("Conversation not found.")
        return updated

    def delete_conversation(self, *, user_id: UUID, conversation_id: UUID) -> None:
        deleted = self._conversation_repo.delete(
            conversation_id=conversation_id, user_id=user_id
        )
        if not deleted:
            raise NotFoundError("Conversation not found.")
