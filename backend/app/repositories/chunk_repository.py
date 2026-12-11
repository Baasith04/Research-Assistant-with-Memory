"""Repository for public.document_chunks and pgvector similarity search."""

from typing import Any, Optional
from uuid import UUID

from app.core.exceptions import ValidationError
from app.models.database import ChunkSearchResult, DocumentChunkRecord
from app.repositories.base import BaseRepository

EXPECTED_EMBEDDING_DIMENSIONS = 1536


class ChunkRepository(BaseRepository):
    """Data access methods for document chunks and vector similarity search."""

    _TABLE = "document_chunks"
    _RPC_MATCH = "match_document_chunks"
    _RPC_REPLACE = "replace_source_chunks"

    def replace_source_chunks(
        self,
        *,
        source_id: UUID,
        user_id: UUID,
        chunks: list[dict[str, Any]],
        title: Optional[str] = None,
        content_hash: Optional[str] = None,
    ) -> list[DocumentChunkRecord]:
        """Atomically replace all chunks for a source and mark it completed via RPC."""
        serialized_chunks: list[dict[str, Any]] = []
        for chunk in chunks:
            embedding = chunk.get("embedding")
            if embedding is not None and len(embedding) != EXPECTED_EMBEDDING_DIMENSIONS:
                raise ValidationError(
                    f"Embedding must have {EXPECTED_EMBEDDING_DIMENSIONS} dimensions, "
                    f"got {len(embedding)}."
                )
            serialized_chunks.append(
                {
                    "chunk_index": chunk["chunk_index"],
                    "content": chunk["content"],
                    "token_count": chunk.get("token_count", 0),
                    "embedding": embedding,
                    "metadata": chunk.get("metadata", {}),
                }
            )

        params = {
            "p_source_id": str(source_id),
            "p_user_id": str(user_id),
            "p_chunks": serialized_chunks,
            "p_title": title,
            "p_content_hash": content_hash,
        }
        rows = self._execute(
            "replace source chunks",
            lambda: self._client.rpc(self._RPC_REPLACE, params).execute(),
        )
        return [DocumentChunkRecord.model_validate(row) for row in (rows or [])]

    def insert_chunks(
        self,
        source_id: UUID,
        user_id: UUID,
        chunks: list[dict[str, Any]],
    ) -> list[DocumentChunkRecord]:
        if not chunks:
            return []

        payloads: list[dict[str, Any]] = []
        for chunk in chunks:
            embedding = chunk.get("embedding")
            if embedding is not None and len(embedding) != EXPECTED_EMBEDDING_DIMENSIONS:
                raise ValidationError(
                    f"Embedding must have {EXPECTED_EMBEDDING_DIMENSIONS} dimensions, "
                    f"got {len(embedding)}."
                )
            payloads.append(
                {
                    "source_id": str(source_id),
                    "user_id": str(user_id),
                    "chunk_index": chunk["chunk_index"],
                    "content": chunk["content"],
                    "token_count": chunk.get("token_count", 0),
                    "embedding": embedding,
                    "metadata": chunk.get("metadata", {}),
                }
            )

        rows = self._execute(
            "insert document chunks",
            lambda: self._client.table(self._TABLE).insert(payloads).execute(),
        )
        return [DocumentChunkRecord.model_validate(row) for row in (rows or [])]

    def delete_by_source(self, source_id: UUID, user_id: UUID) -> int:
        rows = self._execute(
            "delete chunks by source",
            lambda: self._client.table(self._TABLE)
            .delete()
            .eq("source_id", str(source_id))
            .eq("user_id", str(user_id))
            .execute(),
        )
        return len(rows) if rows else 0

    def list_by_source(self, source_id: UUID, user_id: UUID) -> list[DocumentChunkRecord]:
        rows = self._execute(
            "list chunks by source",
            lambda: self._client.table(self._TABLE)
            .select("*")
            .eq("source_id", str(source_id))
            .eq("user_id", str(user_id))
            .order("chunk_index", desc=False)
            .execute(),
        )
        return [DocumentChunkRecord.model_validate(row) for row in (rows or [])]

    @staticmethod
    def build_similarity_search_params(
        user_id: UUID,
        query_embedding: list[float],
        match_threshold: float = 0.5,
        match_count: int = 10,
        source_ids: Optional[list[UUID]] = None,
    ) -> dict[str, Any]:
        """Validate and construct RPC parameters for match_document_chunks."""
        if len(query_embedding) != EXPECTED_EMBEDDING_DIMENSIONS:
            raise ValidationError(
                f"Query embedding must have {EXPECTED_EMBEDDING_DIMENSIONS} dimensions, "
                f"got {len(query_embedding)}."
            )
        if not 0.0 <= match_threshold <= 1.0:
            raise ValidationError("match_threshold must be between 0.0 and 1.0.")
        if match_count < 1 or match_count > 100:
            raise ValidationError("match_count must be between 1 and 100.")

        return {
            "query_embedding": query_embedding,
            "match_threshold": match_threshold,
            "match_count": match_count,
            "filter_user_id": str(user_id),
            "filter_source_ids": [str(sid) for sid in source_ids] if source_ids else None,
        }

    def search_similar(
        self,
        user_id: UUID,
        query_embedding: list[float],
        match_threshold: float = 0.5,
        match_count: int = 10,
        source_ids: Optional[list[UUID]] = None,
    ) -> list[ChunkSearchResult]:
        params = self.build_similarity_search_params(
            user_id=user_id,
            query_embedding=query_embedding,
            match_threshold=match_threshold,
            match_count=match_count,
            source_ids=source_ids,
        )
        rows = self._execute(
            "similarity search",
            lambda: self._client.rpc(self._RPC_MATCH, params).execute(),
        )
        return [ChunkSearchResult.model_validate(row) for row in (rows or [])]
