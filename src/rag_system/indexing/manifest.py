from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Iterable

from rag_system.indexing.models import IndexedDocument


class IndexManifest:
    def __init__(self, path: Path | str = Path("data/index/index.sqlite3")) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()

    def upsert_document(self, document: IndexedDocument) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                insert into indexed_documents (
                    document_id, source, source_name, file_sha256, chunk_count,
                    vector_count, model, dimensions, indexed_at
                ) values (?, ?, ?, ?, ?, ?, ?, ?, ?)
                on conflict(document_id) do update set
                    source = excluded.source,
                    source_name = excluded.source_name,
                    file_sha256 = excluded.file_sha256,
                    chunk_count = excluded.chunk_count,
                    vector_count = excluded.vector_count,
                    model = excluded.model,
                    dimensions = excluded.dimensions,
                    indexed_at = excluded.indexed_at
                """,
                (
                    document.document_id,
                    document.source,
                    document.source_name,
                    document.file_sha256,
                    document.chunk_count,
                    document.vector_count,
                    document.model,
                    document.dimensions,
                    document.indexed_at,
                ),
            )

    def list_documents(self) -> list[IndexedDocument]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                select document_id, source, source_name, file_sha256, chunk_count,
                       vector_count, model, dimensions, indexed_at
                from indexed_documents
                order by indexed_at desc
                """
            ).fetchall()
        return [self._row_to_document(row) for row in rows]

    def totals(self) -> tuple[int, int]:
        with self._connect() as conn:
            row = conn.execute(
                "select count(*), coalesce(sum(chunk_count), 0) from indexed_documents"
            ).fetchone()
        return int(row[0]), int(row[1])

    def _ensure_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                create table if not exists indexed_documents (
                    document_id text primary key,
                    source text not null,
                    source_name text not null,
                    file_sha256 text not null,
                    chunk_count integer not null,
                    vector_count integer not null,
                    model text not null,
                    dimensions integer not null,
                    indexed_at text not null
                )
                """
            )
            conn.execute(
                "create index if not exists idx_indexed_documents_source on indexed_documents(source)"
            )
            conn.execute(
                "create index if not exists idx_indexed_documents_sha on indexed_documents(file_sha256)"
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    @staticmethod
    def _row_to_document(row: Iterable[object]) -> IndexedDocument:
        (
            document_id,
            source,
            source_name,
            file_sha256,
            chunk_count,
            vector_count,
            model,
            dimensions,
            indexed_at,
        ) = row
        return IndexedDocument(
            document_id=str(document_id),
            source=str(source),
            source_name=str(source_name),
            file_sha256=str(file_sha256),
            chunk_count=int(chunk_count),
            vector_count=int(vector_count),
            model=str(model),
            dimensions=int(dimensions),
            indexed_at=str(indexed_at),
        )
