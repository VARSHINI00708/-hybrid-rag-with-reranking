"""
Persistent JSON registry tracking ingested documents.

Why keep a document registry separately from vector payloads?
1. Fast UI listing of uploaded documents without scanning all vectors in Qdrant.
2. Instant duplicate checking via SHA-256 content hash.
3. Supports clean deletion and full index rebuilding from saved source files.
"""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from src.models import DocumentRecord


class DocumentRegistry:
    """Thread/restart-safe JSON store of ingested DocumentRecords."""

    def __init__(self, registry_path: Path | str) -> None:
        self.registry_path = Path(registry_path)
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self._records: dict[str, DocumentRecord] = {}
        self._load()

    def _load(self) -> None:
        if not self.registry_path.exists():
            self._records = {}
            return
        try:
            raw_text = self.registry_path.read_text(encoding="utf-8").strip()
            if not raw_text:
                self._records = {}
                return
            data = json.loads(raw_text)
            self._records = {
                doc_id: DocumentRecord.from_dict(entry)
                for doc_id, entry in data.items()
            }
        except Exception:
            # Start clean if a corrupted registry file exists rather than crashing startup
            self._records = {}

    def _save(self) -> None:
        """Write registry atomically to prevent partial JSON corruption on crash."""
        payload = {doc_id: rec.to_dict() for doc_id, rec in self._records.items()}
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(self.registry_path.parent),
            delete=False,
            suffix=".tmp",
        ) as tmp:
            json.dump(payload, tmp, indent=2)
            tmp_path = Path(tmp.name)
        os.replace(tmp_path, self.registry_path)

    def list_documents(self) -> list[DocumentRecord]:
        """Return all registered documents sorted newest-first."""
        return sorted(
            self._records.values(),
            key=lambda r: r.ingested_at,
            reverse=True,
        )

    def get_document(self, doc_id: str) -> DocumentRecord | None:
        return self._records.get(doc_id)

    def find_by_hash(self, file_hash: str) -> DocumentRecord | None:
        for rec in self._records.values():
            if rec.file_hash == file_hash:
                return rec
        return None

    def add_document(self, record: DocumentRecord) -> None:
        self._records[record.doc_id] = record
        self._save()

    def remove_document(self, doc_id: str) -> DocumentRecord | None:
        removed = self._records.pop(doc_id, None)
        if removed is not None:
            self._save()
        return removed

    def clear(self) -> None:
        self._records = {}
        self._save()
