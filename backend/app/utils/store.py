
from __future__ import annotations

import uuid
from typing import Dict, Any, Optional


class DocumentStore:
    def __init__(self):
        self._store: Dict[str, Dict[str, Any]] = {}

    def add_document(self, filename: str, text: str) -> str:
        doc_id = str(uuid.uuid4())[:8]
        self._store[doc_id] = {
            "filename": filename,
            "text": text,
            "entities": None,
            "summary": None,
        }
        return doc_id

    def get(self, doc_id: str) -> Optional[Dict[str, Any]]:
        return self._store.get(doc_id)

    def set_entities(self, doc_id: str, entities: Dict[str, Any]) -> None:
        if doc_id in self._store:
            self._store[doc_id]["entities"] = entities

    def set_summary(self, doc_id: str, summary: str) -> None:
        if doc_id in self._store:
            self._store[doc_id]["summary"] = summary

    def list_documents(self) -> Dict[str, str]:
        return {doc_id: doc["filename"] for doc_id, doc in self._store.items()}

    def delete(self, doc_id: str) -> bool:
        if doc_id in self._store:
            del self._store[doc_id]
            return True
        return False



document_store = DocumentStore()
