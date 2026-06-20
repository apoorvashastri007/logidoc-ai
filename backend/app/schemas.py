
from __future__ import annotations

from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    char_count: int
    preview: str


class EntitiesResponse(BaseModel):
    document_id: str
    generic_entities: List[Dict[str, Any]]
    logistics_fields: Dict[str, List[str]]


class SummaryResponse(BaseModel):
    document_id: str
    summary: str


class QuestionRequest(BaseModel):
    document_id: str
    question: str = Field(..., min_length=3)


class AnswerResponse(BaseModel):
    document_id: str
    question: str
    answer: str
    confidence: float


class DocumentListResponse(BaseModel):
    documents: Dict[str, str]


class ErrorResponse(BaseModel):
    detail: str
