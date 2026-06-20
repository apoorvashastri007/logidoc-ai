
from __future__ import annotations

import logging

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
import io
import pandas as pd

from app.schemas import (
    UploadResponse,
    EntitiesResponse,
    SummaryResponse,
    QuestionRequest,
    AnswerResponse,
    DocumentListResponse,
)
from app.utils.parser import extract_text
from app.utils.store import document_store
from app.models.nlp_pipeline import extract_entities, summarize_text, answer_question

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("logidoc-ai")

app = FastAPI(
    title="LogiDoc AI",
    description="AI-powered document analysis for logistics documents (invoices, customs declarations).",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    if not file.filename.lower().endswith((".pdf", ".txt")):
        raise HTTPException(status_code=400, detail="Only .pdf and .txt files are supported.")

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        text = extract_text(file.filename, file_bytes)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if not text.strip():
        raise HTTPException(status_code=422, detail="No extractable text found in document.")

    doc_id = document_store.add_document(file.filename, text)
    logger.info(f"Uploaded document {doc_id} ({file.filename}), {len(text)} chars")

    return UploadResponse(
        document_id=doc_id,
        filename=file.filename,
        char_count=len(text),
        preview=text[:300],
    )


@app.get("/documents", response_model=DocumentListResponse)
def list_documents():
    return DocumentListResponse(documents=document_store.list_documents())


@app.get("/documents/{doc_id}")
def get_document(doc_id: str):
    doc = document_store.get(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"document_id": doc_id, "filename": doc["filename"], "text": doc["text"]}


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str):
    if not document_store.delete(doc_id):
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"detail": "Document deleted."}


@app.post("/entities/{doc_id}", response_model=EntitiesResponse)
def get_entities(doc_id: str):
    doc = document_store.get(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    if doc["entities"] is None:
        try:
            result = extract_entities(doc["text"])
        except Exception as e:
            logger.exception("Entity extraction failed")
            raise HTTPException(status_code=500, detail=f"Entity extraction failed: {e}")
        document_store.set_entities(doc_id, result)
    else:
        result = doc["entities"]

    return EntitiesResponse(
        document_id=doc_id,
        generic_entities=result["generic_entities"],
        logistics_fields=result["logistics_fields"],
    )


@app.post("/summarize/{doc_id}", response_model=SummaryResponse)
def get_summary(doc_id: str):
    doc = document_store.get(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    if doc["summary"] is None:
        try:
            summary = summarize_text(doc["text"])
        except Exception as e:
            logger.exception("Summarization failed")
            raise HTTPException(status_code=500, detail=f"Summarization failed: {e}")
        document_store.set_summary(doc_id, summary)
    else:
        summary = doc["summary"]

    return SummaryResponse(document_id=doc_id, summary=summary)


@app.get("/entities/{doc_id}/export")
def export_entities_csv(doc_id: str):
    doc = document_store.get(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    if doc["entities"] is None:
        try:
            result = extract_entities(doc["text"])
        except Exception as e:
            logger.exception("Entity extraction failed")
            raise HTTPException(status_code=500, detail=f"Entity extraction failed: {e}")
        document_store.set_entities(doc_id, result)
    else:
        result = doc["entities"]

    rows = []
    for field, values in result["logistics_fields"].items():
        for v in values:
            rows.append({"category": "logistics_field", "type": field, "value": v, "confidence": ""})
    for ent in result["generic_entities"]:
        rows.append({"category": "generic_entity", "type": ent["label"], "value": ent["text"], "confidence": ent["score"]})

    df = pd.DataFrame(rows, columns=["category", "type", "value", "confidence"])
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    buffer.seek(0)

    return StreamingResponse(
        iter([buffer.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=entities_{doc_id}.csv"},
    )


@app.post("/ask", response_model=AnswerResponse)
def ask_question(payload: QuestionRequest):
    doc = document_store.get(payload.document_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    try:
        result = answer_question(payload.question, doc["text"])
    except Exception as e:
        logger.exception("QA failed")
        raise HTTPException(status_code=500, detail=f"Question answering failed: {e}")

    return AnswerResponse(
        document_id=payload.document_id,
        question=payload.question,
        answer=result["answer"],
        confidence=result["score"],
    )
