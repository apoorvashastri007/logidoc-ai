
from __future__ import annotations

import re
from functools import lru_cache
from typing import List, Dict, Any

from transformers import pipeline


NER_MODEL = "dslim/bert-base-NER"
SUMMARIZATION_MODEL = "sshleifer/distilbart-cnn-12-6"
QA_MODEL = "distilbert-base-cased-distilled-squad"

MAX_SUMMARY_INPUT_CHARS = 3000   
MAX_QA_CONTEXT_CHARS = 4000     


@lru_cache(maxsize=1)
def get_ner_pipeline():
    return pipeline("ner", model=NER_MODEL, aggregation_strategy="simple")


@lru_cache(maxsize=1)
def get_summarizer_pipeline():
    return pipeline("summarization", model=SUMMARIZATION_MODEL)


@lru_cache(maxsize=1)
def get_qa_pipeline():
    return pipeline("question-answering", model=QA_MODEL)



LOGISTICS_PATTERNS = {
    "invoice_number": r"\bInvoice\s*(?:No\.?|Number|#)?\s*[:\-]\s*([A-Z0-9\-/]{4,20})\b",
    "hs_code": r"\bHS\s*Code\s*[:\-]?\s*(\d{4,10}(?:\.\d{2,4})?)\b",
    "container_number": r"\b([A-Z]{4}\d{7})\b",
    "bill_of_lading": r"\b(?:B/?L|Bill\s+of\s+Lading)\s*(?:No\.?|Number)?\s*[:\-]\s*([A-Z0-9\-/]{4,20})\b",
    "currency_amount": r"\b(USD|EUR|GBP|INR|\$|€|£)\s?([\d,]+\.\d{2}|\d[\d,]*)\b",
    "date": r"\b(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4}|\d{4}-\d{2}-\d{2}|[A-Z][a-z]{2,8}\s\d{1,2},?\s\d{4})\b",
    "weight": r"\b([\d,]+(?:\.\d+)?)\s?(kg|kgs|lbs|tons?|MT)\b",
    "port": r"\bPort of (Loading|Discharge)\s*[:\-]?\s*([A-Za-z][A-Za-z\s]{2,30}?)(?=,|\s*\n|\.\s|$)",
}


def extract_logistics_fields(text: str) -> Dict[str, List[str]]:
    """Apply regex patterns tuned for shipping/customs documents."""
    results: Dict[str, List[str]] = {}
    for field, pattern in LOGISTICS_PATTERNS.items():
        matches = re.findall(pattern, text, flags=re.IGNORECASE)
        if matches:
            cleaned = []
            for m in matches:
                if isinstance(m, tuple):
                    cleaned.append(" ".join(part for part in m if part).strip())
                else:
                    cleaned.append(m.strip())
            # de-duplicate while preserving order
            seen = set()
            deduped = [c for c in cleaned if not (c in seen or seen.add(c))]
            results[field] = deduped[:10]
    return results


def extract_entities(text: str) -> Dict[str, Any]:
   
    ner = get_ner_pipeline()
    
    chunks = _chunk_text(text, max_chars=2000)

    generic_entities: List[Dict[str, Any]] = []
    for chunk in chunks:
        if not chunk.strip():
            continue
        raw = ner(chunk)
        for ent in raw:
            generic_entities.append({
                "text": ent["word"],
                "label": ent["entity_group"],
                "score": round(float(ent["score"]), 4),
            })

    
    seen = set()
    deduped_generic = []
    for ent in generic_entities:
        key = (ent["text"].lower(), ent["label"])
        if key not in seen:
            seen.add(key)
            deduped_generic.append(ent)

    logistics_fields = extract_logistics_fields(text)

    return {
        "generic_entities": deduped_generic,
        "logistics_fields": logistics_fields,
    }


def summarize_text(text: str, max_length: int = 130, min_length: int = 30) -> str:
    
    summarizer = get_summarizer_pipeline()
    truncated = text[:MAX_SUMMARY_INPUT_CHARS]
    if len(truncated.split()) < 20:
        return truncated  
    result = summarizer(truncated, max_length=max_length, min_length=min_length, do_sample=False)
    return result[0]["summary_text"]


def answer_question(question: str, context: str) -> Dict[str, Any]:
    """Run extractive QA over the document text."""
    qa = get_qa_pipeline()
    truncated_context = context[:MAX_QA_CONTEXT_CHARS]
    result = qa(question=question, context=truncated_context)
    return {
        "answer": result["answer"],
        "score": round(float(result["score"]), 4),
        "start": result["start"],
        "end": result["end"],
    }


def _chunk_text(text: str, max_chars: int = 2000) -> List[str]:
    
    chunks = []
    while text:
        if len(text) <= max_chars:
            chunks.append(text)
            break
        split_at = text.rfind(" ", 0, max_chars)
        if split_at == -1:
            split_at = max_chars
        chunks.append(text[:split_at])
        text = text[split_at:]
    return chunks
