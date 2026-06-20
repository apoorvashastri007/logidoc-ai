
from __future__ import annotations

import io
from typing import List, Dict

import fitz  


def extract_text_from_pdf_bytes(file_bytes: bytes) -> str:
   
    text_chunks: List[str] = []
    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        for page in doc:
            text_chunks.append(page.get_text("text"))
    return "\n".join(text_chunks).strip()


def extract_pages_with_layout(file_bytes: bytes) -> List[Dict]:
   
    pages = []
    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        for page_num, page in enumerate(doc):
            blocks = page.get_text("blocks")  # (x0, y0, x1, y1, text, block_no, block_type)
            pages.append({
                "page_number": page_num + 1,
                "text": page.get_text("text"),
                "blocks": [
                    {"bbox": b[:4], "text": b[4].strip()}
                    for b in blocks if b[4].strip()
                ],
            })
    return pages


def extract_text(filename: str, file_bytes: bytes) -> str:
   
    lower = filename.lower()
    if lower.endswith(".pdf"):
        return extract_text_from_pdf_bytes(file_bytes)
    elif lower.endswith(".txt"):
        return file_bytes.decode("utf-8", errors="ignore")
    else:
        raise ValueError(f"Unsupported file type: {filename}")
