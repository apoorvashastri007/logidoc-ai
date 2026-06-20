# LogiDoc AI — Logistics Document Intelligence Platform

AI-powered document analysis tool that extracts entities, generates summaries, and answers natural language questions from logistics documents (shipping invoices, customs declarations) using HuggingFace Transformers and BERT, served via a FastAPI backend and queried in real time from a Streamlit frontend.

## Architecture

```
┌─────────────────┐      REST/JSON       ┌──────────────────────┐
│  Streamlit UI    │ ───────────────────► │   FastAPI Backend     │
│  (frontend/)     │ ◄─────────────────── │   (backend/)          │
└─────────────────┘                      │                        │
                                          │  ┌──────────────────┐  │
                                          │  │ PyMuPDF parser    │  │
                                          │  └──────────────────┘  │
                                          │  ┌──────────────────┐  │
                                          │  │ BERT NER pipeline │  │
                                          │  │ + logistics regex │  │
                                          │  └──────────────────┘  │
                                          │  ┌──────────────────┐  │
                                          │  │ BART summarizer   │  │
                                          │  └──────────────────┘  │
                                          │  ┌──────────────────┐  │
                                          │  │ DistilBERT QA     │  │
                                          │  └──────────────────┘  │
                                          └──────────────────────┘
```

Model inference is decoupled from the API layer (`app/models/nlp_pipeline.py`), so the frontend and backend scale independently and models can be swapped without touching route logic.

## Tech Stack

Python, HuggingFace Transformers, BERT, FastAPI, Streamlit, Pandas, PyMuPDF.

## Features

- **Entity extraction** — BERT-based NER (`dslim/bert-base-NER`) for generic entities (people, orgs, locations) plus a regex layer tuned for logistics documents (invoice numbers, HS codes, container numbers, bills of lading, currency amounts, dates, weights, ports).
- **Summarization** — abstractive summaries via DistilBART (`sshleifer/distilbart-cnn-12-6`).
- **Question answering** — extractive QA via DistilBERT fine-tuned on SQuAD, so you can ask things like "What is the HS code?" or "Who is the consignee?" directly against the document text.
- **PDF + TXT ingestion** — PyMuPDF extracts text (and per-page layout blocks) from PDFs.
- **REST API** — fully documented via FastAPI's auto-generated OpenAPI/Swagger UI at `/docs`.

## Project Structure

```
logidoc-ai/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI app + routes
│   │   ├── schemas.py           # Pydantic request/response models
│   │   ├── models/
│   │   │   └── nlp_pipeline.py  # NER, summarization, QA, logistics regex
│   │   └── utils/
│   │       ├── parser.py        # PyMuPDF text extraction
│   │       └── store.py         # in-memory document store
│   ├── requirements.txt
│   ├── Dockerfile
│   └── run.sh
├── frontend/
│   ├── app.py                   # Streamlit UI
│   ├── requirements.txt
│   ├── Dockerfile
│   └── run.sh
├── sample_docs/
│   └── sample_invoice.txt       # example shipping invoice for testing
├── docker-compose.yml
└── README.md
```

## Setup

### Option A — local virtualenv

```bash
# Backend
cd backend
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
./run.sh                      # serves on http://localhost:8000, docs at /docs

# Frontend (in a second terminal)
cd frontend
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
./run.sh                      # serves on http://localhost:8501
```

The first request that triggers NER/summarization/QA will download the relevant HuggingFace model weights (a few hundred MB each) and cache them under `~/.cache/huggingface`.

### Option B — Docker Compose

```bash
docker-compose up --build
```

Backend → http://localhost:8000 (docs at `/docs`)
Frontend → http://localhost:8501

If running the frontend container against a backend on a different host, set `LOGIDOC_API_URL`.

## API Reference

| Method | Endpoint              | Description                                      |
|--------|------------------------|---------------------------------------------------|
| POST   | `/upload`              | Upload a PDF/TXT document, returns `document_id`  |
| GET    | `/documents`           | List uploaded documents                           |
| GET    | `/documents/{doc_id}`  | Fetch raw extracted text                          |
| DELETE | `/documents/{doc_id}`  | Remove a document                                 |
| POST   | `/entities/{doc_id}`   | Run NER + logistics field extraction              |
| POST   | `/summarize/{doc_id}`  | Generate abstractive summary                      |
| POST   | `/ask`                 | `{document_id, question}` → extractive answer     |
| GET    | `/health`              | Health check                                      |

### Example

```bash
curl -F "file=@sample_docs/sample_invoice.txt" http://localhost:8000/upload
# { "document_id": "abc12345", "filename": "sample_invoice.txt", ... }

curl -X POST http://localhost:8000/entities/abc12345
curl -X POST http://localhost:8000/summarize/abc12345
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"document_id": "abc12345", "question": "What is the HS code?"}'
```

## Notes on the logistics field extractor

Generic BERT-NER models are trained on news-style corpora (CoNLL-03: people, organizations, locations, misc.) and don't recognize invoice numbers, HS codes, container numbers, or shipping-specific date/weight formats. `nlp_pipeline.py` adds a regex layer (`LOGISTICS_PATTERNS`) tuned to common invoice/customs phrasing, run alongside the BERT model so both generic and domain-specific entities are returned together. Patterns can be extended in one place to support new document templates.

## Extending this project

- Swap the in-memory `DocumentStore` for Redis/Postgres for persistence across restarts.
- Fine-tune a NER model on annotated logistics documents instead of relying solely on regex for domain fields.
- Add authentication and per-user document isolation for multi-tenant use.
- Batch-process multiple documents and export extracted fields as a Pandas DataFrame / CSV for downstream analytics.
