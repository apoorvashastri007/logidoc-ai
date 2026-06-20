#!/usr/bin/env bash
# Run the FastAPI backend with hot reload for local development.
set -e
cd "$(dirname "$0")"
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
