# SolarCare AI

SolarCare AI is a local-first assistant for solar inverter PDF manuals. It extracts text from PDFs, chunks and embeds it locally, stores vectors in persistent ChromaDB, runs hybrid retrieval (semantic + BM25 + fusion + reranking), and generates evidence-based answers with Gemini. It also compares manuals and generates PDF/CSV reports.

## Features

- Dashboard with live statistics from the local registry and ChromaDB
- PDF upload, parsing, chunking, embedding, and persistent indexing
- Duplicate detection by SHA-256
- Hybrid retrieval: semantic search, BM25, reciprocal rank fusion, cross-encoder reranking
- Evidence sufficiency checks before answering
- Gemini answers with citation validation
- Multi-manual comparison
- PDF report and CSV inventory export
- Settings, health checks, and runtime tuning
- Secret redaction in logs

## Requirements

- Python 3.11 or 3.12
- Internet access for the first download of embedding/reranker models and for Gemini API calls
- A Google Gemini API key for written answers (retrieval works without it)

## Windows setup

```bat
cd C:\Users\Ammu\Desktop\buff\solarcare-ai
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env
```

Edit `.env` and set at least:

```env
GEMINI_API_KEY=your_key_here
```

Then run:

```bat
.venv\Scripts\python.exe -m streamlit run app.py
```

Open:

```text
http://127.0.0.1:8501
```

## Configuration

All settings are read from environment variables or `.env`. See `.env.example` for the full list. Important variables:

- `GEMINI_API_KEY`: Gemini API key. Leave empty to use retrieval only.
- `GEMINI_MODEL`: default `gemini-2.5-flash`
- `CHROMA_PATH`: persistent ChromaDB directory, default `storage/chroma`
- `DATA_RAW_DIR`: uploaded PDF directory, default `data/raw`
- `DATA_PROCESSED_DIR`: registry directory, default `data/processed`
- `ENABLE_RERANKER`: default `true`

The API key can also be entered for one browser session in Settings. Session keys are kept in memory only and are not written to `.env`.

## Tests

Run the automated tests:

```bat
.venv\Scripts\python.exe -m pytest -q
```

Compile check:

```bat
.venv\Scripts\python.exe -m compileall -q src app.py
```

Dependency check:

```bat
.venv\Scripts\python.exe -m pip check
```

## Data and persistence

- Uploaded PDFs are stored in `data/raw`.
- The document registry is stored in `data/processed/registry.json`.
- Vectors are stored in `storage/chroma`.
- These directories persist across application restarts.
- Deleting a manual removes its vectors, registry entry, and original PDF when it is under `data/raw`.

## Security notes

- Do not commit `.env`.
- API keys entered in the UI are session-only.
- Logs use a secret filter when logging is configured.
- Uploaded filenames are sanitized.
- PDF deletion only removes files under `data/raw`.

## Deployment with Docker

Build and run:

```bat
docker build -t solarcare-ai .
docker run -p 8501:8501 -v solarcare-data:/app/storage -v solarcare-raw:/app/data solarcare-ai
```

Or with Compose:

```bat
docker compose up --build
```

Set environment variables in `.env` or your deployment platform. Required for written answers:

- `GEMINI_API_KEY`

## Remaining limitations

- Written AI answers require a valid Gemini API key.
- Scanned/image-only PDFs need OCR before upload.
- The first run downloads embedding and reranker models from Hugging Face.
- No multi-user authentication or role-based access is included.
- Clean-environment installation was not executed in this audit; dependency resolution was verified with `pip check` in the existing Python 3.11 environment.
PY