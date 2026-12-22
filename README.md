# DocuChat — AI-Powered Document Q&A System

DocuChat is an AI-powered PDF question-answering application built using **Retrieval-Augmented Generation (RAG)**. It allows users to upload PDF documents, retrieve relevant information using semantic search, and get context-aware answers powered by an LLM.

## Features

- PDF document ingestion and text extraction.
- Text chunking with overlapping segments.
- Local embedding generation using Hugging Face.
- Vector storage and semantic search using Qdrant.
- Context-aware answer generation using Groq.
- Source attribution with document filenames and page numbers.
- REST API built with FastAPI.
- Automated testing using Pytest.

## Tech Stack

- **Language:** Python
- **Framework:** FastAPI, LangChain
- **Embeddings:** Hugging Face (`all-MiniLM-L6-v2`)
- **Vector Database:** Qdrant
- **LLM:** Groq
- **PDF Processing:** PyMuPDF
- **Testing:** Pytest
- **Deployment Support:** Docker

## Architecture

**Ingestion Pipeline:**

PDF Upload → Text Extraction → Chunking → Embeddings → Qdrant

**Question Answering Pipeline:**

User Query → Semantic Search → Context Retrieval → Groq LLM → Answer with Sources

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/AvijitRajak/DocuChat.git
cd DocuChat
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy `.env.example` to `.env` and add your Groq API key.

```powershell
Copy-Item .env.example .env
```

### 5. Start Qdrant

```bash
docker compose up -d
```

### 6. Run the API

```powershell
$env:PYTHONPATH = "src"
uvicorn rag_app.main:app --reload --app-dir src
```

Open the interactive API documentation:

http://127.0.0.1:8000/docs

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API welcome message |
| GET | `/health` | Health check |
| POST | `/ingest` | Upload and index a PDF |
| POST | `/chat` | Ask questions about documents |

## Running Tests

Run the complete test suite:

```bash
python -m pytest -v
```

## Future Improvements

- Document-specific question answering.
- Improved PDF parsing.
- API authentication and security.
- Frontend interface.
- Automated CI/CD with GitHub Actions.

## Author

Developed to explore RAG systems, semantic search, vector databases, LLM integration, and backend API development.