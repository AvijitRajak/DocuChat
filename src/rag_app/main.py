import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException

from rag_app.ingestion import load_pdf, split_documents
from rag_app.vectorstore import create_vector_store

import uuid
from rag_app.generation import generate_answer
from pydantic import BaseModel

app = FastAPI(
    title="DocuChat API",
    description="An AI-powered document question-answering system using RAG.",
    version="1.0.0"
)

class ChatRequest(BaseModel):
    question: str

@app.get("/")
def root():
    return {
        "message": "Welcome to DocuChat API!",
        "status": "running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }


@app.post("/ingest")
def ingest_pdf(file: UploadFile = File(...)):

    if not file.filename or Path(file.filename).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported."
        )

    try:
        with tempfile.TemporaryDirectory() as temp_dir:

            pdf_path = Path(temp_dir) / "uploaded.pdf"

            with pdf_path.open("wb") as buffer:
                shutil.copyfileobj(file.file, buffer)

            documents = load_pdf(str(pdf_path))

            # Give this uploaded PDF a unique identifier.
            document_id = str(uuid.uuid4())

            # Preserve the original filename for displaying sources.
            for document in documents:
                document.metadata["source"] = document_id
                document.metadata["filename"] = file.filename

            chunks = split_documents(documents)

            if not chunks:
                raise HTTPException(
                    status_code=400,
                    detail="No text could be extracted from the PDF."
                )

            create_vector_store(chunks)

            return {
                "message": "PDF ingested successfully.",
                "filename": file.filename,
                "pages_processed": len(documents),
                "chunks_created": len(chunks)
            }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"PDF ingestion failed: {str(e)}"
        )

    finally:
        file.file.close()


@app.post("/chat")
def chat(request: ChatRequest):

    try:
        result = generate_answer(request.question)

        return result

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Answer generation failed: {str(e)}"
        )