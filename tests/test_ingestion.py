import pytest

from langchain_core.documents import Document

from rag_app.ingestion import load_pdf, split_documents


def test_split_documents_returns_chunks():

    document = Document(
        page_content="This is a sample document. " * 100,
        metadata={"source": "sample.pdf", "page": 0}
    )

    chunks = split_documents([document])

    assert len(chunks) > 1

    for chunk in chunks:
        assert chunk.page_content.strip()
        assert chunk.metadata["source"] == "sample.pdf"
        assert chunk.metadata["page"] == 0


def test_split_documents_with_empty_list():

    chunks = split_documents([])

    assert chunks == []


def test_load_pdf_raises_error_for_missing_file():

    with pytest.raises(FileNotFoundError):
        load_pdf("nonexistent.pdf")


def test_load_pdf_rejects_non_pdf_file(tmp_path):

    text_file = tmp_path / "sample.txt"
    text_file.write_text("This is not a PDF.")

    with pytest.raises(ValueError):
        load_pdf(str(text_file))