from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from rag_app.generation import generate_answer


@patch("rag_app.generation.retrieve_documents")
@patch("rag_app.generation.get_llm")
def test_generate_answer_returns_answer_and_sources(
    mock_get_llm,
    mock_retrieve_documents
):

    document = Document(
        page_content="The onboarding process takes five days.",
        metadata={"source": "sample.pdf", "page": 0}
    )

    mock_retrieve_documents.return_value = [
        (document, 0.85)
    ]

    fake_llm = RunnableLambda(
        lambda prompt: "The onboarding process takes five days."
    )

    mock_get_llm.return_value = fake_llm

    result = generate_answer("How long is onboarding?")

    assert result["answer"] == (
        "The onboarding process takes five days."
    )

    assert result["sources"] == [
        {
            "source": "sample.pdf",
            "page": 1
        }
    ]


@patch("rag_app.generation.retrieve_documents")
@patch("rag_app.generation.get_llm")
def test_generate_answer_when_no_documents_found(
    mock_get_llm,
    mock_retrieve_documents
):

    mock_retrieve_documents.return_value = []

    result = generate_answer("Unknown question")

    assert result["answer"] == (
        "I couldn't find relevant information in the document."
    )

    assert result["sources"] == []

    mock_get_llm.assert_not_called()