from unittest.mock import patch

from langchain_core.documents import Document

from rag_app.retrieval import retrieve_documents


@patch("rag_app.retrieval.get_vector_store")
def test_retrieve_documents_returns_results(mock_get_vector_store):

    mock_documents = [
        (
            Document(
                page_content="The onboarding process takes five days.",
                metadata={"source": "sample.pdf", "page": 0}
            ),
            0.85
        )
    ]

    mock_vector_store = mock_get_vector_store.return_value

    mock_vector_store.similarity_search_with_score.return_value = (
        mock_documents
    )

    results = retrieve_documents("How long is onboarding?", k=3)

    assert len(results) == 1
    assert results[0][0].page_content == (
        "The onboarding process takes five days."
    )

    mock_vector_store.similarity_search_with_score.assert_called_once_with(
        query="How long is onboarding?",
        k=3
    )


@patch("rag_app.retrieval.get_vector_store")
def test_retrieve_documents_returns_empty_list(mock_get_vector_store):

    mock_vector_store = mock_get_vector_store.return_value

    mock_vector_store.similarity_search_with_score.return_value = []

    results = retrieve_documents("Unknown question")

    assert results == []