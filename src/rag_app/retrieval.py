
from langchain_qdrant import QdrantVectorStore

from rag_app.config import settings
from rag_app.embeddings import get_embedding_model


def get_vector_store():

    embeddings = get_embedding_model()

    vector_store = QdrantVectorStore.from_existing_collection(
        embedding=embeddings,
        collection_name=settings.qdrant_collection_name,
        url=settings.qdrant_url,
    )

    return vector_store


def retrieve_documents(query: str, k: int = 3):

    vector_store = get_vector_store()

    results = vector_store.similarity_search_with_score(
        query=query,
        k=k
    )

    return results
