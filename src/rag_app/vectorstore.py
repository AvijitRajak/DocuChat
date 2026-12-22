
from qdrant_client import QdrantClient

from rag_app.config import settings

from langchain_qdrant import QdrantVectorStore

from rag_app.embeddings import get_embedding_model


def get_qdrant_client():

    api_key = (
        settings.qdrant_api_key.get_secret_value()
        if settings.qdrant_api_key
        else None
    )

    client = QdrantClient(
        url=settings.qdrant_url,
        api_key=api_key,
    )

    return client

def create_vector_store(chunks):

    embeddings = get_embedding_model()

    vector_store = QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        url=settings.qdrant_url,
        collection_name=settings.qdrant_collection_name,
    )

    return vector_store
