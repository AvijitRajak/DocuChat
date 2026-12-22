
from qdrant_client import QdrantClient

from rag_app.config import settings

from langchain_qdrant import QdrantVectorStore

from rag_app.embeddings import get_embedding_model

import uuid

from qdrant_client.http import models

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

    if not chunks:
        raise ValueError("No document chunks provided.")

    embeddings = get_embedding_model()

    client = get_qdrant_client()

    source = chunks[0].metadata.get("source")

    if not source:
        raise ValueError("Document source metadata is missing.")

    # Make sure all chunks belong to the same PDF
    if any(chunk.metadata.get("source") != source for chunk in chunks):
        raise ValueError("All chunks must belong to the same PDF.")

    # Delete previously indexed chunks from this PDF
    client.delete(
        collection_name=settings.qdrant_collection_name,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="metadata.source",
                        match=models.MatchValue(value=source)
                    )
                ]
            )
        ),
        wait=True
    )

    # Connect to the existing collection
    vector_store = QdrantVectorStore.from_existing_collection(
        embedding=embeddings,
        collection_name=settings.qdrant_collection_name,
        url=settings.qdrant_url,
    )

    # Generate deterministic IDs
    ids = []

    for chunk in chunks:

        unique_string = (
            f"{source}|"
            f"{chunk.metadata.get('page', 0)}|"
            f"{chunk.page_content}"
        )

        chunk_id = str(
            uuid.uuid5(uuid.NAMESPACE_DNS, unique_string)
        )

        ids.append(chunk_id)

    # Insert the new chunks
    vector_store.add_documents(
        documents=chunks,
        ids=ids
    )

    client.close()

    return vector_store
