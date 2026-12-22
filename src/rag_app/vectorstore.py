
from qdrant_client import QdrantClient

from rag_app.config import settings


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
