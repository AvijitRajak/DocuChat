
from langchain_huggingface import HuggingFaceEmbeddings

from rag_app.config import settings


def get_embedding_model():

    embeddings = HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={
            "device": "cpu"
        },
        encode_kwargs={
            "normalize_embeddings": True
        }
    )

    return embeddings
