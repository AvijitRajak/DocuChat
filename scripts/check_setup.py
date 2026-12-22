
from rag_app.config import settings
from rag_app.embeddings import get_embedding_model
from rag_app.vectorstore import get_qdrant_client


def main():

    print("\n--- Checking Application Configuration ---")

    print("Qdrant URL:", settings.qdrant_url)
    print("Collection:", settings.qdrant_collection_name)
    print("Embedding Model:", settings.embedding_model)

    print("\n--- Checking Embedding Model ---")

    embeddings = get_embedding_model()

    vector = embeddings.embed_query(
        "What is the onboarding process?"
    )

    print("Embedding generated successfully!")
    print("Vector dimensions:", len(vector))

    print("\n--- Checking Qdrant Connection ---")

    client = get_qdrant_client()

    collections = client.get_collections()

    print("Connected to Qdrant successfully!")
    print("Existing collections:", collections.collections)

    client.close()

    print("\nAll checks completed successfully!")


if __name__ == "__main__":
    main()
