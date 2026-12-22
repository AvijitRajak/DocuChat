
from rag_app.retrieval import retrieve_documents


def main():

    query = input("\nEnter your question: ")

    print("\nSearching relevant documents...\n")

    results = retrieve_documents(query, k=3)

    if not results:
        print("No relevant documents found.")
        return

    for index, (document, score) in enumerate(results, start=1):

        print(f"\n{'=' * 60}")
        print(f"RESULT {index}")
        print(f"{'=' * 60}")

        print(f"Similarity score: {score}")

        print(f"Source: {document.metadata.get('source', 'Unknown')}")

        page = document.metadata.get("page")

        if page is not None:
            print(f"Page: {page + 1}")

        print("\nContent:")
        print(document.page_content)


if __name__ == "__main__":
    main()
