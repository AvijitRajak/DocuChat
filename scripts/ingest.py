
from rag_app.ingestion import load_pdf, split_documents
from rag_app.vectorstore import create_vector_store


def main():

    pdf_path = "data/TCS_Joiner_Guidebook.pdf"

    print("Loading PDF...")

    documents = load_pdf(pdf_path)

    print(f"Pages loaded: {len(documents)}")

    print("\nSplitting documents...")

    chunks = split_documents(documents)

    print(f"Total chunks created: {len(chunks)}")

    print("\nIndexing documents in Qdrant...")

    vector_store = create_vector_store(chunks)

    print("\nDocuments successfully indexed!")

    return vector_store


if __name__ == "__main__":
    main()
