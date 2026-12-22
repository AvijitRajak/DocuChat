from rag_app.generation import generate_answer


def main():

    print("\n========== DocuChat ==========")
    print("Ask questions about your document.")
    print("Type 'exit' to quit.")

    while True:

        question = input("\nYou: ").strip()

        if question.lower() == "exit":
            print("Goodbye!")
            break

        if not question:
            continue

        print("\nGenerating answer...\n")

        try:
            result = generate_answer(question)

            print("DocuChat:", result["answer"])

            print("\nSources:")

            for source in result["sources"]:
                print(
                    f"- {source['source']} "
                    f"(Page {source['page']})"
                )

        except Exception as error:
            print(f"An error occurred: {error}")


if __name__ == "__main__":
    main()