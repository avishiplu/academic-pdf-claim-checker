# src/app.py
from __future__ import annotations

import sys
sys.path.append("src")

from rag import grounded_answer


def main() -> None:
    print("Academic PDF Claim-Checker RAG (CLI)")
    print("Type 'exit' to quit.\n")

    while True:
        question = input("Enter your question/claim (type 'exit' to quit): ").strip()

        if not question:
            print("⚠️ Empty input. Please try again.\n")
            continue

        if question.lower() == "exit":
            print("Bye 👋")
            break

        result = grounded_answer(question)

        print("\n--- RAG Answer ---")
        print("Q:", result.get("question"))
        print("\nA:\n", result.get("answer"))

        citations = result.get("citations", [])
        print("\n--- Sources ---")

        if not citations:
            print("No sources available.")
        else:
            seen = set()
            cleaned = []

            for c in citations:
                source = c.get("source") or c.get("source_file") or "Unknown source"
                page = c.get("page", "N/A")
                key = (source, page)

                if key not in seen:
                    seen.add(key)
                    cleaned.append((source, page))

            for i, (source, page) in enumerate(cleaned, start=1):
                print(f"{i}. {source} | page: {page}")



        print("\n")



if __name__ == "__main__":
    main()
