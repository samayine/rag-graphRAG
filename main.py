"""
main.py — Standard RAG on a Biomedical Dataset
------------------------------------------------
Loads a small set of biomedical documents, embeds them locally,
and answers questions using Gemini as the language model.

Usage:
    python main.py
    python main.py --question "How do statins lower cholesterol?"
"""

import os
import sys
import argparse
from dotenv import load_dotenv
import google.generativeai as genai

from data.biomedical_docs import DOCUMENTS, SAMPLE_QUESTIONS
from standard_rag.pipeline import RAGPipeline


def init_gemini():
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        sys.exit(
            "❌  GEMINI_API_KEY not found.\n"
            "    Copy .env.example → .env and add your key."
        )
    genai.configure(api_key=api_key)
    return genai


def main():
    parser = argparse.ArgumentParser(description="Standard RAG — Biomedical Q&A")
    parser.add_argument("--question", "-q", type=str, default=None,
                        help="Ask a custom question")
    args = parser.parse_args()

    # 1. Connect to Gemini
    client = init_gemini()

    # 2. Build the RAG pipeline
    rag = RAGPipeline(client)

    # 3. Load the biomedical documents
    rag.load_documents(DOCUMENTS)

    # 4. Pick a question
    question = args.question or SAMPLE_QUESTIONS[0]
    print(f"\n❓ Question: {question}\n")

    # 5. Ask and display the result
    result = rag.ask(question, k=3)

    print("📄 Retrieved chunks:")
    for i, (doc, score) in enumerate(zip(result["retrieved_docs"], result["scores"]), 1):
        print(f"  {i}. [{score}] {doc[:90]}...")

    print(f"\n💬 Answer:\n{result['answer']}")


if __name__ == "__main__":
    main()
