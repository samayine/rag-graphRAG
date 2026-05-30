"""
main.py — Biomedical RAG (Standard or Graph)

Usage:
    python main.py                                        # standard RAG
    python main.py --mode graph                           # graph RAG
    python main.py --mode graph -q "What treats diabetes?"
"""

import os
import sys
import argparse
from dotenv import load_dotenv
from google import genai

from data.biomedical_docs import DOCUMENTS, SAMPLE_QUESTIONS, ENTITY_TYPES
from standard_rag.pipeline import RAGPipeline
from graph_rag.pipeline import GraphRAGPipeline
from data.pdf_parser import load_and_chunk_pdf


def init_gemini():
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        sys.exit(
            "❌  GEMINI_API_KEY not found.\n"
            "    Copy .env.example → .env and add your key."
        )
    return genai.Client(api_key=api_key)


def run_standard(client, question):
    rag = RAGPipeline(client)
    pdf_chunks = load_and_chunk_pdf("data/longevity.pdf")
    rag.load_documents(pdf_chunks)

    print(f"\n❓ Question: {question}\n")
    result = rag.ask(question, k=3)

    print("📄 Retrieved chunks:")
    for i, (doc, score) in enumerate(
        zip(result["retrieved_docs"], result["scores"]), 1
    ):
        print(f"  {i}. [{score}] {doc[:90]}...")

    print(f"\n💬 Answer:\n{result['answer']}")


def run_graph(client, question):
    rag = GraphRAGPipeline(client, ENTITY_TYPES)

    pdf_chunks = load_and_chunk_pdf("data/longevity.pdf")
    rag.load_documents(pdf_chunks)

    print(f"\n❓ Question: {question}\n")
    result = rag.ask(question, k=3, hops=1)

    print("📄 Direct hits:")
    for i, (doc, score) in enumerate(
        zip(result["retrieved_docs"], result["scores"]), 1
    ):
        print(f"  {i}. [{score}] {doc[:90]}...")

    if result["graph_expanded_docs"]:
        print("\n🔗 Graph-expanded context:")
        for doc in result["graph_expanded_docs"]:
            print(f"  - {doc[:90]}...")

    if result["query_entities"]:
        print(f"\n🧬 Entities in query: {', '.join(result['query_entities'])}")
    if result["expanded_entities"]:
        print(f"🔀 Related concepts:  {', '.join(result['expanded_entities'][:8])}")

    print(f"\n💬 Answer:\n{result['answer']}")


def main():
    parser = argparse.ArgumentParser(description="Biomedical RAG Q&A")
    parser.add_argument(
        "--mode",
        "-m",
        choices=["standard", "graph"],
        default="standard",
        help="Which pipeline to use (default: standard)",
    )
    parser.add_argument(
        "--question", "-q", type=str, default=None, help="Ask a custom question"
    )
    args = parser.parse_args()

    client = init_gemini()
    question = args.question or SAMPLE_QUESTIONS[0]

    if args.mode == "graph":
        run_graph(client, question)
    else:
        run_standard(client, question)


if __name__ == "__main__":
    main()
