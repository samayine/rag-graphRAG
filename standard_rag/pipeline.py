"""
Standard RAG Pipeline
---------------------
Implements a basic Retrieval-Augmented Generation pipeline:
  1. Embed documents with a local SentenceTransformer model
  2. Embed the query and find top-k most similar documents (cosine similarity)
  3. Build a prompt with retrieved context
  4. Call Gemini to generate an answer
"""

import numpy as np
from google import genai
from sentence_transformers import SentenceTransformer


class RAGPipeline:
    def __init__(self, gemini_client):
        """
        Args:
            gemini_client: An authenticated google.generativeai client instance.
        """
        # Local embedding model — no API calls, no quota usage
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        self.client = gemini_client

        self.models_to_try = [
            'models/gemini-2.0-flash-lite',
            'models/gemini-2.0-flash',
            'models/gemini-2.5-flash',
        ]

        # In-memory document store
        self.documents: list[str] = []
        self.vectors: list[np.ndarray] = []

        print("Standard RAGPipeline ready ✅")

    # ------------------------------------------------------------------ #
    #  Indexing                                                            #
    # ------------------------------------------------------------------ #

    def load_documents(self, texts: list[str]) -> None:
        """Embed and store a list of text documents."""
        self.documents = []
        self.vectors = []

        print(f"Embedding {len(texts)} documents...")
        embeddings = self.embedder.encode(texts, show_progress_bar=True)

        for text, vector in zip(texts, embeddings):
            self.documents.append(text)
            self.vectors.append(vector)

        print(f"Stored {len(self.documents)} documents ✅")

    # ------------------------------------------------------------------ #
    #  Retrieval                                                           #
    # ------------------------------------------------------------------ #

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    def _search(self, query_vector: np.ndarray, k: int) -> list[tuple[float, str]]:
        """Return the top-k most similar (score, document) pairs."""
        scores = [
            (self._cosine_similarity(query_vector, vec), doc)
            for vec, doc in zip(self.vectors, self.documents)
        ]
        scores.sort(key=lambda x: x[0], reverse=True)
        return scores[:k]

    # ------------------------------------------------------------------ #
    #  Generation                                                          #
    # ------------------------------------------------------------------ #

    def _build_prompt(self, query: str, results: list[tuple[float, str]]) -> str:
        context = "\n".join(f"- {doc}" for _, doc in results)
        return f"""You are a helpful biomedical assistant. Use the provided context to answer the question accurately.
If the answer is not in the context, say 'I do not have enough information.'

Context:
{context}

Question:
{query}

Answer:"""

    def _call_gemini(self, prompt: str) -> str:
        for model_name in self.models_to_try:
            try:
                response = self.client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                return response.text
            except Exception as e:
                if '429' in str(e):
                    print(f"  ⚠ Quota exhausted for {model_name}, trying next...")
                else:
                    return f"Unexpected error with {model_name}: {e}"

        return "All models quota exhausted. Please wait and retry."

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def ask(self, query: str, k: int = 3) -> dict:
        """
        Run the full RAG pipeline for a query.

        Returns a dict with:
            - answer (str): the generated answer
            - retrieved_docs (list[str]): the chunks used as context
            - scores (list[float]): their similarity scores
        """
        if not self.documents:
            raise RuntimeError("No documents loaded. Call load_documents() first.")

        query_vector = self.embedder.encode(query)
        results = self._search(query_vector, k)
        prompt = self._build_prompt(query, results)
        answer = self._call_gemini(prompt)

        return {
            "answer": answer,
            "retrieved_docs": [doc for _, doc in results],
            "scores": [round(score, 4) for score, _ in results],
        }
