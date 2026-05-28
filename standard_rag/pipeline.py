"""
Standard RAG Pipeline — vector search backed by ChromaDB.

Embeds documents using local SentenceTransformer embeddings, stores them in
a ChromaDB collection, and queries them using approximate nearest neighbors.
"""

import numpy as np
import chromadb
from sentence_transformers import SentenceTransformer


class RAGPipeline:
    def __init__(self, gemini_client, persist_path: str = None):
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        self.client = gemini_client

        # cheaper models first, fall back on quota errors
        self.models = [
            "models/gemini-2.0-flash-lite",
            "models/gemini-2.0-flash",
            "models/gemini-2.5-flash",
        ]

        # ChromaDB — persists to disk if a path is given, otherwise in-memory
        if persist_path:
            self.chroma = chromadb.PersistentClient(path=persist_path)
        else:
            self.chroma = chromadb.EphemeralClient()

        self.collection = self.chroma.get_or_create_collection(
            name="biomedical_docs",
            metadata={"hnsw:space": "cosine"},
        )

        print("RAGPipeline ready ✅")

    # --- indexing -------------------------------------------------------------

    def load_documents(self, texts: list[str]) -> None:
        """Embed and store documents. Resets any previous state."""
        # reset the collection so re-indexing doesn't accumulate duplicates
        self.chroma.delete_collection("biomedical_docs")
        self.collection = self.chroma.get_or_create_collection(
            name="biomedical_docs",
            metadata={"hnsw:space": "cosine"},
        )

        print(f"Embedding {len(texts)} documents...")
        embeddings = self.embedder.encode(texts, show_progress_bar=True)

        self.collection.add(
            ids=[str(i) for i in range(len(texts))],
            embeddings=[e.tolist() for e in embeddings],
            documents=texts,
        )

        print(f"Stored {len(texts)} documents ✅")

    # --- retrieval ------------------------------------------------------------

    def _search(self, qvec: np.ndarray, k: int) -> list[tuple[float, str]]:
        results = self.collection.query(
            query_embeddings=[qvec.tolist()],
            n_results=k,
            include=["documents", "distances"],
        )
        docs = results["documents"][0]
        # Chroma returns distance (lower = closer); convert to similarity score
        scores = [1 - d for d in results["distances"][0]]
        return list(zip(scores, docs))

    # --- generation -----------------------------------------------------------

    def _build_prompt(self, query: str, results: list[tuple[float, str]]) -> str:
        context = "\n".join(f"- {doc}" for _, doc in results)
        return f"""You are a helpful biomedical assistant. Use the provided context to answer accurately.
If the answer isn't in the context, say 'I don't have enough information.'

Context:
{context}

Question:
{query}

Answer:"""

    def _call_gemini(self, prompt: str) -> str:
        for model in self.models:
            try:
                return self.client.models.generate_content(model=model, contents=prompt).text
            except Exception as e:
                if "429" in str(e):
                    print(f"  quota hit on {model}, trying next...")
                else:
                    return f"Error ({model}): {e}"
        return "All models are quota-exhausted. Try again later."

    # --- public API -----------------------------------------------------------

    def ask(self, query: str, k: int = 3) -> dict:
        """Retrieve top-k docs and generate an answer."""
        qvec = self.embedder.encode(query)
        results = self._search(qvec, k)
        prompt = self._build_prompt(query, results)
        answer = self._call_gemini(prompt)

        return {
            "answer": answer,
            "retrieved_docs": [doc for _, doc in results],
            "scores": [round(s, 4) for s, _ in results],
        }
