"""
Graph RAG pipeline — builds a Knowledge Graph on top of documents indexed in ChromaDB.

Combines a vector database (ChromaDB) similarity search with concept relationship
traversal (NetworkX) to enrich context for generation.
"""

import numpy as np
import networkx as nx
import chromadb
from sentence_transformers import SentenceTransformer


class GraphRAGPipeline:
    def __init__(self, gemini_client, entity_types: dict[str, str], persist_path: str = None):
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        self.client = gemini_client
        self.entity_types = {k.lower(): v for k, v in entity_types.items()}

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

        # still need the raw text list so the graph layer can extract entities by index
        self.documents: list[str] = []
        self.graph = nx.Graph()

        print("GraphRAGPipeline ready ✅")

    # --- entity extraction ---------------------------------------------------

    def _extract_entities(self, text: str) -> list[str]:
        # longest match first so "type 2 diabetes" beats "diabetes"
        text_lower = text.lower()
        found = []
        for entity in sorted(self.entity_types, key=len, reverse=True):
            if entity in text_lower and entity not in found:
                found.append(entity)
        return found

    # --- indexing -------------------------------------------------------------

    def load_documents(self, texts: list[str]) -> None:
        """Embed docs, reset state, and build the graph from scratch."""
        self.documents = []
        self.graph = nx.Graph()

        # reset the collection so re-indexing doesn't accumulate duplicates
        self.chroma.delete_collection("biomedical_docs")
        self.collection = self.chroma.get_or_create_collection(
            name="biomedical_docs",
            metadata={"hnsw:space": "cosine"},
        )

        print(f"Embedding {len(texts)} documents...")
        embeddings = self.embedder.encode(texts, show_progress_bar=True)

        for i, (text, vec) in enumerate(zip(texts, embeddings)):
            self.documents.append(text)
            self.collection.add(
                ids=[str(i)],
                embeddings=[vec.tolist()],
                documents=[text],
            )
            self._add_to_graph(i, text)

        print(f"Stored {len(self.documents)} docs, "
              f"{self.graph.number_of_nodes()} graph nodes, "
              f"{self.graph.number_of_edges()} edges ✅")

    def _add_to_graph(self, doc_idx: int, text: str) -> None:
        entities = self._extract_entities(text)

        for e in entities:
            if not self.graph.has_node(e):
                self.graph.add_node(e, type=self.entity_types[e], docs=[doc_idx])
            else:
                self.graph.nodes[e]["docs"].append(doc_idx)

        # connect every pair that showed up together in this document
        for i in range(len(entities)):
            for j in range(i + 1, len(entities)):
                a, b = entities[i], entities[j]
                if self.graph.has_edge(a, b):
                    self.graph[a][b]["weight"] += 1
                    self.graph[a][b]["docs"].append(doc_idx)
                else:
                    self.graph.add_edge(a, b, weight=1, docs=[doc_idx])

    # --- retrieval ------------------------------------------------------------

    def _vector_search(self, qvec: np.ndarray, k: int) -> list[tuple[float, str, int]]:
        results = self.collection.query(
            query_embeddings=[qvec.tolist()],
            n_results=k,
            include=["documents", "distances"],
        )
        docs = results["documents"][0]
        # Chroma returns distance (lower = closer); convert to similarity score
        scores = [1 - d for d in results["distances"][0]]
        indices = [int(i) for i in results["ids"][0]]
        return list(zip(scores, docs, indices))

    def _graph_expand(self, query_entities: list[str], top_indices: list[int], hops: int = 1) -> list[int]:
        # seed from query entities + everything in the top-k docs
        seeds = set(query_entities)
        for idx in top_indices:
            seeds.update(self._extract_entities(self.documents[idx]))

        visited = set(seeds)
        frontier = set(seeds)

        for _ in range(hops):
            nxt = set()
            for e in frontier:
                if self.graph.has_node(e):
                    nxt.update(set(self.graph.neighbors(e)) - visited)
            visited.update(nxt)
            frontier = nxt

        # collect doc indices reachable through the expanded entities
        seen = set(top_indices)
        extra = []
        for e in visited - seeds:
            if not self.graph.has_node(e):
                continue
            for idx in self.graph.nodes[e].get("docs", []):
                if idx not in seen:
                    seen.add(idx)
                    extra.append(idx)
        return extra

    # --- generation -----------------------------------------------------------

    def _build_prompt(self, query, direct, graph_docs, q_entities, neighbors) -> str:
        direct_ctx = "\n".join(f"- {doc}" for _, doc, _ in direct)

        graph_ctx = ""
        if graph_docs:
            graph_ctx = "\n\nMore context from the knowledge graph:\n"
            graph_ctx += "\n".join(f"- {d}" for d in graph_docs)

        entity_ctx = ""
        if q_entities:
            entity_ctx += f"\nEntities in query: {', '.join(q_entities)}"
        if neighbors:
            entity_ctx += f"\nRelated concepts: {', '.join(neighbors[:10])}"

        return f"""You are a helpful biomedical assistant with access to a medical knowledge graph.
Use the provided context to answer the question accurately and thoroughly.
If the answer isn't in the context, say 'I don't have enough information.'
{entity_ctx}

Direct context (semantic search):
{direct_ctx}
{graph_ctx}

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

    def ask(self, query: str, k: int = 3, hops: int = 1) -> dict:
        """Full pipeline: vector search → graph expansion → LLM answer."""
        if not self.documents:
            raise RuntimeError("Call load_documents() before asking.")

        qvec = self.embedder.encode(query)
        direct = self._vector_search(qvec, k)
        top_indices = [idx for _, _, idx in direct]

        q_entities = self._extract_entities(query)
        extra_indices = self._graph_expand(q_entities, top_indices, hops)
        graph_docs = [self.documents[i] for i in extra_indices]

        # collect neighbor entities for the prompt
        seeds = set(q_entities)
        for idx in top_indices:
            seeds.update(self._extract_entities(self.documents[idx]))
        neighbors = list(
            {nb for e in seeds if self.graph.has_node(e) for nb in self.graph.neighbors(e)} - seeds
        )

        prompt = self._build_prompt(query, direct, graph_docs, q_entities, neighbors)
        answer = self._call_gemini(prompt)

        return {
            "answer": answer,
            "retrieved_docs": [doc for _, doc, _ in direct],
            "scores": [round(s, 4) for s, _, _ in direct],
            "graph_expanded_docs": graph_docs,
            "query_entities": q_entities,
            "expanded_entities": neighbors,
        }

    def graph_stats(self) -> dict:
        """Quick summary of what's in the knowledge graph."""
        type_counts = {}
        for _, data in self.graph.nodes(data=True):
            t = data.get("type", "unknown")
            type_counts[t] = type_counts.get(t, 0) + 1

        top_nodes = sorted(
            self.graph.degree(), key=lambda x: x[1], reverse=True
        )[:10]

        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "entity_types": type_counts,
            "top_connected": top_nodes,
        }
