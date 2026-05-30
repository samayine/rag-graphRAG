# RAG vs Graph RAG — Biomedical Q&A

A side-by-side implementation of **Standard RAG** and **Graph RAG** on a dynamically parsed biomedical PDF document, using Google Gemini for generation, a local SentenceTransformer model for embeddings, and ChromaDB as the vector store.

---

## How it works

**Standard RAG** — embed, retrieve, generate:
```
Query → embed → ChromaDB similarity search → top-k chunks → prompt → Gemini
```

**Graph RAG** — adds a knowledge graph layer on top:
```
Query → embed → ChromaDB similarity search → top-k chunks
                                         │
                              extract entities from query
                              + entities in retrieved chunks
                                         │
                              BFS over knowledge graph
                              (find related entities & their docs)
                                         │
                         direct context + graph context → prompt → Gemini
```

The graph step catches connections that span multiple documents — e.g. a question about "drugs for insulin resistance" can pull in a doc about metformin that only mentions "type 2 diabetes", because the graph knows those concepts are linked.

---

## Project Structure

```
rag-graphRAG/
├── data/
│   ├── longevity.pdf         # Scientific paper on aging and longevity
│   ├── pdf_parser.py         # Dynamic PDF ingestion and overlapping text chunking using PyMuPDF
│   └── biomedical_docs.py    # Hardcoded fallback text chunks, sample questions, entity types
├── standard_rag/
│   └── pipeline.py           # RAGPipeline
├── graph_rag/
│   └── pipeline.py           # GraphRAGPipeline
├── main.py                   # entry point (--mode standard | graph)
├── requirements.txt
├── .env.example
└── README.md
```

---

## Setup

```bash
# 1. Create a virtual environment
python -m venv venv
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your Gemini API key
cp .env.example .env
# then open .env and paste your key
```

Get a free Gemini API key at [Google AI Studio](https://aistudio.google.com/).

---

## Run

```bash
# Standard RAG (default)
python main.py

# Graph RAG
python main.py --mode graph

# Custom question
python main.py --mode graph -q "What drugs treat diseases caused by insulin resistance?"
```

### Sample output (graph mode)

```
❓ Question: What is the role of metformin in treating diabetes?

📄 Direct hits:
  1. [0.7821] Metformin is a first-line drug for treating type 2 diabetes...
  2. [0.6103] Type 2 diabetes mellitus is a metabolic disorder characterized...
  3. [0.4892] Insulin resistance occurs when cells in the liver, muscle...

🔗 Graph-expanded context:
  - The HbA1c test measures average blood glucose levels...

🧬 Entities in query: metformin, type 2 diabetes
🔀 Related concepts:  insulin resistance, insulin sensitivity, hba1c

💬 Answer:
Metformin is the primary first-line medication for treating type 2 diabetes...
```

---

## Dataset & Document Parsing

Instead of using hardcoded text chunks the projectsupports **Dynamic PDF Ingestion**.

- **PDF Parsing**: Uses `PyMuPDF` (`fitz`) to extract raw text from PDF documents.
- **Overlapping Text Chunking**: Implements a sliding window text chunker that splits large documents into manageable sizes (e.g., 200 words) with overlapping margins to preserve context across sentence boundaries.
- **Current Document**: `longevity.pdf` — A scientific paper discussing the "triage theory" of aging, longevity vitamins, and the impact of nutrient deficiency on accelerated aging.
