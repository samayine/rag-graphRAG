# Standard RAG — Biomedical AI Assistant
> **iCog Labs Internship Project** · AI Assistant Track

A minimal implementation of a **Retrieval-Augmented Generation (RAG)** pipeline on a small biomedical dataset, using Google Gemini for generation and a local SentenceTransformer model for embeddings.

---

## How it works

```
Your question
    │
    ▼
Embed with SentenceTransformer (local, no API)
    │
    ▼
Cosine similarity against stored document vectors
    │
    ▼
Retrieve top-3 most relevant chunks
    │
    ▼
Build a prompt: context + question
    │
    ▼
Send to Gemini → get answer
```

---

## Project Structure

```
rag-graphRAG/
├── data/
│   └── biomedical_docs.py   # 20 biomedical text chunks + sample questions
├── standard_rag/
│   └── pipeline.py          # RAGPipeline class
├── main.py                  # entry point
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
# Uses the first sample question by default
python main.py

# Ask your own question
python main.py --question "What genes are linked to breast cancer?"
```

### Sample output

```
❓ Question: What is the role of metformin in treating diabetes?

📄 Retrieved chunks:
  1. [0.7821] Metformin is a first-line drug for treating type 2 diabetes...
  2. [0.6103] Type 2 diabetes mellitus is a metabolic disorder characterized...
  3. [0.4892] Insulin resistance occurs when cells in the liver, muscle...

💬 Answer:
Metformin is the primary first-line medication for treating type 2 diabetes.
It works by reducing the amount of glucose produced by the liver and by
improving the body's sensitivity to insulin...
```

---

## Dataset

20 short biomedical documents covering:
- **Diabetes** — insulin resistance, metformin, HbA1c
- **Cancer** — BRCA1/2, TP53, immunotherapy, chemotherapy
- **Cardiovascular** — atherosclerosis, statins, hypertension, ACE inhibitors
- **Infectious diseases** — COVID-19, mRNA vaccines, antibiotic resistance
- **Neurology** — Alzheimer's, Parkinson's, blood-brain barrier
- **Genetics** — CRISPR-Cas9, epigenetics

---

## Next step

Graph RAG — building a knowledge graph on top of the same dataset to handle multi-hop questions that span multiple documents.
