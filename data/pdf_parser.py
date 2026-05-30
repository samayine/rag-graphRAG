import fitz


def load_pdf(path: str) -> str:
    """
    Load a PDF document.
    """
    doc = fitz.open(path)
    full_text = ""
    for page in doc:
        full_text += page.get_text()
    return full_text


def chunk_text(text: str, chunk_size: int = 200, overlap: int = 40) -> list[str]:
    """
    Split text into chunks with overlap.
    """
    paragraphs = text.split()
    chunks = []
    start = 0

    while start < len(paragraphs):
        end = start + chunk_size
        current_chunks = " ".join(paragraphs[start:end])

        if len(current_chunks.strip()) > 50:
            chunks.append(current_chunks.strip())
        start += chunk_size - overlap
    return chunks


def load_and_chunk_pdf(
    path: str, chunk_size: int = 200, overlap: int = 40
) -> list[str]:
    raw_text = load_pdf(path)
    chunks = chunk_text(raw_text, chunk_size, overlap)

    print(f"Loaded pdf -> {len(chunks)} chunks")
    return chunks
