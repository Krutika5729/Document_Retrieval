import os
import requests
import chromadb
from PyPDF2 import PdfReader

# Initialize ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(name="documents")


def get_embedding(text):

    response = requests.post(
        "http://localhost:11434/api/embeddings",
        json={
            "model": "nomic-embed-text",
            "prompt": text
        }
    )

    embedding = response.json()["embedding"]

    return embedding


# Improved chunking
def chunk_text(text, chunk_size=250, overlap=60):

    chunks = []
    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end]

        chunks.append(chunk)

        start = end - overlap

    return chunks


doc_id = 0

for file in os.listdir("data"):

    if file.endswith(".pdf"):

        reader = PdfReader(f"data/{file}")

        text = ""

        for page in reader.pages:

            extracted = page.extract_text()

            if extracted:
                text += extracted

        chunks = chunk_text(text)

        for chunk in chunks:

            embedding = get_embedding(chunk)

            collection.add(
                documents=[chunk],
                embeddings=[embedding],
                ids=[str(doc_id)],
                metadatas=[{"source": file}]
            )

            doc_id += 1


print("Document ingestion completed successfully")