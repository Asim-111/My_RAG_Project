
import os
import ollama
import chromadb

from pypdf import PdfReader

# -------------------------------
# 1. Configuration
# -------------------------------

EMBED_MODEL = "qwen3-embedding:0.6b"

PDF_FOLDER = "./data/documents"
DB_PATH = "./vectorstore"

# -------------------------------
# 2. Initialize ChromaDB
# -------------------------------

client = chromadb.PersistentClient(path=DB_PATH)

collection = client.get_or_create_collection(
    name="my_knowledge_base",
    embedding_function=None,
    metadata={"hnsw:space": "cosine"}
)

# -------------------------------
# 3. Extract PDF text
# -------------------------------

def extract_pdf(file_path):

    reader = PdfReader(file_path)

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""

        if text.strip():
            pages.append({
                "text": text,
                "page": page_number
            })

    return pages

# -------------------------------
# 4. Split text into chunks
# -------------------------------

def chunk_text(text, chunk_size=800, overlap=150):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks

# -------------------------------
# 5. Process documents
# -------------------------------

def ingest_documents():

    pdf_files = [
        file for file in os.listdir(PDF_FOLDER)
        if file.lower().endswith(".pdf")
    ]

    if not pdf_files:
        print("No PDF files found!")
        return

    for filename in pdf_files:

        file_path = os.path.join(PDF_FOLDER, filename)

        print(f"\nProcessing: {filename}")

        pages = extract_pdf(file_path)
        print(f"Pages extracted: {len(pages)}")

        documents = []
        metadatas = []
        ids = []

        for page_data in pages:

            chunks = chunk_text(page_data["text"])

            for chunk_index, chunk in enumerate(chunks):

                documents.append(chunk)

                metadatas.append({
                    "source": filename,
                    "page": page_data["page"]
                })

                ids.append(
                    f"{filename}_page{page_data['page']}_chunk{chunk_index}"
                )
        print(f"Text chunks created: {len(documents)}")
        if not documents:
            print("No readable text found.")
            continue

        # Generate embeddings using Ollama
        response = ollama.embed(
            model=EMBED_MODEL,
            input=documents
        )

        embeddings = response["embeddings"]
        print(f"Embeddings generated: {len(embeddings)}")

        # Store in ChromaDB
        print("Saving chunks into ChromaDB...")
        collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )

        print("ChromaDB storage successful!")
    print(f"Successfully indexed {len(documents)} chunks.")
    print(f"Total records in database: {collection.count()}")
    print("\nDocument ingestion completed!")


if __name__ == "__main__":
    ingest_documents()
