
import ollama
import chromadb
import time

# --------------------------------
# 1. Configuration
# --------------------------------

LLM_MODEL = "qwen3:1.7b"
EMBED_MODEL = "qwen3-embedding:0.6b"

DB_PATH = "./vectorstore"

TOP_K = 3
MAX_OUTPUT_TOKENS = 256
CONTEXT_SIZE = 2048

# --------------------------------
# 2. Connect to ChromaDB
# --------------------------------

client = chromadb.PersistentClient(path=DB_PATH)

collection = client.get_collection(
    name="my_knowledge_base"
)

# --------------------------------
# 3. Retrieve relevant documents
# --------------------------------

def retrieve_documents(question, top_k=TOP_K):

    response = ollama.embed(
        model=EMBED_MODEL,
        input=question
    )

    query_embedding = response["embeddings"][0]

    total_records = collection.count()

    if total_records == 0:
        return None

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, total_records),
        include=["documents", "metadatas", "distances"]
    )

    return results

# --------------------------------
# 4. Generate streaming answer
# --------------------------------

def generate_answer(question, results):

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    if not documents:
        print("No relevant documents found.")
        return

    context = ""

    for i, document in enumerate(documents):

        source = metadatas[i].get("source", "Unknown")
        page = metadatas[i].get("page", "Unknown")

        context += f"""
Source: {source}
Page: {page}
Content:
{document}
"""

    messages = [
        {
            "role": "system",
            "content": (
                "You are a document-based AI assistant. "
                "Answer using only the supplied document context. "
                "Do not invent facts. "
                "If the answer is unavailable, say so."
            )
        },
        {
            "role": "user",
            "content": f"""
DOCUMENT CONTEXT:
{context}

QUESTION:
{question}

Give one direct answer in simple English.
Do not repeat the answer.
Maximum 3 sentences.
"""
        }
    ]

    print("\nGenerating answer...\n")
    print("=" * 50)
    print("AI ANSWER")
    print("=" * 50)

    # Stream response with thinking disabled

    response = ollama.chat(
        model=LLM_MODEL,
        messages=messages,
        think=False,
        stream=True,
        options={
            "temperature": 0.1,
            "num_predict": MAX_OUTPUT_TOKENS,
            "num_ctx": CONTEXT_SIZE,
            "num_thread": 8
        }
    )

    answer_received = False

    for chunk in response:

        content = chunk["message"]["content"]

        if content:
            print(content, end="", flush=True)
            answer_received = True

    print()

    if not answer_received:
        print("The model returned an empty answer.")

# --------------------------------
# 5. Complete RAG function
# --------------------------------

def ask_question(question):

    total_start = time.perf_counter()

    # STEP 1: Retrieve documents

    retrieval_start = time.perf_counter()

    results = retrieve_documents(question)

    retrieval_time = time.perf_counter() - retrieval_start

    if results is None:
        print("Your database is empty. Run ingest.py first.")
        return

    print(f"\nDocument retrieval time: {retrieval_time:.2f} seconds")

    # STEP 2: Generate answer

    generation_start = time.perf_counter()

    generate_answer(question, results)

    generation_time = time.perf_counter() - generation_start

    # STEP 3: Display sources

    print("\n" + "=" * 50)
    print("RETRIEVED SOURCES")
    print("=" * 50)

    for metadata in results["metadatas"][0]:

        print(
            f"Document: {metadata.get('source', 'Unknown')} | "
            f"Page: {metadata.get('page', 'Unknown')}"
        )

    # STEP 4: Display performance

    total_time = time.perf_counter() - total_start

    print("\n" + "=" * 50)
    print("PERFORMANCE")
    print("=" * 50)

    print(f"Retrieval: {retrieval_time:.2f} seconds")
    print(f"Generation: {generation_time:.2f} seconds")
    print(f"Total: {total_time:.2f} seconds")

# --------------------------------
# 6. Chat interface
# --------------------------------

if __name__ == "__main__":

    if collection.count() == 0:
        print("Your database is empty. Run ingest.py first.")
        raise SystemExit(1)

    print("\nWelcome to My Local RAG Assistant!")
    print("Model:", LLM_MODEL)

    while True:

        question = input(
            "\nAsk a question (exit to quit): "
        )

        if question.lower().strip() == "exit":
            print("Goodbye!")
            break

        if not question.strip():
            continue

        try:
            ask_question(question)

        except Exception as error:
            print("\nAn error occurred:", error)
