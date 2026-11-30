
import chromadb
import traceback

try:
    print("1. Starting test...", flush=True)

    client = chromadb.PersistentClient(
        path="./test_vectorstore"
    )

    collection = client.get_or_create_collection(
        name="test_collection",
        embedding_function=None
    )

    print("2. Collection created.", flush=True)

    print("3. Inserting document...", flush=True)

    collection.add(
        ids=["test2"],
        documents=["Testing ChromaDB insertion."],
        embeddings=[[0.1] * 384]
    )

    print("4. Document inserted!", flush=True)

    count = collection.count()

    print("5. Total records:", count, flush=True)

except Exception:
    traceback.print_exc()
