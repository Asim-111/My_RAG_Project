
import chromadb
import traceback

try:
    print("Step 1: Connecting to ChromaDB...")

    client = chromadb.PersistentClient(path="./vectorstore")

    print("Step 2: Listing collections...")

    collections = client.list_collections()

    print("Available collections:", collections)

    print("Step 3: Opening knowledge base...")

    collection = client.get_collection(
        name="my_knowledge_base",
        embedding_function=None
    )

    print("Step 4: Collection opened successfully!")

    print("Step 5: Counting records...")

    total = collection.count()

    print("Total records:", total)

except Exception:
    print("AN ERROR OCCURRED:")
    traceback.print_exc()
