
from dotenv import load_dotenv

from memory.episodic_memory import (
    WeaviateClient,
    WeaviateClientError,
)

load_dotenv(override=True)

import os

print("WEAVIATE_URL:", repr(os.getenv("WEAVIATE_URL")))


def main():
    db = WeaviateClient()

    try:
        print("Checking Weaviate connection...")

        if db.is_ready():
            print("Connected successfully.")

        # Insert a test episodic memory
        memory = (
            "The agentic architecture uses Python, "
            "Cloudflare Workers AI with GLM-4.7-Flash, "
            "and Cohere embeddings for persistent memory."
        )

        print("\nCreating episodic memory...")

        memory_id = db.create_episodic_memory(memory)

        print("Memory created:", memory_id)

        # Hybrid retrieval
        query = "Which AI models and technologies power the architecture?"

        print("\nRunning hybrid search...")

        results = db.hybrid_search(
            query=query,
            limit=5,
        )

        print("\n--- SEARCH RESULTS ---")

        for item in results:
            properties = item.get("properties", {})
            metadata = item.get("metadata", {})

            print("\nID:", item.get("id"))
            print("Summary:", properties.get("summary"))
            print("Type:", properties.get("memory_type"))
            print("Created:", properties.get("created_at"))
            print("Score:", metadata.get("score"))

        # Retrieve the inserted memory by ID
        print("\nChecking direct memory retrieval...")

        stored = db.get_memory(memory_id)

        print("Retrieved:", stored.get("properties", {}).get("summary"))

        print("\nAll tests completed.")

    except WeaviateClientError as exc:
        print("\nWeaviate error:", exc)

    finally:
        db.close()


if __name__ == "__main__":
    main()
