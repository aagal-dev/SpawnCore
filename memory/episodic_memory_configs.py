"""Application configuration for the reusable episodic memory component."""

import os

from dotenv import load_dotenv

from memory.episodic_memory import EpisodicMemory, EpisodicCreatorResult
from integrations.base_agent import BaseAgent


def configure_episodic_memory() -> EpisodicMemory | None:
    """Configure episodic memory when its required providers are available."""
    load_dotenv()
    qdrant_url = os.getenv("QDRANT_URL")
    cohere_api_key = os.getenv("COHERE_API_KEY")
    if not qdrant_url or not cohere_api_key:
        return None

    memory = EpisodicMemory()
    creator_agent = BaseAgent(
        system_prompt=memory.creator_prompt,
        response_model=EpisodicCreatorResult,
    )
    memory.configure(
        agent=creator_agent,
        qdrant_url=qdrant_url,
        qdrant_api_key=os.getenv("QDRANT_API_KEY"),
        cohere_api_key=cohere_api_key,
        qdrant_collection=os.getenv("QDRANT_COLLECTION", "episodic_memory"),
        cohere_model=os.getenv("COHERE_EMBED_MODEL", "embed-v4.0"),
        embedding_dimensions=int(os.getenv("COHERE_OUTPUT_DIMENSION", "1024")),
    )
    return memory
