
import os
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote

import httpx

from .cohere_client import CohereClient


class WeaviateClientError(RuntimeError):
    """Raised when a Weaviate request fails."""


class WeaviateClient:
    """HTTPX-based Weaviate client for agent memory."""

    def __init__(
        self,
        url: str | None = None,
        api_key: str | None = None,
        cohere: CohereClient | None = None,
        collection: str | None = None,
        timeout: float = 20.0,
        alpha: float = 0.5,
    ) -> None:
        self.url = (url or os.getenv("WEAVIATE_URL", "")).rstrip("/")
        self.api_key = api_key or os.getenv("WEAVIATE_API_KEY")
        self.collection = collection or os.getenv("WEAVIATE_COLLECTION")
        self.cohere = cohere or CohereClient()
        self.alpha = alpha

        if not self.url:
            raise WeaviateClientError("WEAVIATE_URL is not configured.")
        if not self.api_key:
            raise WeaviateClientError("WEAVIATE_API_KEY is not configured.")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1.")

        self.http = httpx.Client(
            base_url=self.url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            timeout=timeout,
        )

    def close(self) -> None:
        self.http.close()

    def _request(
        self,
        method: str,
        path: str,
        **kwargs: Any,
    ) -> Any:
        try:
            response = self.http.request(method, path, **kwargs)
            response.raise_for_status()

            if not response.content:
                return None

            return response.json()

        except httpx.TimeoutException as exc:
            raise WeaviateClientError(
                "Weaviate request timed out."
            ) from exc

        except httpx.RequestError as exc:
            raise WeaviateClientError(
                f"Weaviate network error: {exc}"
            ) from exc

        except httpx.HTTPStatusError as exc:
            body = exc.response.text[:1000]
            raise WeaviateClientError(
                f"Weaviate HTTP {exc.response.status_code}: {body}"
            ) from exc

        except ValueError as exc:
            raise WeaviateClientError(
                "Weaviate returned invalid JSON."
            ) from exc

    def is_ready(self) -> bool:
        self._request("GET", "/v1/.well-known/ready")
        return True

    def create_memory(
        self,
        summary: str,
        memory_type: str = "semantic",
    ) -> str:
        if not summary or not summary.strip():
            raise ValueError("Memory summary cannot be empty.")

        vector = self.cohere.embed_document(summary)

        payload = {
            "class": self.collection,
            "properties": {
                "summary": summary,
                "memory_type": memory_type,
                "created_at": datetime.now(timezone.utc).isoformat(),
            },
            "vector": vector,
        }

        result = self._request(
            "POST",
            "/v1/objects",
            json=payload,
        )

        object_id = result.get("id") if isinstance(result, dict) else None

        if not object_id:
            raise WeaviateClientError(
                "Weaviate created no object ID."
            )

        return object_id

    def create_episodic_memory(self, summary: str) -> str:
        return self.create_memory(
            summary=summary,
            memory_type="episodic",
        )

    def hybrid_search(
        self,
        query: str,
        limit: int = 5,
        alpha: float | None = None,
    ) -> list[dict[str, Any]]:
        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")
        if limit < 1:
            raise ValueError("Search limit must be at least 1.")

        search_alpha = self.alpha if alpha is None else alpha

        if not 0.0 <= search_alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1.")

        vector = self.cohere.embed_query(query)

        payload = {
            "query": query,
            "vector": vector,
            "alpha": search_alpha,
            "limit": limit,
            "returnProperties": [
                "summary",
                "memory_type",
                "created_at",
            ],
            "returnMetadata": ["score"],
        }

        path = f"/v1/search/{quote(self.collection, safe='')}/hybrid"

        result = self._request(
            "POST",
            path,
            json=payload,
        )

        if not isinstance(result, dict):
            raise WeaviateClientError(
                "Unexpected hybrid search response."
            )

        matches = result.get("results", [])

        if not isinstance(matches, list):
            raise WeaviateClientError(
                "Invalid hybrid search results."
            )

        return matches

    def get_memory(self, memory_id: str) -> dict[str, Any]:
        if not memory_id:
            raise ValueError("Memory ID cannot be empty.")

        path = (
            f"/v1/objects/{quote(self.collection, safe='')}/"
            f"{quote(memory_id, safe='')}"
        )

        return self._request("GET", path)

    def delete_memory(self, memory_id: str) -> None:
        if not memory_id:
            raise ValueError("Memory ID cannot be empty.")

        path = (
            f"/v1/objects/{quote(self.collection, safe='')}/"
            f"{quote(memory_id, safe='')}"
        )

        self._request("DELETE", path)
