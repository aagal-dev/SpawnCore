"""Check Qdrant connectivity using the project's environment or .env file."""

import os
from urllib.parse import urlparse

import httpx
from dotenv import load_dotenv


def main() -> None:
    load_dotenv()
    qdrant_url = os.getenv("QDRANT_URL", "").strip().rstrip("/")
    qdrant_api_key = os.getenv("QDRANT_API_KEY")

    if not qdrant_url:
        print("QDRANT_URL is not configured.")
        return

    parsed_url = urlparse(qdrant_url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        print("QDRANT_URL must be a full http:// or https:// endpoint.")
        return

    headers = {"api-key": qdrant_api_key} if qdrant_api_key else {}
    print(f"Checking Qdrant endpoint: {parsed_url.scheme}://{parsed_url.netloc}")

    try:
        response = httpx.get(
            f"{qdrant_url}/collections",
            headers=headers,
            timeout=15.0,
        )
    except httpx.TimeoutException:
        print("Connection timed out before Qdrant responded.")
        return
    except httpx.RequestError as exc:
        print(f"Could not connect to Qdrant: {type(exc).__name__}: {exc}")
        return

    print(f"Qdrant returned HTTP {response.status_code}.")
    if response.is_success:
        try:
            data = response.json()
        except ValueError:
            print("Qdrant responded, but the response was not valid JSON.")
            return

        result = data.get("result", {}) if isinstance(data, dict) else {}
        collections = result.get("collections", []) if isinstance(result, dict) else []
        names = [item.get("name") for item in collections if isinstance(item, dict)]
        print("Connection and authentication succeeded.")
        print("Collections:", ", ".join(names) if names else "none found")
    elif response.status_code in {401, 403}:
        print("Check that QDRANT_API_KEY is a valid database key with access to this cluster.")
    else:
        print("Response preview:", response.text[:500])


if __name__ == "__main__":
    main()
